use bytes::{Buf, BufMut};
use std::{cell::RefCell, collections::VecDeque, io, time::Duration};

use tokio::{
    sync::{mpsc, oneshot},
    time::{timeout_at, Instant},
};

use super::unix_socket::UnixSocketServer;
use crate::player::evaluator::{EvalReq, EvalRsp, Evaluator};

pub(crate) struct CNNEvaluator(pub(crate) mpsc::Sender<(EvalReq, oneshot::Sender<EvalRsp>)>);
impl Evaluator for CNNEvaluator {
    async fn evaluate(&self, req: EvalReq) -> EvalRsp {
        let (tx, rx) = oneshot::channel();
        self.0.send((req, tx)).await.expect("send eval error");
        rx.await.expect("receive eval response error")
    }
}

type Reply = oneshot::Sender<EvalRsp>;

pub(crate) struct InferenceBatch {
    pub(crate) eval_rx: mpsc::Receiver<(EvalReq, Reply)>,
    pub(crate) batch_size: usize,
    pub(crate) timeout: Duration,
    pub(crate) infer_backend: UnixSocketServer,
    // 保留所有待应答通道，直到 main 停止 worker，避免断开时提前唤醒搜索。
    pub(crate) replies: RefCell<VecDeque<Vec<Reply>>>,
}

impl InferenceBatch {
    pub(crate) async fn eval_batch(&mut self, depth: usize) -> io::Result<()> {
        use super::unix_socket::{read_frame, write_frame};
        let (mut reader, mut writer) = self.infer_backend.split();
        let slots = tokio::sync::Semaphore::new(depth);
        let (sent, mut pending) = mpsc::channel(depth);
        let replies = &self.replies;
        let batch_size = self.batch_size;
        let timeout = self.timeout;
        let eval_rx = &mut self.eval_rx;
        let slots = &slots;
        let send = async move {
            let mut requests = Vec::with_capacity(batch_size);
            loop {
                let slot = slots.acquire().await.unwrap();
                let Some((req, tx)) = eval_rx.recv().await else {
                    break;
                };
                requests.push(req);
                // 组批中也可能因另一批读失败而取消，先把应答通道存入队列。
                replies
                    .borrow_mut()
                    .push_back(Vec::with_capacity(batch_size));
                replies.borrow_mut().back_mut().unwrap().push(tx);
                let deadline = Instant::now() + timeout;
                while requests.len() < batch_size {
                    let Ok(Some((req, tx))) = timeout_at(deadline, eval_rx.recv()).await else {
                        break;
                    };
                    requests.push(req);
                    replies.borrow_mut().back_mut().unwrap().push(tx);
                }
                let mut offsets = Vec::with_capacity(requests.len() + 1);
                let batch = encode_batch(&requests, &mut offsets);
                requests.clear();
                write_frame(&mut writer, &batch).await?;
                sent.send((offsets, slot))
                    .await
                    .map_err(|_| io::ErrorKind::BrokenPipe)?;
            }
            Ok::<_, io::Error>(())
        };
        let receive = async {
            // 同一连接按发送顺序返回，只有分发完结果才释放在途额度。
            while let Some((offsets, _slot)) = pending.recv().await {
                let response = read_frame(&mut reader).await?;
                let results = decode_batch(&response, &offsets)?;
                let channels = replies.borrow_mut().pop_front().unwrap();
                for (tx, result) in channels.into_iter().zip(results) {
                    let _ = tx.send(result);
                }
            }
            Ok::<_, io::Error>(())
        };
        tokio::try_join!(send, receive)?;
        Ok(())
    }
}

// 小端布局：局面数、动作偏移表、固定长度的局面、连续动作编号。
// 偏移量以动作个数计，回复沿用同一顺序，无需再次发送偏移表。
fn encode_batch(requests: &[EvalReq], offsets: &mut Vec<u32>) -> Vec<u8> {
    offsets.clear();
    offsets.push(0);
    let mut total_actions = 0;
    for req in requests {
        total_actions += req.legal_moves.len();
        offsets.push(total_actions as u32);
    }
    let mut bytes = Vec::with_capacity(8 + 115 * requests.len() + 2 * total_actions);
    bytes.put_u32_le(requests.len() as u32);
    for &offset in offsets.iter() {
        bytes.put_u32_le(offset);
    }
    for req in requests {
        super::append_state(&mut bytes, req);
    }
    for req in requests {
        for &action in &req.legal_moves {
            bytes.put_u16_le(action);
        }
    }
    bytes
}

fn decode_batch(response: &[u8], offsets: &[u32]) -> io::Result<Vec<EvalRsp>> {
    let batch_size = offsets.len() - 1;
    let total_actions = offsets[batch_size] as usize;
    if response.len() != (batch_size + total_actions) * 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid inference response length",
        ));
    }
    let (mut values, mut probabilities) = response.split_at(batch_size * 4);
    let mut results = Vec::with_capacity(batch_size);
    for pair in offsets.windows(2) {
        let legal_action_prob = (pair[0]..pair[1])
            .map(|_| probabilities.get_f32_le())
            .collect();
        results.push(EvalRsp {
            value: values.get_f32_le(),
            legal_action_prob,
        });
    }
    Ok(results)
}

#[test]
fn action_offsets_split_flat_reply_in_request_order() {
    use crate::rule::Color;
    let request = |legal_moves| EvalReq {
        piece_index_board: Default::default(),
        side_to_move: Color::Red,
        no_capture_plies: 0,
        recent_move_count: 0,
        recent_moves: Default::default(),
        legal_moves,
    };
    let requests = [request(vec![90, 1]), request(vec![]), request(vec![42])];
    let mut offsets = vec![];
    let batch = encode_batch(&requests, &mut offsets);
    assert_eq!(offsets, [0, 2, 2, 3]);
    assert_eq!(&batch[20 + 111 * 3..], &[90, 0, 1, 0, 42, 0]);
    let response: Vec<u8> = [0.5f32, 0., -0.5, 0.75, 0.25, 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let results = decode_batch(&response, &offsets).unwrap();
    assert_eq!(results[0].legal_action_prob, [0.75, 0.25]);
    assert!(results[1].legal_action_prob.is_empty());
    assert_eq!(results[2].value, -0.5);
    assert_eq!(results[2].legal_action_prob, [1.]);
    assert!(decode_batch(&response[1..], &offsets).is_err());
}

#[tokio::test]
async fn two_batches_in_flight_reply_in_order_and_flush_partial_batch() {
    use super::unix_socket::{read_frame, write_frame};
    use tokio::time::timeout;
    let (infer_backend, mut peer) = UnixSocketServer::pair().unwrap();
    let (tx, eval_rx) = mpsc::channel(5);
    let mut batcher = InferenceBatch {
        eval_rx,
        batch_size: 2,
        timeout: Duration::from_millis(5),
        infer_backend,
        replies: Default::default(),
    };
    let mut answers = Vec::new();
    for i in 0..5 {
        let (reply, answer) = oneshot::channel();
        answers.push(answer);
        let req = EvalReq {
            piece_index_board: Default::default(),
            side_to_move: crate::rule::Color::Red,
            no_capture_plies: 0,
            recent_move_count: 0,
            recent_moves: Default::default(),
            legal_moves: vec![i],
        };
        tx.send((req, reply)).await.unwrap();
    }
    drop(tx);
    let client = async {
        for _ in 0..2 {
            let frame = read_frame(&mut peer).await?;
            assert_eq!(frame.as_slice().get_u32_le(), 2);
        }
        assert!(timeout(Duration::from_millis(10), read_frame(&mut peer))
            .await
            .is_err());
        for values in [[0.0f32, 0.1, 1., 1.], [0.2, 0.3, 1., 1.]] {
            let frame: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
            write_frame(&mut peer, &frame).await?;
        }
        let frame = read_frame(&mut peer).await?;
        assert_eq!(frame.as_slice().get_u32_le(), 1);
        write_frame(
            &mut peer,
            &[0.4f32.to_le_bytes(), 1f32.to_le_bytes()].concat(),
        )
        .await
    };
    timeout(Duration::from_secs(2), async {
        tokio::try_join!(batcher.eval_batch(2), client)
    })
    .await
    .unwrap()
    .unwrap();
    for (i, answer) in answers.into_iter().enumerate() {
        assert_eq!(answer.await.unwrap().value, i as f32 / 10.);
    }
}
