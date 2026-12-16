use super::InferenceBatchResponse;
use std::{
    sync::{
        Arc,
        mpsc::{self, SyncSender},
    },
    thread::{self, JoinHandle},
};
pub(crate) type Response = (InferenceBatchResponse, Vec<f32>, Vec<f32>);

pub(crate) struct Dispatcher {
    pub(crate) sender: Arc<SyncSender<Response>>,
    worker: JoinHandle<anyhow::Result<()>>,
}

impl Dispatcher {
    pub(crate) fn start() -> anyhow::Result<Self> {
        // 自对弈最多两批在途。分发上一批时允许下一批排队。
        let (sender, receiver) = mpsc::sync_channel::<Response>(1);
        let worker = thread::Builder::new()
            .name("inference-replies".into())
            .spawn(move || {
                for (batch, values, probabilities) in receiver {
                    batch.complete(&values, &probabilities)?;
                }
                Ok(())
            })?;
        Ok(Self {
            sender: Arc::new(sender),
            worker,
        })
    }

    pub(crate) fn finish(self) -> anyhow::Result<()> {
        drop(self.sender);
        self.worker
            .join()
            .map_err(|_| anyhow::anyhow!("response thread panicked"))?
    }
}
