use anyhow::{Context, Result, bail, ensure};
use engine::rule::{ChessGame, Move};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio::time::timeout;

#[derive(serde::Deserialize)]
pub struct PikafishConfig {
    pub executable: PathBuf,
    pub threads: u32,
    pub hash_mb: u32,
    pub nodes: u64,
    pub queue_capacity: usize,
}

struct SearchRequest {
    position: String,
    reply: oneshot::Sender<Result<String>>,
}

/// 每局克隆一个发送端，共享同一个 Pikafish 进程。
#[derive(Clone)]
pub(super) struct PikafishClient {
    sender: mpsc::Sender<SearchRequest>,
}

impl PikafishClient {
    pub(super) async fn start(config: PikafishConfig) -> Result<(Self, JoinHandle<Result<()>>)> {
        let (sender, receiver) = mpsc::channel(config.queue_capacity);
        let engine = PikafishEngine::new(config).await?;
        let worker = tokio::spawn(engine.run(receiver));
        Ok((Self { sender }, worker))
    }

    pub(super) async fn best_move(&mut self, game: &mut ChessGame) -> Result<Move> {
        ensure!(
            !game.status().is_terminal(),
            "cannot search a terminal position"
        );
        let (reply, response) = oneshot::channel();
        let request = SearchRequest {
            position: position_command(game),
            reply,
        };
        self.sender
            .send(request)
            .await
            .context("Pikafish worker stopped")?;
        let response = response.await.context("Pikafish search interrupted")??;
        let notation = response
            .split_whitespace()
            .nth(1)
            .context("missing bestmove")?;
        game.legal_moves()
            .into_iter()
            .find(|mv| mv.to_string() == notation)
            .with_context(|| format!("illegal Pikafish move: {notation}"))
    }
}

struct PikafishEngine {
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    nodes: u64,
}

impl PikafishEngine {
    async fn new(config: PikafishConfig) -> Result<Self> {
        let executable = config.executable.canonicalize()?;
        let mut child = Command::new(&executable)
            // Pikafish 默认在工作目录查找 pikafish.nnue。
            .current_dir(executable.parent().context("missing engine directory")?)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let mut engine = Self {
            stdin: child.stdin.take().context("missing Pikafish stdin")?,
            stdout: BufReader::new(child.stdout.take().context("missing Pikafish stdout")?).lines(),
            child,
            nodes: config.nodes,
        };

        engine.send("uci").await?;
        engine.read_until("uciok").await?;
        engine
            .send(&format!("setoption name Threads value {}", config.threads))
            .await?;
        engine
            .send(&format!("setoption name Hash value {}", config.hash_mb))
            .await?;
        // 每次搜索都发送完整历史，跨局共享引擎缓存。
        engine.send("ucinewgame").await?;
        engine.send("isready").await?;
        engine.read_until("readyok").await?;
        Ok(engine)
    }

    async fn send(&mut self, command: &str) -> Result<()> {
        self.stdin
            .write_all(format!("{command}\n").as_bytes())
            .await?;
        Ok(())
    }

    async fn read_until(&mut self, keyword: &str) -> Result<String> {
        timeout(Duration::from_secs(30), async {
            while let Some(line) = self.stdout.next_line().await? {
                if line.split_whitespace().next() == Some(keyword) {
                    return Ok(line);
                }
            }
            bail!("Pikafish closed stdout while waiting for {keyword}")
        })
        .await
        .with_context(|| format!("Pikafish timed out waiting for {keyword}"))?
    }

    async fn run(mut self, mut receiver: mpsc::Receiver<SearchRequest>) -> Result<()> {
        while let Some(request) = receiver.recv().await {
            if request.reply.is_closed() {
                continue;
            }
            // 即使请求方中途取消，也要读完本次 bestmove，避免串到下一局。
            let result = self.search(&request.position).await;
            let failed = result.is_err();
            let _ = request.reply.send(result);
            if failed {
                bail!("Pikafish search failed, stopping worker");
            }
        }
        self.send("quit").await?;
        timeout(Duration::from_secs(5), self.child.wait()).await??;
        Ok(())
    }

    async fn search(&mut self, position: &str) -> Result<String> {
        self.send(position).await?;
        self.send(&format!("go nodes {}", self.nodes)).await?;
        self.read_until("bestmove").await
    }
}

fn position_command(game: &ChessGame) -> String {
    let mut command = match game.initial_fen() {
        None => String::from("position startpos"),
        Some(fen) => {
            let mut fields = fen.split_whitespace();
            let board = fields
                .next()
                .unwrap()
                .replace('H', "N")
                .replace('h', "n")
                .replace('E', "B")
                .replace('e', "b");
            let side = if fields.next() == Some("b") { "b" } else { "w" };
            let no_capture = fields.nth(2).unwrap_or("0");
            let fullmove = fields.next().unwrap_or("1");
            format!("position fen {board} {side} - - {no_capture} {fullmove}")
        }
    };
    for (index, mv) in game.moves().enumerate() {
        if index == 0 {
            command.push_str(" moves");
        }
        write!(command, " {mv}").unwrap();
    }
    command
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::rule::Square;

    #[test]
    fn position_command_tracks_moves_and_maps_fen_pieces() {
        let mut game = ChessGame::start_pos();
        assert_eq!(position_command(&game), "position startpos");
        for row in [7, 2] {
            game.apply_move(Move::new(Square::new(7, row), Square::new(4, row)))
                .unwrap();
        }
        assert_eq!(position_command(&game), "position startpos moves h2e2 h7e7");
        game.undo_move();
        assert_eq!(position_command(&game), "position startpos moves h2e2");

        let fen_game = ChessGame::from_fen("3ak4/9/4e4/9/9/9/9/4E4/9/3HK4 b - - 3 12").unwrap();
        assert_eq!(
            position_command(&fen_game),
            "position fen 3ak4/9/4b4/9/9/9/9/4B4/9/3NK4 b - - 3 12"
        );
    }
}
