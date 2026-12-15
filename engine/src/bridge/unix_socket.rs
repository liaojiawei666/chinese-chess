use std::io;

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{UnixListener, UnixStream},
};

const MAX_FRAME_SIZE: usize = 64 * 1024 * 1024;

pub(crate) struct UnixSocketServer {
    stream: UnixStream,
}

impl UnixSocketServer {
    #[cfg(test)]
    pub(super) fn pair() -> io::Result<(Self, UnixStream)> {
        let (stream, peer) = UnixStream::pair()?;
        Ok((Self { stream }, peer))
    }

    pub(crate) async fn accept(listener: &UnixListener) -> io::Result<Self> {
        let (stream, _) = listener.accept().await?;
        Ok(Self { stream })
    }

    /// 以小端 u32 标记正文的字节数。
    pub(crate) async fn write_frame(&mut self, req: &[u8]) -> io::Result<()> {
        write_frame(&mut self.stream, req).await
    }

    pub(crate) fn split(
        &mut self,
    ) -> (
        tokio::net::unix::ReadHalf<'_>,
        tokio::net::unix::WriteHalf<'_>,
    ) {
        self.stream.split()
    }
}

pub(super) async fn write_frame(
    stream: &mut (impl tokio::io::AsyncWrite + Unpin),
    req: &[u8],
) -> io::Result<()> {
    assert!(
        (1..=MAX_FRAME_SIZE).contains(&req.len()),
        "invalid request size"
    );
    stream.write_u32_le(req.len() as u32).await?;
    stream.write_all(req).await
}

pub(super) async fn read_frame(
    stream: &mut (impl tokio::io::AsyncRead + Unpin),
) -> io::Result<Vec<u8>> {
    let len = stream.read_u32_le().await? as usize;
    if !(1..=MAX_FRAME_SIZE).contains(&len) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid response size",
        ));
    }
    let mut response = vec![0; len];
    stream.read_exact(&mut response).await?;
    Ok(response)
}
