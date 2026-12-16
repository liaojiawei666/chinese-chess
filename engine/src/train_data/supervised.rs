use anyhow::{Result, ensure};
use bytes::Bytes;
use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::PathBuf,
};
// 监督文件按帧读取。检查点保存下一帧偏移和未消费的帧尾，恢复无需扫描文件。
pub(super) struct SupervisedReader {
    reader: BufReader<File>,
    pub(super) offset: u64,
}

impl SupervisedReader {
    pub(super) fn open(path: PathBuf) -> Result<Self> {
        Ok(Self {
            reader: BufReader::new(File::open(path)?),
            offset: 0,
        })
    }

    pub(super) fn seek(&mut self, offset: u64) -> Result<()> {
        ensure!(
            offset <= self.reader.get_ref().metadata()?.len(),
            "supervised file too short"
        );
        self.reader.seek(SeekFrom::Start(offset))?;
        self.offset = offset;
        Ok(())
    }

    pub(super) fn read(&mut self) -> Result<Option<Bytes>> {
        let mut header = [0; 4];
        if self.reader.read(&mut header[..1])? == 0 {
            return Ok(None);
        }
        self.reader.read_exact(&mut header[1..])?;
        let size = u32::from_le_bytes(header) as usize;
        ensure!(
            (1..=64 * 1024 * 1024).contains(&size),
            "invalid supervised frame size"
        );
        let mut frame = vec![0; size];
        self.reader.read_exact(&mut frame)?;
        self.offset += 4 + size as u64;
        Ok(Some(frame.into()))
    }
}
