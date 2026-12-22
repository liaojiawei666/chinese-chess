"""文件层负责帧和长度头，训练与验证只接收独立样本。"""
from pathlib import Path
from struct import Struct

FRAME_HEADER = Struct("<I")
SAMPLE_HEADER = Struct("<H")


def read_frame(stream) -> list[bytes]:
    header = stream.read(FRAME_HEADER.size)
    if not header:
        return []
    if len(header) != FRAME_HEADER.size:
        raise ValueError("损坏的样本帧头")
    size, = FRAME_HEADER.unpack(header)
    data = stream.read(size)
    if not size or len(data) != size:
        raise ValueError("损坏的样本帧")
    rows = []
    offset = 0
    while offset < size:
        if offset + SAMPLE_HEADER.size > size:
            raise ValueError("训练样本长度无效")
        length, = SAMPLE_HEADER.unpack_from(data, offset)
        end = offset + length
        if length <= SAMPLE_HEADER.size or end > size:
            raise ValueError("训练样本长度无效")
        rows.append(data[offset + SAMPLE_HEADER.size:end])
        offset = end
    return rows


def iter_samples(path: Path):
    with path.open("rb") as stream:
        while rows := read_frame(stream):
            yield from rows


def write_frame(stream, rows):
    data = b"".join(SAMPLE_HEADER.pack(len(row) + SAMPLE_HEADER.size) + row for row in rows)
    if not data:
        raise ValueError("不能写入空样本帧")
    stream.write(FRAME_HEADER.pack(len(data)))
    stream.write(data)
