import socket
import struct

# Rust 使用小端 u32 存储正文的字节数，不含帧头自身的 4 字节。
FRAME_LENGTH = struct.Struct("<I")


class UnixSocketClient:
    def __init__(self, path: str):
        self.conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.conn.connect(path)
            self.reader = self.conn.makefile("rb")
        except OSError:
            self.conn.close()
            raise

    def read_frame(self) -> bytes | None:
        """读取一帧正文，对端关闭连接时返回 None。"""
        header = self.reader.read(FRAME_LENGTH.size)
        if not header:
            return None
        (frame_bytes,) = FRAME_LENGTH.unpack(header)
        return self.reader.read(frame_bytes)

    def write_frame(self, data: bytes | bytearray) -> None:
        header = FRAME_LENGTH.pack(len(data))
        self.conn.sendall(header + data)

    def stop_reading(self) -> None:
        """唤醒阻塞在 read_frame 的接收线程。"""
        self.conn.shutdown(socket.SHUT_RD)

    def close(self) -> None:
        self.reader.close()
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
