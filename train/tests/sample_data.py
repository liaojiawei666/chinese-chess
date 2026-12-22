import struct

import config as cfg

STATE = struct.Struct(f"<{cfg.SQUARES}sbBB" + "HB" * (cfg.HISTORY - 1))
POSITION = struct.Struct(STATE.format + "H")
FRAME_LENGTH = struct.Struct("<I")
SAMPLE_SIZE = struct.Struct("<H")


def row(value, ply=0):
    board = bytes([1]) + bytes(89)
    position = POSITION.pack(board, 1, 20, ply, 90, 8, *([0] * 10), 3)
    return position + struct.pack("<HHHHfHff", 18, 9, 27, 18, 0.25, 9, 0.75, value)


def write_frame(stream, rows):
    data = b"".join(SAMPLE_SIZE.pack(len(r) + SAMPLE_SIZE.size) + r for r in rows)
    stream.write(FRAME_LENGTH.pack(len(data)))
    stream.write(data)
