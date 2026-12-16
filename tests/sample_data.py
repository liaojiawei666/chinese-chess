import struct

from position import POSITION


def row(value, ply=0):
    board = bytes([1]) + bytes(89)
    position = POSITION.pack(board, 1, 20, ply, 90, 8, *([0] * 10), 3)
    return position + struct.pack("<HHHHfHff", 18, 9, 27, 18, .25, 9, .75, value)
