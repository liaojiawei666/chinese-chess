"""棋盘独立编码，历史走法因果解码，每步只查询对应的棋盘。"""
import torch
from torch import nn

from .dataset import BOS


class DecoderBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.history = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.board = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, memory, causal):
        q = self.norm1(x)
        x = x + self.history(q, q, q, attn_mask=causal, need_weights=False)[0]
        # [B*T, 1, D] 查询 [B*T, 90, D]，避免跨时间读取未来棋盘。
        q = self.norm2(x).flatten(0, 1).unsqueeze(1)
        x = x + self.board(q, memory, memory, need_weights=False)[0].reshape_as(x)
        return x + self.ffn(self.norm3(x))


class MoveTransformer(nn.Module):
    def __init__(self, length=32, dim=128, heads=4, encoder_layers=4, decoder_layers=2):
        super().__init__()
        self.piece = nn.Embedding(15, dim)
        self.square = nn.Embedding(90, dim)
        self.side = nn.Embedding(2, dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, encoder_layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False
        )
        self.move = nn.Linear(2 * dim, dim)
        self.bos = nn.Parameter(torch.randn(dim))
        self.time = nn.Embedding(length, dim)
        self.decoder = nn.ModuleList(DecoderBlock(dim, heads) for _ in range(decoder_layers))
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 8100))
        self.register_buffer("causal", torch.ones(length, length, dtype=torch.bool).triu(1))

    def forward(self, boards, sides, moves, legal):
        t = moves.size(1)
        # 文件使用固定红黑坐标，显式加入行棋方。
        board = self.piece(boards) + self.square.weight
        board = board + self.side((sides > 0).long()).unsqueeze(2)
        memory = self.encoder(board.flatten(0, 1))

        action = moves.masked_fill(moves == BOS, 0)
        x = self.move(torch.cat((self.square(action // 90), self.square(action % 90)), -1))
        x = torch.where((moves == BOS).unsqueeze(-1), self.bos, x) + self.time.weight[:t]
        for block in self.decoder:
            x = block(x, memory, self.causal[:t, :t])
        # PAD 全部非法，使用有限值避免 softmax 出现 NaN。
        logits = self.output(x)
        return logits.masked_fill(~legal, torch.finfo(logits.dtype).min)
