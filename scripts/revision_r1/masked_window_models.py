"""Masked priority-window Encoder and BiGRU. Scientific definitions retained from the recorded implementation.
No private job orchestration or fitted inputs are included.
"""
import numpy as np
import hashlib
import math, random
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class Encoder(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 256, padding_idx=0)
        pe = torch.zeros(8192, 256, dtype=torch.float32)
        pos = torch.arange(8192, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, 256, 2, dtype=torch.float32) * (-math.log(10000.0) / 256))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe, persistent=False)
        layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=1024, dropout=0.1, batch_first=True, activation='gelu', norm_first=True, layer_norm_eps=1e-05, bias=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(256, 7)

    def forward(self, ids, mask):
        x = self.emb(ids) + self.pe[:ids.size(1)].unsqueeze(0)
        h = self.enc(x, src_key_padding_mask=~mask.bool())
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.head(self.drop((h * m).sum(1) / m.sum(1).clamp_min(1)))

class BiGRU(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 256, padding_idx=0)
        self.gru = nn.GRU(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(256, 7)

    def forward(self, ids, mask):
        x = self.emb(ids)
        lengths = mask.sum(1).cpu().to(torch.long)
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=ids.shape[1])
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.head(self.drop((h * m).sum(1) / m.sum(1).clamp_min(1)))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
