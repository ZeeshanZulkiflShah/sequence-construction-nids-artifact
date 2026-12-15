"""29-field native matched focal readout. Scientific definitions retained from the recorded implementation.
No private job orchestration or fitted inputs are included.
"""
import numpy as np
import hashlib
import math, random
import torch
from torch import nn

class Encoder(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 128, padding_idx=0)
        pe = torch.zeros(512, 128)
        pos = torch.arange(512).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, 128, 2).float() * (-math.log(10000.0) / 128))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe, persistent=False)
        layer = nn.TransformerEncoderLayer(128, 4, 512, 0.1, 'gelu', batch_first=True, norm_first=True, layer_norm_eps=1e-05, bias=True)
        self.enc = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(128, 10)

    def states(self, ids, mask):
        return self.enc(self.emb(ids) + self.pe[:ids.shape[1]], src_key_padding_mask=~mask.bool())

    def forward(self, ids, mask, focal):
        if not bool(torch.all(focal.sum(1) == 29)) or bool(torch.any(focal & ~mask)):
            raise ValueError('Exactly29 valid focal fields required')
        hidden = self.states(ids, mask)
        pooled = (hidden * focal[:, :, None]).sum(1) / 29
        return self.head(self.drop(pooled))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)

def state_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
