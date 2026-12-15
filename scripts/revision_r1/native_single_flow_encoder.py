"""Native-label single-flow encoder and optimizer groups. Scientific definitions retained from the recorded implementation.
No private job orchestration or fitted inputs are included.
"""
import torch
from torch import nn

class A36Encoder(nn.Module):

    def __init__(self, vocab_size, n_classes):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, 256, padding_idx=0)
        self.pos = nn.Embedding(512, 256)
        layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=1024, dropout=0.1, activation='gelu', batch_first=True, norm_first=False, layer_norm_eps=1e-05, bias=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2, norm=None, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, n_classes))

    def forward(self, ids):
        if ids.ndim != 2 or not 0 < ids.shape[1] <= 512:
            raise ValueError('Input must have 1..512 tokens per row')
        valid = ids.ne(0)
        if not valid.any(dim=1).all():
            raise ValueError('All-padding row forbidden')
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        x = self.enc(x, src_key_padding_mask=~valid, is_causal=False)
        m = valid.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(1) / m.sum(1)
        return self.head(pooled)

def optimizer_groups(model):
    decay = []
    no_decay = []
    dn = []
    nnames = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
            dn.append(name)
        else:
            no_decay.append(p)
            nnames.append(name)
    return ([{'params': decay, 'weight_decay': 0.01}, {'params': no_decay, 'weight_decay': 0.0}], {'decay': dn, 'no_decay': nnames})

def make_optimizer(model):
    groups, names = optimizer_groups(model)
    return (torch.optim.AdamW(groups, lr=0.0001, betas=(0.9, 0.999), eps=1e-08), names)
