"""Recurrent FloydNet with optional adaptive stopping."""
import math
import torch
from torch import nn
from .floydnet import PivotalAttentionBlock

class RecurrentFloydNet(nn.Module):
    def __init__(self, dim, heads, max_steps, shared=True, adaptive=True, prior_halt=0.2):
        super().__init__()
        self.max_steps = max_steps
        self.shared = shared
        self.adaptive = adaptive
        self.embed = nn.Linear(2, dim)
        self.feedback = nn.Linear(1, dim, bias=False)
        self.input_norm = nn.LayerNorm(dim)
        self.output_norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([
            PivotalAttentionBlock(dim, heads, activation_fn='silu', norm_fn='layernorm', dropout=0.0)
            for _ in range(1 if shared else max_steps)
        ])
        self.edge_head = nn.Linear(dim, 1)
        self.stop_head = nn.Sequential(nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, 1)) if adaptive else None
        if adaptive:
            nn.init.zeros_(self.stop_head[-1].weight)
            nn.init.constant_(self.stop_head[-1].bias, math.log(prior_halt / (1 - prior_halt)))

    def initial(self, d):
        eye = torch.eye(d.shape[1], device=d.device).expand_as(d)
        base = self.embed(torch.stack([d, eye], dim=-1))
        return base, torch.zeros_like(base), torch.zeros_like(d)

    def step(self, base, h, prev, t):
        x = self.input_norm(h + base + self.feedback(prev.unsqueeze(-1)))
        h = self.blocks[0 if self.shared else t](x)
        z = self.output_norm(h)
        logits = self.edge_head(z).squeeze(-1)
        logits = (logits + logits.transpose(1, 2)) / 2
        q = None
        if self.adaptive:
            pooled = torch.cat([z.mean((1, 2)), z.amax((1, 2))], dim=-1)
            q = self.stop_head(pooled).squeeze(-1).sigmoid()
        return h, logits, q

    def next_prediction(self, logits):
        mask = ~torch.eye(logits.shape[1], device=logits.device, dtype=torch.bool)
        return logits.sigmoid() * mask

    def forward(self, d):
        base, h, prev = self.initial(d)
        logits, mass = [], []
        survival = torch.ones(len(d), device=d.device)
        for t in range(self.max_steps):
            h, scores, q = self.step(base, h, prev, t)
            prev = self.next_prediction(scores)
            logits.append(scores)
            if t == self.max_steps - 1:
                mass.append(survival)
            elif self.adaptive:
                mass.append(survival * q)
                survival = survival * (1 - q)
            else:
                mass.append(torch.zeros_like(survival))
        return torch.stack(logits, dim=1), torch.stack(mass, dim=1)
