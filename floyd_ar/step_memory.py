"""Recurrent FloydNet with optional attention over completed steps."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .autoregressive import RecurrentFloydNet


class StepMemoryFloydNet(RecurrentFloydNet):
    def __init__(self, dim, heads, max_steps, memory=True):
        super().__init__(dim, heads, max_steps, shared=True, adaptive=False)
        self.memory = memory
        self.checkpoint_blocks = False
        if memory:
            self.write = nn.Linear(2 * dim, dim)
            self.read = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.gate = nn.Linear(2 * dim, dim)
            nn.init.constant_(self.gate.bias, 2.0)

    def forward(self, d):
        base, h, prev = self.initial(d)
        history = []
        outputs = []
        for t in range(self.max_steps):
            old_h = h
            x = self.input_norm(h + base + self.feedback(prev.unsqueeze(-1)))
            if self.checkpoint_blocks and self.training:
                proposal = checkpoint(self.blocks[0], x, use_reentrant=False)
            else:
                proposal = self.blocks[0](x)
            if self.memory and history:
                q = proposal.mean((1, 2)).unsqueeze(1)
                past = torch.stack(history, dim=1)
                context, _ = self.read(q, past, past, need_weights=False)
                gate = self.gate(torch.cat(
                    [proposal, context[:, :, None].expand_as(proposal)], dim=-1
                )).sigmoid()
                h = h + gate * (proposal - h)
            else:
                h = proposal
            z = self.output_norm(h)
            scores = self.edge_head(z).squeeze(-1)
            scores = (scores + scores.transpose(1, 2)) / 2
            if self.memory:
                token = self.write(torch.cat([z.mean((1, 2)),
                                              (h - old_h).mean((1, 2))], -1))
                history.append(token)
            prev = self.next_prediction(scores)
            outputs.append(scores)
        return torch.stack(outputs, dim=1)
