"""
Muon for the transformer blocks, AdamW for everything else, as one optimizer.

Muon (Keller Jordan, https://kellerjordan.github.io/posts/muon/) keeps a momentum of the gradient of
each weight matrix and steps along that matrix made roughly orthogonal, so every direction moves
about as far, not only the few the gradient is large in. It is meant for hidden matrices:
embeddings, the first and last layers, biases and norms stay with AdamW. The step is scaled as in
"Muon is Scalable for LLM Training" (https://arxiv.org/abs/2502.16982), so one learning rate and
weight decay fit both halves.
"""

import math
from typing import Dict, List, Tuple

import torch
from torch import nn

# an odd polynomial that lifts every singular value in (0, 1] to somewhere around 1 in five rounds
_POLY = (3.4445, -4.7750, 2.0315)


def orthogonal(m: torch.Tensor, rounds: int = 5) -> torch.Tensor:
    """The matrices of `m` (..., a, b) with their singular values pulled to about 1."""
    wide = m.size(-2) <= m.size(-1)
    x = m if wide else m.mT
    x = x / torch.linalg.matrix_norm(x, keepdim=True).clamp_min(1e-12)
    c1, c3, c5 = _POLY
    for _ in range(rounds):
        gram = x @ x.mT
        x = c1 * x + (c3 * gram + c5 * gram @ gram) @ x
    return x if wide else x.mT


def split(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """The matrices inside the transformer blocks, and all other parameters."""
    hidden = {id(p) for n, p in model.named_parameters() if 'transformer.h.' in n and p.ndim == 2}
    params = [p for p in model.parameters() if p.requires_grad]
    return [p for p in params if id(p) in hidden], [p for p in params if id(p) not in hidden]


class Muon(torch.optim.Optimizer):
    """`parts`: how many matrices a weight holds on top of each other, by its rows over its
    columns when that is 3 (the queries, keys and values of c_attn); each is made orthogonal
    alone."""

    def __init__(
        self,
        model: nn.Module,
        lr: float,
        weight_decay: float,
        betas: Tuple[float, float] = (0.9, 0.999),
        momentum: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        hidden, rest = split(model)
        assert hidden, 'no transformer blocks in this model'
        defaults: Dict = {
            'lr': lr,
            'weight_decay': weight_decay,
            'betas': betas,
            'momentum': momentum,
            'eps': eps,
        }
        super().__init__(
            [{'params': hidden, 'muon': True}, {'params': rest, 'muon': False}], defaults
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group['params'] if p.grad is not None]
            if not params:
                continue
            torch._foreach_mul_(params, 1 - group['lr'] * group['weight_decay'])
            (self._muon if group['muon'] else self._adam)(params, group)
        return loss

    def _muon(self, params: List[nn.Parameter], group: Dict) -> None:
        beta = group['momentum']
        for p in params:
            state = self.state[p]
            if not state:
                state['momentum'] = torch.zeros_like(p)
            state['momentum'].lerp_(p.grad, 1 - beta)
            ahead = torch.lerp(p.grad, state['momentum'], beta)  # Nesterov: one step ahead
            rows, cols = p.shape
            parts = 3 if rows == 3 * cols else 1
            step = orthogonal(ahead.view(parts, rows // parts, cols))
            scale = 0.2 * math.sqrt(max(rows // parts, cols))
            p.add_(step.reshape(rows, cols), alpha=-group['lr'] * scale)

    def _adam(self, params: List[nn.Parameter], group: Dict) -> None:
        b1, b2 = group['betas']
        for p in params:
            state = self.state[p]
            if not state:
                state.update(step=0, mean=torch.zeros_like(p), square=torch.zeros_like(p))
            state['step'] += 1
        grads = [p.grad for p in params]
        means = [self.state[p]['mean'] for p in params]
        squares = [self.state[p]['square'] for p in params]
        t = self.state[params[0]]['step']
        torch._foreach_lerp_(means, grads, 1 - b1)
        torch._foreach_mul_(squares, b2)
        torch._foreach_addcmul_(squares, grads, grads, 1 - b2)
        size = torch._foreach_sqrt(squares)
        torch._foreach_div_(size, math.sqrt(1 - b2**t))
        torch._foreach_add_(size, group['eps'])
        torch._foreach_addcdiv_(params, means, size, -group['lr'] / (1 - b1**t))
