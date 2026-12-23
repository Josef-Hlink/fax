"""
The sliding-window pass (Model.features_sliding) for the last frames of a sequence only.

The learner scores the last `rollout` frames of a sequence and needs n_layers * seq_len frames
before them as context, but no layer needs all of those: the last layer's queries are the scored
frames, its keys reach one window (seq_len) further back, the layer below makes those, and so on
down. `features_cropped` computes in each layer only the frames the layers above it read. The
scored frames come out the same, and so do the gradients.

`features_memory` goes further, as Transformer-XL trains: what came before the scored frames is
given, as every layer's input for them (the memory, from features_cropped), and is not learned
through. Each layer then computes the scored frames only. The frames come out the same with the
weights that made the memory; the gradients leave out the path through the context.
"""

import math
from typing import List, Optional

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from fax.model import SLIDING_TABLE, Model, _CausalSelfAttentionRoPE


def features_cropped(
    model: Model,
    inputs: TensorDict,
    game: Optional[torch.Tensor],
    last: int,
    memory: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    """
    model.features_sliding(inputs, game)[:, -last:]. T and `last` must be multiples of the
    window: the chunks then stay where features_sliding cuts them. Into `memory`, if given, goes
    every layer's input for the last seq_len + last frames.
    """
    B, T, _ = inputs['gamestate'].shape
    L = model.block_size
    assert T % L == 0 and last % L == 0 and 0 < last <= T, f'{T} and {last} in windows of {L}'
    if game is None:
        game = torch.zeros(B, T, dtype=torch.long, device=inputs.device)
    blocks = list(model.transformer['h'])
    # frames each layer puts out; its keys come from one window more, as far as there is one
    outs = [min(T, last + L * above) for above in range(len(blocks) - 1, -1, -1)]

    x = _embed(model, inputs[:, T - min(T, outs[0] + L) :])
    for block, n_out in zip(blocks, outs):
        n_in = min(T, n_out + L)
        x = x[:, x.shape[1] - n_in :]
        if memory is not None:
            memory.append(x[:, n_in - min(n_in, last + L) :])
        x = _block(block, x, game[:, T - n_in :], n_out)
    return model.transformer['ln_f'](x)


def features_memory(
    model: Model, inputs: TensorDict, game: torch.Tensor, memory: List[torch.Tensor]
) -> torch.Tensor:
    """
    The output for the S frames of `inputs` (B, S), at most a window or whole windows of them,
    after the L frames whose layer inputs are `memory` (n_layers of (B, L, D)); `game`
    (B, L + S), the ids of both.
    """
    S = inputs.batch_size[1]
    x = _embed(model, inputs)
    for block, before in zip(model.transformer['h'], memory):
        x = _block(block, torch.cat([before.to(x.dtype), x], dim=1), game, S)
    return model.transformer['ln_f'](x)


def _embed(model: Model, inputs: TensorDict) -> torch.Tensor:
    x = model._embed_inputs(inputs)
    return model.transformer['drop'](model.transformer['proj_down'](x))


def _block(block, x: torch.Tensor, game: torch.Tensor, n_out: int) -> torch.Tensor:
    """block.sliding(x, ...)[:, -n_out:], computing only what those frames need."""
    x = x[:, x.shape[1] - n_out :] + _attend(block.attn, block.ln_1(x), game, n_out)
    return x + block.mlp(block.ln_2(x))


def _attend(attn, h: torch.Tensor, game: torch.Tensor, n_out: int) -> torch.Tensor:
    """
    attn.sliding(h, window)[:, -n_out:], h being those frames, with the window before them or
    (at the start of the sequence) without. The queries go in chunks of a window, each against
    its own chunk and the window before; fewer frames than a window are one shorter chunk.
    """
    B, T, D = h.shape
    L, H, hs = attn.block_size, attn.n_heads, attn.hs
    C = min(L, n_out)  # frames in a chunk
    n = n_out // C
    assert n * C == n_out and T in (n_out, n_out + L)
    q, k, v = (t.view(B, T, H, hs) for t in attn.c_attn(h).split(D, dim=2))
    rope = isinstance(attn, _CausalSelfAttentionRoPE)
    if rope:
        assert T <= SLIDING_TABLE
        q, k = _rotate(attn, q), _rotate(attn, k)
    q = q[:, T - n_out :].reshape(B * n, C, H, hs).transpose(1, 2)
    if T == n_out:  # nothing before the first chunk: a window of no game's
        k, v = (torch.cat([t.new_zeros(B, L, H, hs), t], dim=1) for t in (k, v))
        none = (game.min() - 1).expand(B, L)
        game = torch.cat([none, game], dim=1)

    def keys(t: torch.Tensor) -> torch.Tensor:
        """(B, L + n C, ...) -> (B, n, L + C, ...): every chunk after the window before it"""
        if n == 1:
            return t[:, None]
        t = t.view(B, n + 1, L, *t.shape[2:])
        return torch.cat([t[:, :-1], t[:, 1:]], dim=2)

    k, v = (keys(t).reshape(B * n, L + C, H, hs).transpose(1, 2) for t in (k, v))
    # how many frames back each key is, and whether it is in reach and of the same game
    i = torch.arange(C, device=h.device)
    d = L + i[:, None] - torch.arange(L + C, device=h.device)[None, :]
    mask = (game[:, L:].reshape(B, n, C)[..., None] == keys(game)[..., None, :]) & (
        (d >= 0) & (d < L)
    )
    mask = mask.view(B * n, 1, C, L + C)
    dropout = attn.dropout if attn.training else 0.0
    if rope:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)
    else:
        scale = 1.0 / math.sqrt(hs)
        QEr = q @ attn.Er.transpose(0, 1)  # (B * n, H, C, L): column r scores L - 1 - r back
        index = (L - 1 - d.clamp(0, L - 1)).expand(B * n, H, C, L + C)
        bias = (QEr.gather(-1, index) * scale).masked_fill(~mask, float('-inf'))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dropout, scale=scale)
    return attn.resid_dropout(attn.c_proj(y.transpose(1, 2).reshape(B, n_out, D)))


def _rotate(attn, x: torch.Tensor) -> torch.Tensor:
    """x (B, T, H, hs) rotated by each frame's place in the sequence: only distances matter."""
    T = x.shape[1]
    cos, sin = attn.sliding_cos[:T, None], attn.sliding_sin[:T, None]
    x1, x2 = x.chunk(2, dim=-1)
    return (x * cos + torch.cat((-x2, x1), dim=-1) * sin).to(x.dtype)
