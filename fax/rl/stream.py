"""
Playing a frame at a time with a key-value cache: each frame goes through the transformer once,
and its keys and values are kept for the next seq_len - 1 frames, instead of the whole window of
seq_len frames going through it again every frame (what eval does). About seq_len times less
work per frame.

Exact while a game is shorter than the window. After that it is not quite what eval plays: eval
starts every window afresh, so the window's oldest frame sees nothing before it, while a cached
frame's keys and values were made when it was new, with the seq_len frames before it; through
the layers, frames up to n_layers * seq_len back leave a trace. `python -m fax.rl.stream` measures
how far apart the two are.
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from fax.model import Model, _CausalSelfAttentionRelativePosition, _CausalSelfAttentionRoPE

CATEGORICAL = ('stage', 'ego_character', 'opponent_character', 'ego_action', 'opponent_action')


def _one_frame(inputs: TensorDict) -> TensorDict:
    """(n,) inputs as a window of one frame (n, 1), as _embed_inputs takes it: its categorical
    inputs keep a last axis of 1 (squeeze(-2) would otherwise take the frame axis)."""
    out = inputs[:, None].clone()
    for key in CATEGORICAL:
        out[key] = inputs[key].reshape(len(inputs), 1, 1)
    return out


def _sample_heads(
    model: Model, x: torch.Tensor, temperature: float, generator: Optional[torch.Generator] = None
) -> TensorDict:
    """
    model._decode_autoregressive without targets, sampling by Gumbel-max (the argmax of the
    logits plus Gumbel noise is a draw from their softmax) rather than torch.distributions,
    whose argument checks cannot run inside a CUDA graph.
    """
    heads = {
        'c_stick': model.c_stick_head,
        'main_stick': model.main_stick_head,
        'buttons': model.button_head,
        'shoulder': model.shoulder_head,
    }
    outputs = {}
    previous: list = []
    for name, head in heads.items():
        logits = head(torch.cat([x, *previous], dim=-1))
        u = torch.rand(logits.shape, device=logits.device, generator=generator).clamp(1e-20, 1.0)
        index = (logits.float() / temperature - torch.log(-torch.log(u))).argmax(-1)
        chosen = F.one_hot(index, logits.shape[-1]).to(x.dtype)
        outputs[name] = (chosen - 1) * 1e4
        previous.append(chosen)
    return TensorDict(outputs, batch_size=x.shape[:2])


class StreamingPolicy:
    """
    `model` playing `n` rows a frame at a time. Its parameters are used as they are at each
    call, but the cache holds keys and values made with the parameters of their frame's time:
    after an update, `rebuild` them.
    """

    def __init__(
        self, model: Model, n: int, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        self.model = model
        self.n = n
        self.L = model.block_size
        blocks = list(model.transformer['h'])
        attn = blocks[0].attn
        self.rope = isinstance(attn, _CausalSelfAttentionRoPE)
        assert self.rope or isinstance(attn, _CausalSelfAttentionRelativePosition)
        self.H, self.hs = attn.n_heads, attn.hs
        # RoPE: a key is rotated by its frame's number in the game; q . k depends only on how
        # far apart they are, so the numbers can go past L (angles in float64, as they get large)
        self.inv_freq = 1.0 / (
            10000 ** (torch.arange(0, self.hs, 2, device=device).double() / self.hs)
        )
        shape = (len(blocks), n, self.H, self.L, self.hs)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        # per row: frames played in its game so far; a frame's keys go to slot t % L
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.slots = torch.arange(self.L, device=device)
        self.rows = torch.arange(n, device=device)
        # what the presses are drawn with (None: torch's global generator)
        self.generator: Optional[torch.Generator] = None

    def rotate(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """RoPE as the model's: x (n, H, P, hs) at frame numbers pos (n, P)."""
        angles = pos.double()[:, None, :, None] * self.inv_freq  # (n, 1, P, hs/2)
        cos = angles.cos().repeat(1, 1, 1, 2).float()
        sin = angles.sin().repeat(1, 1, 1, 2).float()
        x1, x2 = x.chunk(2, dim=-1)
        return (x * cos + torch.cat((-x2, x1), dim=-1) * sin).to(x.dtype)

    def reset(self, rows: torch.Tensor) -> None:
        """New games in these rows: forget what came before."""
        self.t[rows] = 0

    def distances(self) -> torch.Tensor:
        """(n, L): how many frames before the current one each slot's frame is; >= L if empty."""
        cur = self.t % self.L  # the current frame's slot
        d = (cur[:, None] - self.slots[None, :]) % self.L
        return torch.where(d <= self.t[:, None], d, torch.full_like(d, self.L))

    @torch.no_grad()
    def step(self, inputs: TensorDict, temperature: float = 1.0, heads: bool = True):
        """
        The presses of every row for its next frame, `inputs` (n,) being that frame (without
        `heads`: the final hidden state (n, 1, D) instead).
        """
        model = self.model
        x = model._embed_inputs(_one_frame(inputs))  # (n, 1, input)
        x = model.transformer['proj_down'](x)
        cur = self.t % self.L
        d = self.distances()  # (n, L)
        valid = d < self.L
        scale = 1.0 / math.sqrt(self.hs)
        for i, block in enumerate(model.transformer['h']):
            attn = block.attn
            h = block.ln_1(x)
            q, k, v = attn.c_attn(h).split(attn.n_embd, dim=2)
            q = q.view(self.n, 1, self.H, self.hs).transpose(1, 2)  # (n, H, 1, hs)
            k = k.view(self.n, 1, self.H, self.hs).transpose(1, 2)
            if self.rope:
                q, k = self.rotate(q, self.t[:, None]), self.rotate(k, self.t[:, None])
            self.k[i, self.rows, :, cur] = k[:, :, 0].to(self.k.dtype)
            self.v[i, self.rows, :, cur] = v.view(self.n, self.H, self.hs).to(self.v.dtype)
            if self.rope:
                y = F.scaled_dot_product_attention(
                    q,
                    self.k[i].to(q.dtype),
                    self.v[i].to(q.dtype),
                    attn_mask=valid[:, None, None, :],
                    scale=scale,
                )
                y = y.transpose(1, 2).reshape(self.n, 1, attn.n_embd)
                x = x + attn.c_proj(y)
                x = x + block.mlp(block.ln_2(x))
                continue
            # relative position: distance d scores q . Er[L - 1 - d], as skew() lays it out
            QEr = q @ attn.Er.transpose(0, 1).to(q.dtype)  # (n, H, 1, L)
            index = (self.L - 1 - d.clamp(max=self.L - 1))[:, None, None, :].expand(
                -1, self.H, 1, -1
            )
            Srel = QEr.gather(-1, index)
            bias = (Srel * scale).masked_fill(~valid[:, None, None, :], float('-inf'))
            y = F.scaled_dot_product_attention(
                q,
                self.k[i].to(q.dtype),
                self.v[i].to(q.dtype),
                attn_mask=bias.to(q.dtype),
                scale=scale,
            )
            y = y.transpose(1, 2).reshape(self.n, 1, attn.n_embd)
            x = x + attn.c_proj(y)
            x = x + block.mlp(block.ln_2(x))
        x = model.transformer['ln_f'](x)
        self.t += 1
        if not heads:
            return x
        return _sample_heads(model, x, temperature, self.generator)[:, 0]

    @torch.no_grad()
    def graphed(self, example: TensorDict, temperature: float = 1.0):
        """
        `step` captured as a CUDA graph, called like it: one launch per frame instead of one per
        kernel. Run under the same autocast as play. Capturing runs a few steps on `example`, so
        it is best done before play (the frame counters are put back; the cache is not, which
        does not matter as nothing in it is valid yet).
        """
        t0 = self.t.clone()
        static_in = example.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.step(static_in, temperature)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        if self.generator is not None:
            graph.register_generator_state(self.generator)
        with torch.cuda.graph(graph):
            static_out = self.step(static_in, temperature)
        self.t.copy_(t0)

        def step(inputs: TensorDict) -> TensorDict:
            static_in.update_(inputs)
            graph.replay()
            return static_out.clone()

        return step

    @torch.no_grad()
    def rebuild(self, window: TensorDict, n_frames: torch.Tensor) -> None:
        """
        The cache from scratch, with the current parameters: `window` (n, L) holds each row's last
        min(n_frames, L) frames from index 0 on, as play_and_learn keeps them.
        """
        model = self.model
        x = model._embed_inputs(window)
        x = model.transformer['proj_down'](x)
        m = n_frames.clamp(max=self.L)  # frames in each row's window
        for i, block in enumerate(model.transformer['h']):
            attn = block.attn
            h = block.ln_1(x)
            _, k, v = attn.c_attn(h).split(attn.n_embd, dim=2)
            k = k.view(self.n, self.L, self.H, self.hs).transpose(1, 2)
            v = v.view(self.n, self.L, self.H, self.hs).transpose(1, 2)
            # window index j holds frame n_frames - m + j, which lives in slot of that frame
            frame = n_frames[:, None] - m[:, None] + self.slots[None, :]
            slot = frame % self.L
            if self.rope:
                k = self.rotate(k, frame)
            self.k[i].scatter_(2, slot[:, None, :, None].expand_as(k), k.to(self.k.dtype))
            self.v[i].scatter_(2, slot[:, None, :, None].expand_as(v), v.to(self.v.dtype))
            x = block(x)
        self.t.copy_(n_frames)

    @torch.no_grad()
    def rebuild_sliding(
        self, frames: TensorDict, game: torch.Tensor, n_frames: torch.Tensor
    ) -> None:
        """
        The cache from scratch with the current parameters, exactly as playing would have made
        it (Model.features_sliding): `frames` (n, S) are each row's last S frames, the newest
        last, `game` (n, S) their game ids, `n_frames` (n,) how many frames of its current game
        each row has played. Exact when S >= n_layers * (L - 1) + L, or when every row's game
        started within the S frames.
        """
        from fax.model import _pad_time, _SlidingWindow

        model = self.model
        L, S = self.L, frames.shape[1]
        assert S >= L
        pad = -S % L
        g = game
        if pad:
            frames = _pad_time(frames, pad)
            fill = torch.arange(pad, device=g.device) + g.max() + 1
            g = torch.cat([g, fill.expand(len(g), pad)], dim=1)
        window = _SlidingWindow(g, L)
        x = model._embed_inputs(frames)
        x = model.transformer['proj_down'](x)
        # the last L real frames: frame numbers in their row's game (older games' come out
        # negative or too far back, and distances() never lets them be seen)
        pos = torch.arange(S - L, S, device=x.device)
        frame = n_frames[:, None] - S + pos[None, :]
        slot = frame % self.L
        for i, block in enumerate(model.transformer['h']):
            attn = block.attn
            h = block.ln_1(x)
            _, k, v = attn.c_attn(h[:, S - L : S]).split(attn.n_embd, dim=2)
            k = k.view(self.n, L, self.H, self.hs).transpose(1, 2)
            v = v.view(self.n, L, self.H, self.hs).transpose(1, 2)
            if self.rope:
                k = self.rotate(k, frame)
            self.k[i].scatter_(2, slot[:, None, :, None].expand_as(k), k.to(self.k.dtype))
            self.v[i].scatter_(2, slot[:, None, :, None].expand_as(v), v.to(self.v.dtype))
            x = block.sliding(x, window)
        self.t.copy_(n_frames)


def _compare() -> None:
    """Head distributions of the cached and the full-window model on the same frames."""
    import argparse

    import numpy as np

    from fax.config import get_cfg_defaults
    from fax.rl.selfplay import HEADS
    from fax.rl.sim import SimEnv, SimGames
    from fax.rl.simeval import load

    parser = argparse.ArgumentParser(description=_compare.__doc__)
    parser.add_argument('--agent', default='masterfox-2k')
    parser.add_argument('--lanes', type=int, default=8)
    parser.add_argument('--frames', type=int, default=1200)
    parser.add_argument('--fp32', action='store_true', help='Both in float32, not bf16.')
    args = parser.parse_args()
    cfg = get_cfg_defaults()
    device = torch.device('cuda')
    torch.manual_seed(0)
    model = load(cfg, args.agent, device)
    L, n = model.block_size, args.lanes
    sim = SimGames(n, seed=1, data_dir='data/msl')
    env = SimEnv(sim, [model.preprocessor], [(0, 0)] * n)
    rows = 2 * n

    # the full-window model plays, as eval does; every frame's inputs and presses are kept
    frames, presses = [], []
    frame = env.frame(0)
    assert frame is not None
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=not args.fp32):
        for t in range(args.frames):
            frames.append(frame[0].to(device))
            window, last = _padded(frames[-L:], L)
            out = model(window, temperature=1.0)[:, last]
            presses.append(TensorDict({h: out[h] > -1 for h in HEADS}, batch_size=(rows,)))
            env.send(out, torch.arange(rows, device=device))
            frame = env.frame(0)
            assert frame is not None and not frame[2].any(), 'a game ended; use fewer frames'
        # the same frames, scored with the presses made, by both
        dtype = torch.float32 if args.fp32 else torch.bfloat16
        stream = StreamingPolicy(model, rows, device, dtype)
        gap = {h: np.zeros(args.frames) for h in HEADS}
        for t in range(args.frames):
            target = presses[t].float()
            window, last = _padded(frames[max(0, t - L + 1) : t + 1], L)
            done, _ = _padded(presses[max(0, t - L + 1) : t + 1], L)
            ref = model(window, done.float())[:, last]
            got = stream.step(frames[t], heads=False)
            got = model._decode_autoregressive(got, target[:, None], 1.0)[:, 0]
            for h in HEADS:
                p = F.softmax(ref[h].float(), -1)
                q = F.softmax(got[h].float(), -1)
                gap[h][t] = 0.5 * (p - q).abs().sum(-1).mean().item()  # total variation
    for h in HEADS:
        g = gap[h]
        print(
            f'{h:11s} total variation: frames < {L}: mean {g[:L].mean():.4f} max {g[:L].max():.4f}'
            f' | after: mean {g[L:].mean():.4f} p99 {np.percentile(g[L:], 99):.4f}'
            f' max {g[L:].max():.4f}'
        )


def _padded(frames: list, L: int):
    """The frames as a window of L, the last repeated after them (as eval's window, causal), and
    the index of the last."""
    k = len(frames)
    return torch.stack(frames + [frames[-1]] * (L - k), dim=1), k - 1


if __name__ == '__main__':
    _compare()
