from __future__ import annotations

import math
from typing import Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from fax.config import CFG, create_parser, parse_args
from fax.processing.preprocessor import Preprocessor
from fax.utils.constants import (
    ACTION_EMBEDDING_DIM,
    CHARACTER_EMBEDDING_DIM,
    NUM_ACTIONS,
    NUM_CHARACTERS,
    NUM_PROJECTILE_TYPES,
    NUM_STAGES,
    PROJECTILE_ENCODING_DIM,
    PROJECTILE_SLOT_FEATURES,
    PROJECTILE_TYPE_EMBEDDING_DIM,
    STAGE_EMBEDDING_DIM,
)

HEADS = ('detached', 'autoregressive')


class Model(nn.Module):
    """
    GPT with 4 MLP heads for controller components, in the order c_stick -> main_stick -> buttons
    -> shoulder; each head also sees the ones before it.

    With heads 'detached', a head sees the earlier heads' logits. Those are a function of the
    same transformer output, so the heads are in effect independent, and play samples each part
    of a press on its own. With 'autoregressive', a head sees the earlier parts of the press as
    one-hots: in training the true ones (teacher forcing), in play the ones just sampled, so the
    press is drawn from the joint distribution, e.g. B together with the stick direction it goes
    with.
    """

    def __init__(self, preprocessor: Preprocessor, cfg: CFG) -> None:
        super().__init__()
        self.preprocessor = preprocessor
        self.block_size = cfg.model.seq_len
        self.input_size = preprocessor.input_size
        # at eval, the gamestate buffer is as wide as the agent with the most inputs
        self.gamestate_dim = preprocessor.input_config.input_shapes_by_head['gamestate'][0]
        self.n_embd = cfg.model.emb_dim
        assert cfg.model.heads in HEADS, f'heads must be one of {HEADS}, got {cfg.model.heads!r}'
        self.heads = cfg.model.heads

        self.stage_emb = nn.Embedding(NUM_STAGES, STAGE_EMBEDDING_DIM)
        self.character_emb = nn.Embedding(NUM_CHARACTERS, CHARACTER_EMBEDDING_DIM)
        self.action_emb = nn.Embedding(NUM_ACTIONS, ACTION_EMBEDDING_DIM)
        # inputs 'projectiles': each slot (type embedding + its numbers) through a small MLP,
        # summed over the occupied slots
        self.projectiles = 'projectiles' in preprocessor.input_config.input_shapes_by_head
        if self.projectiles:
            self.projectile_type_emb = nn.Embedding(
                NUM_PROJECTILE_TYPES, PROJECTILE_TYPE_EMBEDDING_DIM
            )
            slot_in = PROJECTILE_TYPE_EMBEDDING_DIM + PROJECTILE_SLOT_FEATURES
            self.projectile_mlp = nn.Sequential(
                nn.Linear(slot_in, 2 * PROJECTILE_ENCODING_DIM),
                nn.GELU(),
                nn.Linear(2 * PROJECTILE_ENCODING_DIM, PROJECTILE_ENCODING_DIM),
            )

        self.transformer = nn.ModuleDict(
            dict(
                proj_down=nn.Linear(self.input_size, cfg.model.emb_dim),
                drop=nn.Dropout(cfg.model.dropout),
                h=nn.ModuleList([_Block(cfg) for _ in range(cfg.model.n_layers)]),
                ln_f=nn.LayerNorm(self.n_embd, bias=True),
            )
        )

        # init all weights
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.model.n_layers))

        tgt = preprocessor.target_config.target_shapes_by_head
        c_stick_in = self.n_embd
        c_stick_out = tgt['c_stick'][0]

        main_in = self.n_embd + c_stick_out
        main_out = tgt['main_stick'][0]

        btn_in = self.n_embd + c_stick_out + main_out
        btn_out = tgt['buttons'][0]

        shoulder_in = self.n_embd + c_stick_out + main_out + btn_out
        shoulder_out = tgt['shoulder'][0]

        self.c_stick_head = nn.Sequential(
            nn.LayerNorm(c_stick_in, bias=True),
            nn.Linear(c_stick_in, c_stick_in // 2),
            nn.GELU(),
            nn.Linear(c_stick_in // 2, c_stick_out),
        )
        self.main_stick_head = nn.Sequential(
            nn.LayerNorm(main_in, bias=True),
            nn.Linear(main_in, main_in // 2),
            nn.GELU(),
            nn.Linear(main_in // 2, main_out),
        )
        self.button_head = nn.Sequential(
            nn.LayerNorm(btn_in, bias=True),
            nn.Linear(btn_in, btn_in // 2),
            nn.GELU(),
            nn.Linear(btn_in // 2, btn_out),
        )
        self.shoulder_head = nn.Sequential(
            nn.LayerNorm(shoulder_in, bias=True),
            nn.Linear(shoulder_in, shoulder_in // 2),
            nn.GELU(),
            nn.Linear(shoulder_in // 2, shoulder_out),
        )

        # heads are new modules; init their weights
        for m in [self.c_stick_head, self.main_stick_head, self.button_head, self.shoulder_head]:
            for mod in m.modules():
                self._init_weights(mod)

    def forward(
        self, inputs: TensorDict, targets: TensorDict | None = None, temperature: float = 1.0
    ) -> TensorDict:
        """
        Logits of every head. Autoregressive heads condition on `targets` (training and
        validation) or, without them, sample the press at `temperature` (play): each head's
        logits then put all mass on its sample, so sampling them again returns the same press.
        """
        B, L, _ = inputs['gamestate'].shape
        assert L <= self.block_size, f'seq len {L} > block_size {self.block_size}'

        x = self._embed_inputs(inputs)  # (B, L, G_cat)
        x = cast(nn.Linear, self.transformer['proj_down'])(x)  # (B, L, D)
        x = cast(nn.Dropout, self.transformer['drop'])(x)
        for block in cast(nn.ModuleList, self.transformer['h']):
            x = block(x)
        x = cast(nn.LayerNorm, self.transformer['ln_f'])(x)  # (B, L, D)

        if self.heads == 'autoregressive':
            return self._decode_autoregressive(x, targets, temperature)

        # decode with detached chaining
        c_stick = self.c_stick_head(x)
        main_stick = self.main_stick_head(torch.cat([x, c_stick.detach()], dim=-1))
        buttons = self.button_head(torch.cat([x, c_stick.detach(), main_stick.detach()], dim=-1))
        shoulder = self.shoulder_head(
            torch.cat([x, c_stick.detach(), main_stick.detach(), buttons.detach()], dim=-1)
        )

        return TensorDict(
            {
                'buttons': buttons,
                'main_stick': main_stick,
                'c_stick': c_stick,
                'shoulder': shoulder,
            },
            batch_size=(B, L),
        )

    def features_sliding(
        self, inputs: TensorDict, game: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        The transformer's output (B, T, D) for sequences of any length T, each frame attending to
        itself and the block_size - 1 frames before it, in every layer: what a key-value cache
        plays (fax/rl/stream.py), as one pass. Frames of different games (`game` (B, T), ids;
        default: one game per row) never attend to each other. Computed in chunks of block_size
        frames, each attending to itself and the chunk before, so the work grows with T, not T^2.
        """
        B, T, _ = inputs['gamestate'].shape
        L = self.block_size
        pad = -T % L
        if game is None:
            game = torch.zeros(B, T, dtype=torch.long, device=inputs.device)
        if pad:
            inputs = _pad_time(inputs, pad)
            # padding frames: a game of their own each, so each attends only to itself
            fill = torch.arange(pad, device=game.device) + game.max() + 1
            game = torch.cat([game, fill.expand(B, pad)], dim=1)
        window = _SlidingWindow(game, L)

        x = self._embed_inputs(inputs)
        x = cast(nn.Linear, self.transformer['proj_down'])(x)
        x = cast(nn.Dropout, self.transformer['drop'])(x)
        for block in cast(nn.ModuleList, self.transformer['h']):
            x = block.sliding(x, window)
        x = cast(nn.LayerNorm, self.transformer['ln_f'])(x)
        return x[:, :T]

    def forward_sliding(
        self,
        inputs: TensorDict,
        targets: TensorDict | None = None,
        temperature: float = 1.0,
        game: torch.Tensor | None = None,
    ) -> TensorDict:
        """`forward` over a sliding window (features_sliding), for sequences of any length."""
        assert self.heads == 'autoregressive', 'forward_sliding has only autoregressive heads'
        return self._decode_autoregressive(
            self.features_sliding(inputs, game), targets, temperature
        )

    # private helper methods
    def _decode_autoregressive(
        self, x: torch.Tensor, targets: TensorDict | None, temperature: float
    ) -> TensorDict:
        B, L, _ = x.shape
        heads = {
            'c_stick': self.c_stick_head,
            'main_stick': self.main_stick_head,
            'buttons': self.button_head,
            'shoulder': self.shoulder_head,
        }
        outputs: dict[str, torch.Tensor] = {}
        previous: list[torch.Tensor] = []  # one-hots of the heads so far
        for name, head in heads.items():
            logits = head(torch.cat([x, *previous], dim=-1))
            if targets is not None:
                chosen = targets[name].to(x.dtype)
            else:
                index = torch.distributions.Categorical(logits=logits / temperature).sample()
                chosen = F.one_hot(index, logits.shape[-1]).to(x.dtype)
                logits = (chosen - 1) * 1e4
            outputs[name] = logits
            previous.append(chosen)
        return TensorDict(outputs, batch_size=(B, L))

    def _init_weights(self, module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _encode_projectiles(self, inputs: TensorDict) -> torch.Tensor:
        """(B, L, PROJECTILE_ENCODING_DIM): the encoded slots, summed over the occupied ones."""
        types = self.projectile_type_emb(inputs['projectile_type'])  # (B, L, S, E)
        slots = inputs['projectiles'].unflatten(-1, (types.shape[-2], PROJECTILE_SLOT_FEATURES))
        encoded = self.projectile_mlp(torch.cat([types, slots], dim=-1))  # (B, L, S, P)
        present = slots[..., :1]  # 1 for an occupied slot, 0 for an empty one
        return (encoded * present).sum(dim=-2)

    def _embed_inputs(self, inputs: TensorDict) -> torch.Tensor:
        """Expects TensorDict with following keys:
        'stage', 'ego_character', 'opponent_character',
        'ego_action', 'opponent_action', 'gamestate', 'controller'
        """
        projectiles = [self._encode_projectiles(inputs)] if self.projectiles else []
        return torch.cat(
            [
                *projectiles,
                self.stage_emb(inputs['stage']).squeeze(-2),
                self.character_emb(inputs['ego_character']).squeeze(-2),
                self.character_emb(inputs['opponent_character']).squeeze(-2),
                self.action_emb(inputs['ego_action']).squeeze(-2),
                self.action_emb(inputs['opponent_action']).squeeze(-2),
                inputs['gamestate'][..., : self.gamestate_dim],
                inputs['controller'],
            ],
            dim=-1,
        )


def _pad_time(td: TensorDict, pad: int) -> TensorDict:
    """`td` (B, T) with its last frame repeated `pad` times."""
    return torch.cat([td, td[:, -1:].expand(td.shape[0], pad)], dim=1)  # type: ignore


class _SlidingWindow:
    """
    What every layer of a sliding-window pass shares, for T = n * L frames cut in n chunks of L:
    chunk c's queries attend to the keys of chunks c - 1 and c (2L of them) that are 0 to L - 1
    frames back and of the same game. `mask` (B * n, 1, L, 2L); `back` (L, 2L): how many frames
    back each key is, clamped to [0, L - 1].
    """

    def __init__(self, game: torch.Tensor, L: int) -> None:
        B, T = game.shape
        n = T // L
        self.L, self.n = L, n
        i = torch.arange(L, device=game.device)[:, None]
        j = torch.arange(2 * L, device=game.device)[None, :]
        d = L + i - j
        near = (d >= 0) & (d < L)  # (L, 2L)
        self.back = d.clamp(0, L - 1)
        g = game.view(B, n, L)
        # the chunk before chunk 0 is no game's: an id below every game's
        none = torch.zeros_like(g[:, :1]) + (game.min() - 1)
        before = torch.cat([none, g[:, :-1]], dim=1)
        g_keys = torch.cat([before, g], dim=2)  # (B, n, 2L)
        same = g[..., :, None] == g_keys[..., None, :]  # (B, n, L, 2L)
        self.mask = (same & near).reshape(B * n, 1, L, 2 * L)

    def queries(self, t: torch.Tensor) -> torch.Tensor:
        """(B, H, T, hs) -> (B * n, H, L, hs)"""
        B, H, _, hs = t.shape
        return t.view(B, H, self.n, self.L, hs).transpose(1, 2).reshape(B * self.n, H, self.L, hs)

    def keys(self, t: torch.Tensor) -> torch.Tensor:
        """(B, H, T, hs) -> (B * n, H, 2L, hs): each chunk after the one before it"""
        B, H, _, hs = t.shape
        cur = t.view(B, H, self.n, self.L, hs)
        before = torch.cat([torch.zeros_like(cur[:, :, :1]), cur[:, :, :-1]], dim=2)
        both = torch.cat([before, cur], dim=3)  # (B, H, n, 2L, hs)
        return both.transpose(1, 2).reshape(B * self.n, H, 2 * self.L, hs)

    def merge(self, y: torch.Tensor, B: int) -> torch.Tensor:
        """(B * n, H, L, hs) -> (B, T, H * hs)"""
        _, H, L, hs = y.shape
        return y.view(B, self.n, H, L, hs).permute(0, 1, 3, 2, 4).reshape(B, self.n * L, H * hs)


class _MLP(nn.Module):
    def __init__(self, cfg: CFG) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.model.emb_dim, 4 * cfg.model.emb_dim, bias=True)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * cfg.model.emb_dim, cfg.model.emb_dim, bias=True)
        self.dropout = nn.Dropout(cfg.model.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


def skew(QEr: torch.Tensor) -> torch.Tensor:
    """
    Memory-efficient "skewing" trick to avoid materializing O(T^2) `R` matrix.

    Music Transformer, Huang et al. (2018) https://arxiv.org/abs/1809.04281
    Implementation by: https://jaketae.github.io/study/relative-positional-encoding/
    """
    # QEr.shape = (batch_size, num_heads, seq_len, seq_len)
    padded = F.pad(QEr, (1, 0))
    # padded.shape = (batch_size, num_heads, seq_len, 1 + seq_len)
    batch_size, num_heads, num_rows, num_cols = padded.shape
    reshaped = padded.reshape(batch_size, num_heads, num_cols, num_rows)
    # reshaped.size = (batch_size, num_heads, 1 + seq_len, seq_len)
    Srel = reshaped[:, :, 1:, :]
    # Srel.shape = (batch_size, num_heads, seq_len, seq_len)
    return Srel


class _CausalSelfAttentionRelativePosition(nn.Module):
    """Self-attention with Shaw-style relative position encodings, causal mask."""

    def __init__(self, cfg: CFG) -> None:
        super().__init__()
        assert cfg.model.emb_dim % cfg.model.n_heads == 0
        self.cfg = cfg
        self.block_size = cfg.model.seq_len
        self.n_embd = cfg.model.emb_dim
        self.n_heads = cfg.model.n_heads
        self.hs = self.n_embd // cfg.model.n_heads
        self.dropout = cfg.model.dropout

        self.c_attn = nn.Linear(self.n_embd, 3 * self.n_embd, bias=True)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=True)
        self.Er = nn.Parameter(torch.randn(self.block_size, self.hs))  # (L, hs)
        self.resid_dropout = nn.Dropout(self.dropout)

        self.bias: torch.Tensor
        self.register_buffer(
            'bias',
            torch.tril(torch.ones(self.block_size, self.block_size)).view(
                1, 1, self.block_size, self.block_size
            ),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.size()
        assert L <= self.block_size, f'seq len {L} > block_size {self.block_size}'

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, L, self.n_heads, self.hs).transpose(1, 2)  # (B, H, L, hs)
        k = k.view(B, L, self.n_heads, self.hs).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hs).transpose(1, 2)

        # relative position
        start = self.block_size - L
        Er_t = self.Er[start:, :].transpose(0, 1)  # (hs, L)
        QEr = q @ Er_t  # (B, H, L, L)
        Srel = skew(QEr)  # (B, H, L, L)

        # softmax((q k^T + Srel) * scale) v, by the fused kernel: it takes Srel * scale, with the
        # causal mask folded in, as an additive bias
        scale = 1.0 / math.sqrt(self.hs)
        bias = (Srel * scale).masked_fill(self.bias[:, :, :L, :L] == 0, float('-inf'))
        dropout = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dropout, scale=scale)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        y = self.resid_dropout(self.c_proj(y))
        return y

    def sliding(self, x: torch.Tensor, w: _SlidingWindow) -> torch.Tensor:
        """forward over a sliding window (Model.forward_sliding): a key d frames back scores
        q . Er[L - 1 - d], as skew() lays it out."""
        B, T, D = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = w.queries(q.view(B, T, self.n_heads, self.hs).transpose(1, 2))
        k = w.keys(k.view(B, T, self.n_heads, self.hs).transpose(1, 2))
        v = w.keys(v.view(B, T, self.n_heads, self.hs).transpose(1, 2))
        L = self.block_size
        QEr = q @ self.Er.transpose(0, 1)  # (B * n, H, L, L): column r scores L - 1 - r back
        index = (L - 1 - w.back).expand(*QEr.shape[:2], L, 2 * L)
        Srel = QEr.gather(-1, index)
        scale = 1.0 / math.sqrt(self.hs)
        bias = (Srel * scale).masked_fill(~w.mask, float('-inf'))
        dropout = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dropout, scale=scale)
        return self.resid_dropout(self.c_proj(w.merge(y, B)))


# frames of the sliding pass's precomputed RoPE angles (rollout plus context is ~1.5k)
SLIDING_TABLE = 4096


class _CausalSelfAttentionRoPE(nn.Module):
    """
    Self-attention with rotary position embeddings (RoPE), causal mask. Each query and key is
    rotated by an angle proportional to its frame's position, so their dot product depends only on
    how far apart the two frames are: relative positions without a bias matrix, which lets the
    fused kernel use its causal flash path.
    """

    def __init__(self, cfg: CFG) -> None:
        super().__init__()
        assert cfg.model.emb_dim % cfg.model.n_heads == 0
        self.block_size = cfg.model.seq_len
        self.n_embd = cfg.model.emb_dim
        self.n_heads = cfg.model.n_heads
        self.hs = self.n_embd // cfg.model.n_heads
        assert self.hs % 2 == 0, 'RoPE needs an even head size'
        self.dropout = cfg.model.dropout

        self.c_attn = nn.Linear(self.n_embd, 3 * self.n_embd, bias=True)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=True)
        self.resid_dropout = nn.Dropout(self.dropout)

        # angle of position t in pair i: t / 10000^(2i / hs)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.hs, 2).float() / self.hs))
        angles = torch.outer(torch.arange(self.block_size).float(), inv_freq)  # (L, hs/2)
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        self.register_buffer('cos', angles.cos().repeat(1, 2), persistent=False)  # (L, hs)
        self.register_buffer('sin', angles.sin().repeat(1, 2), persistent=False)
        # sliding's angles, computed in float64 once: computed in the pass, they fuse into the
        # kernel that rotates every query and key, a float64 cos and sin per element
        cos, sin = self.sliding_angles(SLIDING_TABLE, torch.device('cpu'))
        self.sliding_cos: torch.Tensor
        self.sliding_sin: torch.Tensor
        self.register_buffer('sliding_cos', cos, persistent=False)  # (SLIDING_TABLE, hs)
        self.register_buffer('sliding_sin', sin, persistent=False)

    def sliding_angles(self, T: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.hs, 2, device=device).double() / self.hs))
        angles = torch.outer(torch.arange(T, device=device).double(), inv_freq)
        return angles.cos().repeat(1, 2).float(), angles.sin().repeat(1, 2).float()

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(-2)
        x1, x2 = x.chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return (x * self.cos[:L] + rotated * self.sin[:L]).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.size()
        assert L <= self.block_size, f'seq len {L} > block_size {self.block_size}'

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, L, self.n_heads, self.hs).transpose(1, 2)  # (B, H, L, hs)
        k = k.view(B, L, self.n_heads, self.hs).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hs).transpose(1, 2)
        q, k = self.rotate(q), self.rotate(k)

        dropout = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        y = self.resid_dropout(self.c_proj(y))
        return y

    def sliding(self, x: torch.Tensor, w: _SlidingWindow) -> torch.Tensor:
        """forward over a sliding window (Model.forward_sliding): queries and keys rotated by
        their frame's place in the sequence, which only their distance matters to."""
        B, T, D = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_heads, self.hs).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hs).transpose(1, 2)
        if T <= SLIDING_TABLE:
            cos, sin = self.sliding_cos[:T], self.sliding_sin[:T]
        else:
            cos, sin = self.sliding_angles(T, x.device)
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        q = (q * cos + torch.cat((-q2, q1), dim=-1) * sin).to(q.dtype)
        k = (k * cos + torch.cat((-k2, k1), dim=-1) * sin).to(k.dtype)
        q, k = w.queries(q), w.keys(k)
        v = w.keys(v.view(B, T, self.n_heads, self.hs).transpose(1, 2))
        dropout = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=w.mask, dropout_p=dropout)
        return self.resid_dropout(self.c_proj(w.merge(y, B)))


ATTENTION_BY_POS = {
    'relative': _CausalSelfAttentionRelativePosition,
    'rope': _CausalSelfAttentionRoPE,
}


class _Block(nn.Module):
    """A single Transformer block, its attention picked by cfg.model.pos."""

    def __init__(self, cfg: CFG) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.model.emb_dim, bias=True)
        self.attn = ATTENTION_BY_POS[cfg.model.pos](cfg)
        self.ln_2 = nn.LayerNorm(cfg.model.emb_dim, bias=True)
        self.mlp = _MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

    def sliding(self, x: torch.Tensor, window: _SlidingWindow) -> torch.Tensor:
        x = x + self.attn.sliding(self.ln_1(x), window)
        x = x + self.mlp(self.ln_2(x))
        return x


if __name__ == '__main__':
    # simple test with random tensors
    exposed_args = {
        'BASE': 'debug',
        'MODEL': 'n-layers n-heads seq-len emb-dim dropout gamma inputs heads pos',
        'TRAINING': 'batch-size',
    }
    parser = create_parser(exposed_args)
    cfg = parse_args(parser.parse_args(), __file__)
    model = Model(Preprocessor(cfg), cfg)

    B, L = cfg.training.batch_size, cfg.model.seq_len
    # Get the correct dimensions from the input config
    gamestate_dim = model.preprocessor.input_config.input_shapes_by_head['gamestate'][0]  # 18
    controller_dim = model.preprocessor.input_config.input_shapes_by_head['controller'][0]  # 48

    inputs = TensorDict(
        {
            'stage': torch.randint(0, NUM_STAGES, (B, L)),
            'ego_character': torch.randint(0, NUM_CHARACTERS, (B, L)),
            'opponent_character': torch.randint(0, NUM_CHARACTERS, (B, L)),
            'ego_action': torch.randint(0, NUM_ACTIONS, (B, L)),
            'opponent_action': torch.randint(0, NUM_ACTIONS, (B, L)),
            'gamestate': torch.randn(B, L, gamestate_dim),
            'controller': torch.randn(B, L, controller_dim),
        },
        batch_size=(B,),
    )
    print('inputs:')
    for k, v in inputs.items():
        print(k, v.shape)
    outputs = model(inputs)
    print('outputs:')
    for k, v in outputs.items():
        print(k, v.shape)
    # should be (B, L, out_dim) for each head
    print('Model test passed.')
