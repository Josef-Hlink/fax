#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Keep training an imitation agent with reinforcement learning: PPO, from games it plays against
itself and against frozen opponents (anchors), on emulators that never stop.

One process per emulator plays and preprocesses, as in eval (fax/eval/run_eval.py); one process
on the GPU picks the inputs of every player each frame and, every `rollout` frames, learns
from what the learner's players did:

- the reward of a frame is +1 for a stock taken, -1 for a stock lost, and 0.01 per percent of
  damage dealt minus taken; returns are discounted per frame (gamma) with GAE (lambda)
- a value network, a copy of the agent's transformer with a head of its own, learns the
  returns; until `value-warmup` iterations have passed, only it learns
- the policy learns with PPO's clipped objective; the log-probabilities are recomputed on the
  same windows the update sees, so the old and new policy are compared in like contexts

With `repeat` k > 1 the learner decides only on one frame in k and holds that input until the
next, as a player holds a stick: from random weights a fresh input every frame only jitters. It
still sees every frame; only the frames it decided on are scored.

The emulators wait while it learns (their input is blocking), so no frame is played by an
out-of-date policy. Workers [0, n_self) play the learner against itself, both players
learning; the others play it against the anchors in turn, the learner in port 1 or 2.

Weights are saved every `save-every` iterations in data/weights/<name>/ as <name>-i<iter>.pth
with their model config and stats, so run_eval plays them (--p1-type <name> --p1-run ...).
`touch jdh/stop-rl` (or Ctrl-C) ends the run after the iteration under way, saving first.
"""

import argparse
import copy
import json
import random
import shutil
import threading
import time
import traceback
from collections import deque
from multiprocessing.synchronize import Event as EventType
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Tuple

import attr
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from tensordict import TensorDict

from fax.config import CFG, get_cfg_defaults, setup_logger, with_model_cfg
from fax.eval.run_eval import mock_framedata_as_tensordict, pad_gamestate, share_and_pin_memory
from fax.model import Model
from fax.processing.preprocessor import Preprocessor
from fax.rl.cropped import features_cropped, features_memory
from fax.rl.grouped import group, refresh
from fax.rl.stream import StreamingPolicy
from fax.utils.cast import character
from fax.utils.emulator_helper import EmulatorManager, Matchup, find_open_udp_ports
from fax.utils.gamestate_utils import extract_eval_gamestate_as_tensordict
from fax.utils.runs import PROJECT, line_of, run_info, run_of, summary_fields, weights_file
from fax.utils.stages import STAGES, stage_weights

HEADS = ('c_stick', 'main_stick', 'buttons', 'shoulder')  # in the order they are decoded
STOCK_REWARD = 1.0
DAMAGE_REWARD = 0.01  # per percent
# what the emulator process tells the learner of every frame: stocks and percent of p1 and p2
INFO = ('p1_stock', 'p1_percent', 'p2_stock', 'p2_percent')


@attr.s(auto_attribs=True)
class RLConfig:
    name: str
    start: str  # the agent to start from: a run, or <run>/<checkpoint>
    anchors: List[
        str
    ]  # the frozen opponents, as start; the start agent too, unless no_start_anchor
    character: str = 'FX'  # the learner's: a code from cast.py (FX, MT), or libmelee's name
    # the anchors' character, when not the learner's: an exploiter (a Marth against a frozen Fox)
    opponent_character: str = ''
    # leave the start agent out of the anchors, so only --anchors are played (and n_self dittos)
    no_start_anchor: bool = False
    # each game's stage: 'mix' (the ranked archive's), one or several (fax/utils/stages.py)
    stages: str = 'BATTLEFIELD'
    # at most this many SDIs per hitlag window for every player (fax/rl/sdi_cap.py); -1: no cap
    sdi_cap: int = -1
    n_workers: int = 10
    n_self: int = 5
    rollout: int = 2048  # frames per player per iteration
    lr: float = 1e-5
    value_lr: float = 1e-4
    epochs: int = 2
    minibatch: int = 16  # windows
    clip: float = 0.2
    entropy: float = 0.0
    gamma: float = 0.999
    lam: float = 0.98
    value_warmup: int = 5
    save_every: int = 10
    max_iters: int = 1_000_000
    wandb: bool = False
    wandb_project: str = PROJECT  # for a new run: a resumed one stays where it started
    seed: int = 0
    kv_cache: bool = False  # play a frame at a time with a key-value cache (fax/rl/stream.py)
    # play with the cache and learn on whole rollouts over the same sliding window
    # (Model.features_sliding), so the policy that learns is exactly the one that played
    sliding: bool = False
    # with the cache: every model that plays in one batched step (fax/rl/grouped.py; RoPE models)
    grouped: bool = False
    precision: str = 'bf16'  # bf16 autocast, or tf32: float32 with TF32 matmuls
    slide_rows: int = 4  # with sliding: players per minibatch
    # a league of the learner's own past selves: this many more frozen opponents, all the start
    # agent at first; every league_every iterations the stalest becomes the learner as it is
    league: int = 0
    league_every: int = 20
    # with sliding: learn in a thread while the next rollout plays, played by a copy of the
    # policy one update behind; the old log-probabilities come from the weights that played
    overlap: bool = False
    # the learner holds each input it samples for this many frames: it decides on one frame in
    # `repeat`, and only those frames are scored (their advantages cover the held frames)
    repeat: int = 1
    # the entropy bonus goes linearly from `entropy` to `entropy_end` over `entropy_decay`
    # iterations (0: it stays at `entropy`)
    entropy_end: float = 0.0
    entropy_decay: int = 0
    # with sliding: learn from stretches of this many frames (at most a window, seq_len), what
    # came before each given and not learned through (features_memory in fax/rl/cropped.py); 0:
    # from whole rollouts, through their context
    stretch: int = 0
    # with stretch: the policy learns only from this share of the stretches, those with the
    # largest advantages; the critic from all of them
    keep: float = 1.0
    # the critic: 'copy' of the start agent; 'small', a new one of critic_layers layers and
    # critic_dim wide; 'shared', a head on the policy's own transformer (with stretch, keep 1)
    critic: str = 'copy'
    critic_layers: int = 2
    critic_dim: int = 256
    # with critic 'shared': the weight of its loss, a share of the returns' variance
    critic_weight: float = 0.5
    # both players lose this much a second while nobody has been hit for truce_grace seconds
    # (0.01 is worth 1% of damage): damage and stocks cancel out between equals, this doesn't
    truce_cost: float = 0.0
    truce_grace: float = 5.0


def opponents(rl: RLConfig) -> List[str]:
    """Names of the frozen opponents, in seat order: the anchors, then the league's slots."""
    return [*rl.anchors, *[f'league-{k}' for k in range(rl.league)]]


def opponent_runs(rl: RLConfig) -> List[str]:
    """Run names to load the opponents from: a league slot starts as the start agent."""
    return [*rl.anchors, *[rl.start] * rl.league]


def seat_characters(rl: RLConfig, seats: List[Tuple[int, int]]) -> List[Tuple[str, str]]:
    """The characters in port 1 and 2 of every game: the anchors play opponent_character (if
    set), the learner and its league slots the learner's."""
    mine = character(rl.character).code
    theirs = character(rl.opponent_character).code if rl.opponent_character else mine

    def of(model: int) -> str:
        return theirs if 1 <= model <= len(rl.anchors) else mine

    return [(of(a), of(b)) for a, b in seats]


# ------------------------------------------------------------------------------------------
# networks


def value_head(d: int) -> nn.Sequential:
    head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class ValueNet(nn.Module):
    """The agent's transformer, copied, with a head that predicts the return."""

    def __init__(self, model: Model) -> None:
        super().__init__()
        self.body = model
        self.head = value_head(model.n_embd)
        # over a sliding window, only this many frames at the end (0: all); an attribute, as
        # torch.compile takes those for constants and an argument for a size that may change
        self.last = 0

    def forward(self, inputs: TensorDict, game: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.head(features(self.body, inputs, game, self.last)).squeeze(-1)


def features(
    model: Model, inputs: TensorDict, game: Optional[torch.Tensor] = None, last: int = 0
) -> torch.Tensor:
    """The transformer's output for every frame, before the heads (as Model.forward); with
    `game`, over a sliding window (Model.features_sliding), and with `last`, for that many frames
    at the end only."""
    if last:
        return features_cropped(model, inputs, game, last)
    if game is not None:
        return model.features_sliding(inputs, game)
    x = model._embed_inputs(inputs)
    x = model.transformer['proj_down'](x)
    for block in model.transformer['h']:
        x = block(x)
    return model.transformer['ln_f'](x)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """x[mask].mean(), without the host sync of a boolean index."""
    return torch.where(mask, x, 0.0).sum() / mask.sum()


def log_probs(
    model: Model,
    inputs: TensorDict,
    actions: TensorDict,
    game: Optional[torch.Tensor] = None,
    sliding=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Log-probability of the actions taken and the entropy of the policy, per frame. Every head
    is conditioned on the presses of the heads before it, as when playing. With `game`, over a
    sliding window: `sliding`, a compiled scorer(model), or else model.forward_sliding.
    """
    if game is None:
        logits = model(inputs, actions)
    else:
        logits = (sliding or model.forward_sliding)(inputs, actions, game=game)
    return press_log_probs(logits, actions)


def press_log_probs(logits: TensorDict, actions: TensorDict) -> Tuple[torch.Tensor, torch.Tensor]:
    """log_probs from the logits of the presses."""
    logp = torch.zeros(logits.batch_size, device=logits[HEADS[0]].device)
    entropy = torch.zeros_like(logp)
    for head in HEADS:
        lp = F.log_softmax(logits[head].float(), dim=-1)
        logp = logp + (lp * actions[head]).sum(-1)
        entropy = entropy - (lp.exp() * lp).sum(-1)
    return logp, entropy


def scorer(model: Model, last: int):
    """model.forward_sliding, compiled; with `last`, the logits of that many frames at the end of
    the inputs only, given only their actions."""

    def forward(inputs: TensorDict, actions: TensorDict, game: torch.Tensor) -> TensorDict:
        return model._decode_autoregressive(features(model, inputs, game, last), actions, 1.0)

    return torch.compile(forward if last else model.forward_sliding)


def recaller(body: Model, last: int, out):
    """Compiled: (inputs, game, *more) -> `out(features, *more)` of the last frames, and the memory
    their stretches are learned with: every layer's inputs, (n_layers, B, seq_len + last, D)."""

    def forward(inputs: TensorDict, game: torch.Tensor, *more):
        memory: List[torch.Tensor] = []
        x = features_cropped(body, inputs, game, last, memory)
        return out(x, *more), torch.stack(memory)

    return torch.compile(forward)


def stretcher(body: Model, out):
    """Compiled: (inputs, game, memory, *more) -> `out(features, *more)` of the frames of `inputs`,
    after the ones in `memory`."""

    def forward(inputs: TensorDict, game: torch.Tensor, memory: torch.Tensor, *more):
        return out(features_memory(body, inputs, game, list(memory.unbind(0))), *more)

    return torch.compile(forward)


def small_model(cfg: CFG, stats: Path, layers: int, dim: int) -> Model:
    """A new model that sees what an agent of `cfg` sees, `layers` deep and `dim` wide."""
    shape = attr.evolve(cfg.model, n_layers=layers, emb_dim=dim, n_heads=max(1, dim // 64))
    small = attr.evolve(cfg, model=shape)
    return Model(Preprocessor(small, stats), small)


def load_agent(cfg: CFG, run: str, device: torch.device) -> Tuple[Model, Path, CFG]:
    weights = weights_file(cfg.paths.weights, run)
    stats = weights.with_suffix('.stats.json')
    agent_cfg = with_model_cfg(cfg, weights)
    model = Model(Preprocessor(agent_cfg, stats), agent_cfg)
    model.load_state_dict(torch.load(weights, map_location='cpu'))
    return model.to(device), weights, agent_cfg


# ------------------------------------------------------------------------------------------
# emulator processes


def emulator_worker(
    cfg: CFG,
    rank: int,
    port: int,
    matchup: Matchup,
    replay_dir: Path,
    preprocessors: Tuple[Preprocessor, Preprocessor],
    shared_input: TensorDict,
    shared_output: TensorDict,
    shared_info: torch.Tensor,
    input_ready: EventType,
    output_ready: EventType,
    new_game: EventType,
    stop: EventType,
    sdi_cap: int = -1,
) -> None:
    """
    Plays games without end: both players are agents, port 1 reads row `rank` of the shared
    buffers and port 2 row `n_workers + rank`. As run_eval's cpu_worker, plus the stocks and
    percents for the reward.
    """
    n_workers = cfg.eval.n_workers
    setup_logger(Path(cfg.paths.logs) / 'selfplay.log')
    with logger.contextualize(rank=rank):
        manager = EmulatorManager(
            udp_port=port,
            player='p1',
            emulator_path=cfg.paths.exe,
            replay_dir=replay_dir,
            opponent_cpu_level=0,
            matchup=matchup,
            enable_ffw=False,
            max_steps=1_000_000_000,
            sdi_cap=sdi_cap,
        )
        try:
            games = manager.run_game(cfg.paths.iso)
            gamestate = next(games)
            for _ in range(preprocessors[0].eval_warmup_frames):
                gamestate = next(games)
            prev_frame = gamestate.frame
            while gamestate is not None and not stop.is_set():
                if gamestate.frame < prev_frame:
                    new_game.set()
                prev_frame = gamestate.frame
                td = extract_eval_gamestate_as_tensordict(gamestate)
                for seat, (player, pre) in enumerate(zip(('p1', 'p2'), preprocessors)):
                    row = seat * n_workers + rank
                    inputs = pre.preprocess_inputs(td, player)
                    shared_input[row].update_(pad_gamestate(inputs[-1], shared_input[row]))
                shared_info[rank] = torch.tensor([float(td[k][-1]) for k in INFO])
                input_ready.set()
                while not output_ready.is_set() and not stop.is_set():
                    time.sleep(0.0001)
                if stop.is_set():
                    break
                presses = [
                    pre.postprocess_preds(shared_output[seat * n_workers + rank].clone(), 1.0)
                    for seat, pre in enumerate(preprocessors)
                ]
                output_ready.clear()
                gamestate = games.send((presses[0], presses[1]))
        except StopIteration:
            logger.warning(f'emulator {rank}: the game loop ended')
        except Exception as e:
            logger.error(f'emulator {rank}: {e}\n{"".join(traceback.format_tb(e.__traceback__))}')
        finally:
            input_ready.set()
            stop.set()


# ------------------------------------------------------------------------------------------
# learning


def truces(info: torch.Tensor, game: torch.Tensor, grace: int) -> torch.Tensor:
    """
    The frames in a truce: nobody was hit and no stock was lost in the last `grace` frames of
    their game. info (..., T, 4) and game (..., T); the first `grace` frames of T can't tell, so
    they need to be context.
    """
    T = game.shape[-1]
    event = torch.ones_like(game, dtype=torch.bool)  # the first frame counts as one
    change = info[..., 1:, :] - info[..., :-1, :]
    hit = (change[..., 1::2] > 0).any(-1) | (change[..., 0::2] != 0).any(-1)
    event[..., 1:] = hit | (game[..., 1:] != game[..., :-1])
    at = torch.arange(T, device=game.device)
    last = torch.where(event, at, 0).cummax(-1).values
    return at - last >= grace


def truce_costs(rl: RLConfig, info: torch.Tensor, game: torch.Tensor) -> torch.Tensor:
    """What each frame costs both players, for standing in a truce."""
    return truces(info, game, round(rl.truce_grace * 60)) * (rl.truce_cost / 60)


def rewards_and_dones(
    info: torch.Tensor, game: torch.Tensor, seat: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Reward of every frame for the player in `seat`, from the stocks and percents of a worker
    (T, 4), and whether the frame is the last of its game. A frame's reward is what changed
    between it and the next frame of the same game.
    """
    ego, opp = (0, 2) if seat == 0 else (2, 0)
    same = game[1:] == game[:-1]
    d_stock = (info[1:] - info[:-1]) * same[:, None]
    taken = (-d_stock[:, opp]).clamp(min=0)
    lost = (-d_stock[:, ego]).clamp(min=0)
    # percent drops to 0 when a stock is lost: only the rises count
    dealt = d_stock[:, opp + 1].clamp(min=0)
    received = d_stock[:, ego + 1].clamp(min=0)
    r = STOCK_REWARD * (taken - lost) + DAMAGE_REWARD * (dealt - received)
    rewards = torch.cat([r, r.new_zeros(1)])
    dones = torch.cat([~same, same.new_zeros(1)])
    return rewards, dones


def gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, gamma: float, lam: float):
    """
    Advantages and returns of players' frames, (..., T): several players at once, one step per
    frame; each player's last frame bootstraps on itself.
    """
    nonterminal = 1.0 - dones.to(values.dtype)
    adv = torch.zeros_like(values)
    last = torch.zeros_like(values[..., 0])
    next_value = values[..., -1]
    for t in reversed(range(values.shape[-1])):
        delta = rewards[..., t] + gamma * next_value * nonterminal[..., t] - values[..., t]
        last = delta + gamma * lam * nonterminal[..., t] * last
        adv[..., t] = last
        next_value = values[..., t]
    return adv, adv + values


def windows(
    game: torch.Tensor, n_context: int, seq_len: int, stride: int
) -> List[Tuple[int, int, int]]:
    """
    Windows over one player's frames (the first `n_context` are context from the iteration
    before), as (start, first_scored, end): the frames [first_scored, end) are scored, each
    exactly once, with up to seq_len frames before it of the same game as context, about what
    the agent saw when it played them.
    """
    out = []
    T = len(game)
    t = n_context
    while t < T:
        end = min(t + stride, T)
        # no window spans two games
        later = torch.nonzero(game[t:end] != game[t]).flatten()
        if len(later):
            end = t + int(later[0])
        start = max(0, end - seq_len)
        earlier = torch.nonzero(game[start:t] != game[t]).flatten()
        if len(earlier):
            start = start + int(earlier[-1]) + 1
        out.append((start, t, end))
        t = end
    return out


class Learner:
    def __init__(self, rl: RLConfig, cfg: CFG, device: torch.device) -> None:
        self.rl, self.cfg, self.device = rl, cfg, device
        self.policy, self.start_weights, self.agent_cfg = load_agent(cfg, rl.start, device)
        # frames per step of the rollouts (frame skip): gamma and lam stay per frame of the game
        self.skip = self.agent_cfg.model.frame_skip
        assert rl.critic in ('copy', 'small', 'shared'), f'no critic {rl.critic!r}'
        if rl.critic == 'copy':
            value_body, _, _ = load_agent(cfg, rl.start, device)
        elif rl.critic == 'small':
            stats = self.start_weights.with_suffix('.stats.json')
            value_body = small_model(self.agent_cfg, stats, rl.critic_layers, rl.critic_dim)
        # the shared critic is a head only: its body is the policy's, and learns with the policy
        self.value: nn.Module = (
            value_head(self.policy.n_embd) if rl.critic == 'shared' else ValueNet(value_body)
        ).to(device)
        self.seq_len = self.agent_cfg.model.seq_len
        # with sliding: the frames at the end of a pass that it computes, the rollout's, if they
        # are whole windows (fax/rl/cropped.py); 0: all of them, the context too
        self.last = rl.rollout if rl.sliding and rl.rollout % self.seq_len == 0 else 0
        if rl.critic != 'shared':
            self.value.last = self.last  # type: ignore
        # with sliding: the passes over whole rollouts, compiled (they share the parameters)
        self.policy_fwd = scorer(self.policy, self.last) if rl.sliding else None
        # with overlap: the weights that played the rollout being learned from
        self.behaviour: Optional[Model] = None
        self.behaviour_fwd = None
        if rl.overlap:
            assert rl.sliding, 'overlap needs sliding'
            self.behaviour = copy.deepcopy(self.policy).eval()
            self.behaviour_fwd = scorer(self.behaviour, self.last)
        self.value_fwd = torch.compile(self.value) if rl.sliding else self.value
        if rl.stretch:
            assert self.last and self.seq_len % rl.stretch == 0, 'stretches divide a window'
            self.compile_stretches()
        else:
            assert rl.keep == 1.0 and rl.critic != 'shared', 'keep and critic shared need stretch'
        self.opt = torch.optim.AdamW(self.policy.parameters(), lr=rl.lr, weight_decay=0.0)
        self.value_opt = torch.optim.AdamW(
            self.value.parameters(), lr=rl.value_lr, weight_decay=0.0
        )
        self.iteration = 0
        # the order of the stretches: a generator of its own, as torch.compile, compiling in
        # play's thread or the learner's, saves and later restores the global one
        self.shuffle = torch.Generator(device).manual_seed(rl.seed + 1)
        self.run_dir = cfg.paths.weights / rl.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # what run_eval reads of a run: its matchup, the start agent's; and what a resumed run
        # keeps of its first start: its wandb project and its line
        start_info = json.loads((self.start_weights.parent / 'run.json').read_text())
        old_path = self.run_dir / 'run.json'
        old = json.loads(old_path.read_text()) if old_path.exists() else {}
        self.wandb_project = (
            old.get('wandb_project') or old.get('rl', {}).get('wandb_project') or rl.wandb_project
        )
        self.group = old.get('group') or line_of(cfg.paths.weights, run_of(rl.start))
        self.character = character(rl.character).code
        info = {
            'name': rl.name,
            'matchup': start_info['matchup'],
            'group': self.group,
            'character': self.character,
            'wandb_project': self.wandb_project,
            'rl': attr.asdict(rl),
        }
        old_path.write_text(json.dumps(info, indent=1))

    def compile_stretches(self) -> None:
        """The passes of update_stretches: over the last frames of whole rollouts, without
        gradient, and over stretches of them."""
        policy, value, last = self.policy, self.value, self.last
        played = self.behaviour if self.behaviour is not None else policy

        def presses(model: Model):
            return lambda x, actions: model._decode_autoregressive(x, actions, 1.0)

        def judge(x: torch.Tensor) -> torch.Tensor:
            head = value if self.rl.critic == 'shared' else value.head
            return head(x).squeeze(-1)

        def both(x: torch.Tensor, actions: TensorDict):
            return presses(policy)(x, actions), judge(x)

        self.recall_played = recaller(played, last, presses(played))
        self.learn_policy = stretcher(policy, presses(policy))
        if self.rl.critic == 'shared':
            assert self.rl.keep == 1.0, 'the shared critic learns from what the policy does'
            self.recall_value = recaller(policy, last, judge)
            self.learn_both = stretcher(policy, both)
            self.learn_head = stretcher(policy, lambda x: judge(x.detach()))
        else:
            self.recall_value = recaller(value.body, last, judge)
            self.learn_value = stretcher(value.body, judge)

    def autocast(self):
        return torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.rl.precision == 'bf16')

    def batch(
        self, inputs: TensorDict, actions: TensorDict, items: List[Tuple[int, int, int, int]]
    ):
        """Windows of several players padded to one length, with a mask of the scored frames."""
        L = max(end - start for _, start, _, end in items)
        rows_in, rows_act, masks, index = [], [], [], []
        for row, start, first, end in items:
            n = end - start
            pad = L - n
            x = inputs[row, start:end]
            a = actions[row, start:end]
            if pad:
                x = torch.cat([x, x[-1:].expand(pad)], dim=0)  # padding comes after: causal
                a = torch.cat([a, a[-1:].expand(pad)], dim=0)
            m = torch.zeros(L, dtype=torch.bool, device=self.device)
            m[first - start : n] = True
            rows_in.append(x)
            rows_act.append(a)
            masks.append(m)
            index.append((row, first, end))
        return torch.stack(rows_in), torch.stack(rows_act), torch.stack(masks), index

    def update(
        self, inputs: TensorDict, actions: TensorDict, rewards, dones, game, n_context, decided=None
    ) -> Dict[str, float]:
        """One PPO update from the players' frames: inputs and actions (R, T), rewards (R, T);
        `decided` (R, T), the frames the policy chose its input on (default: all)."""
        rl = self.rl
        if rl.stretch:
            return self.update_stretches(inputs, actions, rewards, dones, game, decided)
        R, T = rewards.shape
        if decided is None:
            decided = torch.ones(R, T, dtype=torch.bool, device=self.device)
        if rl.sliding:
            # each player's frames as one sequence; scored from n_context on
            items = [(r, 0, n_context[r], T) for r in range(R)]
            per = rl.slide_rows
        else:
            items = [
                (r, s, f, e)
                for r in range(R)
                for s, f, e in windows(game[r], n_context[r], self.seq_len, self.seq_len // 2)
            ]
            per = rl.minibatch

        def games_of(index) -> Optional[torch.Tensor]:
            return game[[row for row, _, _ in index]] if rl.sliding else None

        scored = torch.zeros(R, T, dtype=torch.bool, device=self.device)
        for r in range(R):
            scored[r, n_context[r] :] = True

        # with sliding, the frames a pass computes: the last ones, or all
        tail = slice(T - self.last if self.last else 0, T)

        def rows_of(idx: torch.Tensor) -> Tuple[TensorDict, TensorDict, torch.Tensor, torch.Tensor]:
            # with sliding, whole players: their inputs, and the computed frames' actions, whether
            # they are scored, and all game ids
            return inputs[idx], actions[idx][:, tail], scored[idx, tail], game[idx]

        def order() -> torch.Tensor:
            # the items' players, on the GPU in one copy: a copy a minibatch waits on the GPU
            return torch.tensor([row for row, _, _, _ in items]).to(self.device, non_blocking=True)

        # values and old log-probabilities of every scored frame: those of the policy that played
        values = torch.zeros(R, T, device=self.device)
        old_logp = torch.zeros(R, T, device=self.device)
        old_ent = torch.zeros(R, T, device=self.device)
        self.policy.eval()
        self.value.eval()
        played, played_fwd = (
            (self.behaviour, self.behaviour_fwd)
            if self.behaviour is not None
            else (self.policy, self.policy_fwd)
        )
        with torch.no_grad(), self.autocast():
            rows = order()
            for i in range(0, len(items), per * 2):
                if rl.sliding:
                    # whole players, so no per-row copies (each a host sync)
                    idx = rows[i : i + per * 2]
                    x, a, m, g = rows_of(idx)
                    v = self.value_fwd(x, g).float()
                    lp, ent = log_probs(played, x, a, g, played_fwd)
                    values[idx, tail] = torch.where(m, v, 0.0)
                    old_logp[idx, tail] = torch.where(m, lp.float(), 0.0)
                    old_ent[idx, tail] = torch.where(m, ent.float(), 0.0)
                    continue
                x, a, m, index = self.batch(inputs, actions, items[i : i + per * 2])
                g = games_of(index)
                v = self.value_fwd(x, g).float()
                lp, ent = log_probs(played, x, a, g, played_fwd)
                for b, (row, first, end) in enumerate(index):
                    sel = m[b]
                    values[row, first:end] = v[b][sel]
                    old_logp[row, first:end] = lp[b][sel].float()
                    old_ent[row, first:end] = ent[b][sel].float()
        adv = torch.zeros_like(values)
        returns = torch.zeros_like(values)
        # the players with the same context, at once (with sliding, that's all of them)
        for n in sorted(set(n_context)):
            rows = [r for r in range(R) if n_context[r] == n]
            adv[rows, n:], returns[rows, n:] = gae(
                rewards[rows, n:],
                values[rows, n:],
                dones[rows, n:],
                rl.gamma**self.skip,
                rl.lam**self.skip,
            )
        chosen = scored & decided
        a_mean, a_std = adv[chosen].mean(), adv[chosen].std() + 1e-8
        entropy_coef = rl.entropy
        if rl.entropy_decay:
            entropy_coef += (rl.entropy_end - rl.entropy) * min(
                1.0, self.iteration / rl.entropy_decay
            )

        learn_policy = self.iteration >= rl.value_warmup
        stats: Dict[str, List[torch.Tensor]] = {
            k: [] for k in ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_frac')
        }
        self.policy.train()
        self.value.train()
        for _ in range(rl.epochs):
            random.shuffle(items)
            rows = order()
            for i in range(0, len(items), per):
                if rl.sliding:
                    idx = rows[i : i + per]
                    x, a, m, g = rows_of(idx)
                    sel_adv = torch.where(m, (adv[idx, tail] - a_mean) / a_std, 0.0)
                    sel_ret = torch.where(m, returns[idx, tail], 0.0)
                    sel_old = torch.where(m, old_logp[idx, tail], 0.0)
                    pm = m & decided[idx, tail]  # the policy's frames
                else:
                    x, a, m, index = self.batch(inputs, actions, items[i : i + per])
                    g = games_of(index)
                    sel_adv = torch.zeros(m.shape, device=self.device)
                    sel_ret = torch.zeros(m.shape, device=self.device)
                    sel_old = torch.zeros(m.shape, device=self.device)
                    pm = torch.zeros(m.shape, dtype=torch.bool, device=self.device)
                    for b, (row, first, end) in enumerate(index):
                        sel_adv[b][m[b]] = (adv[row, first:end] - a_mean) / a_std
                        sel_ret[b][m[b]] = returns[row, first:end]
                        sel_old[b][m[b]] = old_logp[row, first:end]
                        pm[b][m[b]] = decided[row, first:end]
                with self.autocast():
                    v = self.value_fwd(x, g).float()
                value_loss = masked_mean((v - sel_ret) ** 2, m)
                self.value_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
                self.value_opt.step()
                stats['value_loss'].append(value_loss.detach())
                if not learn_policy:
                    continue
                with self.autocast():
                    lp, ent = log_probs(self.policy, x, a, g, self.policy_fwd)
                lp, ent = lp.float(), ent.float()
                ratio = torch.exp(lp - sel_old)
                surrogate = torch.min(
                    ratio * sel_adv, ratio.clamp(1 - rl.clip, 1 + rl.clip) * sel_adv
                )
                policy_loss = -masked_mean(surrogate, pm) - entropy_coef * masked_mean(ent, pm)
                self.opt.zero_grad(set_to_none=True)
                policy_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                self.opt.step()
                # kept on the GPU until the update ends: an .item() a step is a host sync each
                with torch.no_grad():
                    stats['policy_loss'].append(policy_loss.detach())
                    stats['entropy'].append(masked_mean(ent, pm))
                    stats['approx_kl'].append(masked_mean((ratio - 1) - torch.log(ratio), pm))
                    stats['clip_frac'].append(
                        masked_mean(((ratio - 1).abs() > rl.clip).float(), pm)
                    )
        self.policy.eval()
        self.value.eval()
        self.iteration += 1
        out = {k: float(torch.stack(v).mean()) for k, v in stats.items() if v}
        out['reward_per_min'] = float(rewards[scored].sum() / scored.sum() * 3600 / self.skip)
        out['value_mean'] = float(values[scored].mean())
        out['windows'] = len(items)
        out['entropy_coef'] = entropy_coef
        out['decided_share'] = float(chosen.sum() / scored.sum())
        out['off_policy'] = float(-(old_logp + old_ent)[chosen].mean())
        return out

    def update_stretches(
        self, inputs: TensorDict, actions: TensorDict, rewards, dones, game, decided=None
    ) -> Dict[str, float]:
        """
        One PPO update from stretches of the players' last `rollout` frames, each learned with the
        seq_len frames before it as given (features_memory). A pass over everything, without
        gradient, makes those, the values and the old log-probabilities. The policy learns from
        the `keep` of the stretches with the largest advantages, the critic from all.
        """
        rl, device = self.rl, self.device
        S, L, c = self.last, self.seq_len, rl.stretch
        R, T = rewards.shape
        C, n = T - S, S // c
        shared = rl.critic == 'shared'
        actions, rewards, dones = actions[:, C:], rewards[:, C:], dones[:, C:]
        decided = torch.ones_like(dones) if decided is None else decided[:, C:]
        self.policy.eval()
        self.value.eval()
        parts: Dict[str, List[torch.Tensor]] = {k: [] for k in ('v', 'lp', 'ent', 'mem', 'vmem')}
        with torch.no_grad(), self.autocast():
            per = rl.slide_rows * 2
            for i in range(0, R, per):
                x, a, g = inputs[i : i + per], actions[i : i + per], game[i : i + per]
                logits, mem = self.recall_played(x, g, a)
                v, vmem = self.recall_value(x, g)
                lp, ent = press_log_probs(logits, a)
                parts['lp'].append(lp)
                parts['ent'].append(ent)
                parts['v'].append(v.float())
                # the shared critic's memory is the policy's as it is now: better for both
                parts['mem'].append(vmem if shared else mem)
                if not shared:
                    parts['vmem'].append(vmem)
        values, old_logp = torch.cat(parts['v']), torch.cat(parts['lp'])
        # near 0 if the presses were drawn from the odds the learner gives them: the average
        # surprise of a press is then the entropy
        off_policy = float(-(old_logp + torch.cat(parts['ent']))[decided].mean())
        memory = torch.cat(parts['mem'], dim=1)
        value_memory = memory if shared else torch.cat(parts['vmem'], dim=1)
        parts.clear()
        adv, returns = gae(rewards, values, dones, rl.gamma**self.skip, rl.lam**self.skip)
        a_mean, a_std = adv[decided].mean(), adv[decided].std() + 1e-8
        norm = (adv - a_mean) / a_std
        entropy_coef = rl.entropy
        if rl.entropy_decay:
            entropy_coef += (rl.entropy_end - rl.entropy) * min(
                1.0, self.iteration / rl.entropy_decay
            )

        per = rl.slide_rows * n  # stretches in a minibatch: as many frames as slide_rows players
        everything = torch.arange(R * n, device=device)
        size = (norm.abs() * decided).view(R, n, c).mean(-1).flatten()
        # the policy's minibatches: as many as without `keep`, each of only its share
        few = max(1, round(per * rl.keep))
        kept = R * n // per * few if rl.keep < 1 else R * n
        surprising = size.topk(kept).indices if kept < R * n else everything
        near = torch.arange(L + c, device=device)  # a stretch's frames and the window before

        def batch(picked: torch.Tensor, mem: torch.Tensor):
            """The stretches' inputs, game ids and memory, and where their frames are."""
            row, at = (picked // n)[:, None], (picked % n * c)[:, None]
            frames = at + near[L:] - L
            x, g = inputs[row, C + frames], game[row, C - L + at + near]
            return (x, g, mem[:, row, at + near[:L]]), (row, frames)

        learn_policy = self.iteration >= rl.value_warmup
        stats: Dict[str, List[torch.Tensor]] = {
            k: [] for k in ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_frac')
        }
        spread = returns.var() + 1e-8
        self.policy.train()
        self.value.train()

        def shuffled(which: torch.Tensor):
            return which[torch.randperm(len(which), device=device, generator=self.shuffle)]

        def step(loss: torch.Tensor, *nets) -> None:
            for net, opt in nets:
                opt.zero_grad(set_to_none=True)
            loss.backward()
            for net, opt in nets:
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        for _ in range(rl.epochs):
            if not (shared and learn_policy):
                for picked in shuffled(everything).split(per):
                    given, where = batch(picked, value_memory)
                    with self.autocast():
                        v = (self.learn_head if shared else self.learn_value)(*given).float()
                    value_loss = ((v - returns[where]) ** 2).mean()
                    step(value_loss, (self.value, self.value_opt))
                    stats['value_loss'].append(value_loss.detach())
            if not learn_policy:
                continue
            for picked in shuffled(surprising).split(few):
                given, where = batch(picked, memory)
                a, pm = actions[where], decided[where]
                with self.autocast():
                    if shared:
                        logits, v = self.learn_both(*given, a)
                    else:
                        logits = self.learn_policy(*given, a)
                lp, ent = press_log_probs(logits, a)
                ratio = torch.exp(lp - old_logp[where])
                surrogate = torch.min(
                    ratio * norm[where], ratio.clamp(1 - rl.clip, 1 + rl.clip) * norm[where]
                )
                policy_loss = -masked_mean(surrogate, pm) - entropy_coef * masked_mean(ent, pm)
                if shared:
                    value_loss = ((v.float() - returns[where]) ** 2).mean()
                    stats['value_loss'].append(value_loss.detach())
                    step(
                        policy_loss + rl.critic_weight * value_loss / spread,
                        (self.policy, self.opt),
                        (self.value, self.value_opt),
                    )
                else:
                    step(policy_loss, (self.policy, self.opt))
                with torch.no_grad():
                    stats['policy_loss'].append(policy_loss.detach())
                    stats['entropy'].append(masked_mean(ent, pm))
                    stats['approx_kl'].append(masked_mean((ratio - 1) - torch.log(ratio), pm))
                    stats['clip_frac'].append(
                        masked_mean(((ratio - 1).abs() > rl.clip).float(), pm)
                    )
        self.policy.eval()
        self.value.eval()
        self.iteration += 1
        out = {k: float(torch.stack(v).mean()) for k, v in stats.items() if v}
        out['reward_per_min'] = float(rewards.mean() * 3600 / self.skip)
        out['value_mean'] = float(values.mean())
        out['explained'] = float(1 - (returns - values).var() / spread)
        # how much of the advantages is in the stretches the policy learned from
        out['kept_adv'] = float(size[surprising].sum() / size.sum())
        out['windows'] = kept
        out['entropy_coef'] = entropy_coef
        out['decided_share'] = float(decided.float().mean())
        out['off_policy'] = off_policy
        return out

    def save(self, tag: Optional[str] = None) -> Path:
        """The learner's weights, playable by run_eval, and a checkpoint to go on from."""
        name = f'{self.rl.name}-{tag or f"i{self.iteration:04d}"}'
        path = self.run_dir / f'{name}.pth'
        torch.save(self.policy.state_dict(), path)
        shutil.copy(self.start_weights.with_suffix('.stats.json'), path.with_suffix('.stats.json'))
        shutil.copy(self.start_weights.with_suffix('.model.json'), path.with_suffix('.model.json'))
        ckpt = {
            'iteration': self.iteration,
            'policy': self.policy.state_dict(),
            'value': self.value.state_dict(),
            'opt': self.opt.state_dict(),
            'value_opt': self.value_opt.state_dict(),
            'rl': attr.asdict(self.rl),
        }
        torch.save(ckpt, self.run_dir / 'ckpt.pt.part')
        (self.run_dir / 'ckpt.pt.part').replace(self.run_dir / 'ckpt.pt')
        return path

    def resume(self) -> None:
        ckpt = torch.load(self.run_dir / 'ckpt.pt', map_location=self.device)
        self.policy.load_state_dict(ckpt['policy'])
        self.value.load_state_dict(ckpt['value'])
        self.opt.load_state_dict(ckpt['opt'])
        self.value_opt.load_state_dict(ckpt['value_opt'])
        self.iteration = ckpt['iteration']


# ------------------------------------------------------------------------------------------
# the GPU process: play and learn


class Games(Protocol):
    """
    Where the players play: n games, each with a player in port 1 (row w of the inputs and
    presses) and one in port 2 (row n + w).
    """

    def frame(self, timeout: float) -> Optional[Tuple[TensorDict, torch.Tensor, torch.Tensor]]:
        """
        The next frame of every game: the players' inputs (2n rows), the stocks and percents of
        each game (n, 4) and which games start over with it (n,). None once the games stopped.
        """
        ...

    def send(self, out: TensorDict, rows: torch.Tensor) -> None:
        """The presses the models chose: `out[i]` is row `rows[i]`'s."""
        ...


class DolphinGames:
    """The emulator processes, as the GPU process sees them."""

    def __init__(
        self,
        shared_input: TensorDict,
        shared_output: TensorDict,
        shared_info: torch.Tensor,
        input_ready: List[EventType],
        output_ready: List[EventType],
        new_game: List[EventType],
        stops: List[EventType],
    ) -> None:
        self.shared_input, self.shared_output, self.shared_info = (
            shared_input,
            shared_output,
            shared_info,
        )
        self.input_ready, self.output_ready = input_ready, output_ready
        self.new_game, self.stops = new_game, stops

    def frame(self, timeout: float) -> Optional[Tuple[TensorDict, torch.Tensor, torch.Tensor]]:
        t0 = time.perf_counter()
        for i, (flag, stop) in enumerate(zip(self.input_ready, self.stops)):
            while not flag.is_set() and not stop.is_set():
                if time.perf_counter() - t0 > timeout:
                    raise RuntimeError(f'emulator {i} gave no frame for {timeout} s')
                time.sleep(0.0001)
        if any(s.is_set() for s in self.stops):
            return None
        new = torch.zeros(len(self.new_game), dtype=torch.bool)
        for w, flag in enumerate(self.new_game):
            if flag.is_set():
                flag.clear()
                new[w] = True
        return self.shared_input, self.shared_info.clone(), new

    def send(self, out: TensorDict, rows: torch.Tensor) -> None:
        rows_cpu = rows.cpu()
        for key in self.shared_output.keys():
            self.shared_output[key][rows_cpu] = out[key].float().cpu()
        for flag, stop in zip(self.input_ready, self.stops):
            if not stop.is_set():
                flag.clear()
        for flag in self.output_ready:
            flag.set()


def gpu_worker(
    rl: RLConfig, cfg: CFG, seats: List[Tuple[int, int]], resume: bool, stop_file: Path, **shared
) -> None:
    setup_logger(Path(cfg.paths.logs) / 'selfplay.log')
    try:
        play_and_learn(rl, cfg, seats, resume, stop_file, DolphinGames(**shared))
    except Exception as e:
        logger.error(f'GPU worker: {e}\n{"".join(traceback.format_tb(e.__traceback__))}')
        raise
    finally:
        for event in shared['stops']:
            event.set()
        for event in shared['output_ready']:
            event.set()


def wandb_writer(rl: RLConfig, cfg: CFG, learner: Learner):
    """The run's wandb run, or None without --wandb."""
    if not rl.wandb:
        return None
    import wandb

    start_matchup = run_info(cfg.paths.weights, run_of(rl.start)).get('matchup')
    return wandb.init(
        project=learner.wandb_project,
        name=rl.name,
        config=attr.asdict(rl)
        | summary_fields(start_matchup, learner.group, start=rl.start)
        | {'character': learner.character},
        job_type='rl',
        group=learner.group,
        resume='allow',
        id=rl.name,
    )


def play_and_learn(
    rl: RLConfig,
    cfg: CFG,
    seats: List[Tuple[int, int]],
    resume: bool,
    stop_file: Path,
    games: Games,
) -> None:
    """
    Picks the inputs of every player each frame and, every `rollout` frames, learns from what
    the learner's players did. `seats[w]` are the models of port 1 and 2 in game w: 0 is the
    learner, 1.. the anchors.
    """
    torch.manual_seed(rl.seed)
    random.seed(rl.seed)
    device = torch.device('cuda')
    assert rl.precision in ('bf16', 'tf32'), f'precision must be bf16 or tf32, not {rl.precision}'
    if rl.precision == 'tf32':
        torch.set_float32_matmul_precision('high')
    amp = rl.precision == 'bf16'
    n = len(seats)
    learner = Learner(rl, cfg, device)
    if resume:
        learner.resume()
        logger.info(f'Resumed at iteration {learner.iteration}')
    anchors = [load_agent(cfg, a, device)[0].eval() for a in opponent_runs(rl)]
    # what plays the learner's seats: the policy itself, or with overlap a copy of it, as it
    # was before the update under way
    actor = copy.deepcopy(learner.policy).eval() if rl.overlap else learner.policy
    models: List[Model] = [actor, *anchors]
    names = ['learner', *opponents(rl)]
    # the league's slots, and the iteration of the learner each holds
    league = models[1 + len(rl.anchors) :]
    league_iteration = [learner.iteration] * rl.league
    if resume:
        for slot in league:
            slot.load_state_dict(learner.policy.state_dict())
    # playing runs compiled, as in eval; the compiled learner shares its parameters, so every
    # update shows up in play
    infer = []
    for model in models:
        compiled = torch.compile(model, mode='default')
        infer.append(compiled)
    writer = wandb_writer(rl, cfg, learner)

    # which rows each model plays, and which rows learn
    row_model = torch.tensor([seats[r % n][r // n] for r in range(2 * n)], device=device)
    groups = [torch.nonzero(row_model == m).flatten() for m in range(len(models))]
    learn_rows = groups[0]
    seq_len = learner.seq_len
    # the groups that play, in the order of the rows of a frame's outputs
    played = [(m, g, torch.arange(len(g), device=device)) for m, g in enumerate(groups) if len(g)]
    order = torch.cat([g for _, g, _ in played])
    # where the learner's rows are among them: first, in the order of learn_rows
    learn_pos = torch.arange(len(learn_rows), device=device)
    assert torch.equal(order[learn_pos], learn_rows)

    # with a key-value cache: one per model that plays, over its rows
    streams: List[StreamingPolicy] = []
    row_stream = torch.zeros(2 * n, dtype=torch.long)
    row_pos = torch.zeros(2 * n, dtype=torch.long)
    if rl.kv_cache or rl.sliding:
        dtype = torch.bfloat16 if amp else torch.float32
        # play draws from a generator of its own: torch.compile, compiling the learner (in a
        # thread, with overlap), saves and later restores the global one
        sampling = torch.Generator(device).manual_seed(rl.seed)
        if rl.grouped:
            # the rows in `order`, in chunks of one size (a model with more rows has more slots),
            # each model's last chunk filled up with copies of its first row, whose presses are
            # dropped: the largest chunk that costs at most an eighth more rows
            sizes = [len(g) for _, g, _ in played]
            chunk = next(
                c
                for c in range(max(sizes), 0, -1)
                if sum(-(-s // c) * c for s in sizes) <= 1.125 * sum(sizes)
            )
            slot_models, pad_index, real_pos = [], [], []
            start = 0
            for (m, g, _), s in zip(played, sizes):
                k = -(-s // chunk)
                slot_models += [models[m]] * k
                real_pos += range(len(pad_index), len(pad_index) + s)
                pad_index += list(range(start, start + s)) + [start] * (k * chunk - s)
                start += s
            pad_index = torch.tensor(pad_index, device=device)  # padded row -> place in order
            real_pos = torch.tensor(real_pos, device=device)  # place in order -> padded row
            grouped = group(slot_models)
            streams.append(StreamingPolicy(grouped, len(pad_index), device, dtype))
            streams[0].generator = sampling
            row_pos[order.cpu()] = real_pos.cpu()
            # the learner's rows come first: rebuilding them goes through a view of their cache
            own = StreamingPolicy(models[0], 1, device, dtype)
            own.n, own.rows = len(learn_rows), streams[0].rows[: len(learn_rows)]
            own.k, own.v = streams[0].k[:, : len(learn_rows)], streams[0].v[:, : len(learn_rows)]
            own.t = streams[0].t[: len(learn_rows)]
            logger.info(
                f'grouped play: {len(slot_models)} slots of {chunk} rows for {sizes} '
                f'({len(pad_index) - len(order)} padding)'
            )
        else:
            for i, (m, g, _) in enumerate(played):
                streams.append(StreamingPolicy(models[m], len(g), device, dtype))
                streams[-1].generator = sampling
                row_stream[g.cpu()] = i
                row_pos[g.cpu()] = torch.arange(len(g))
            own = streams[0]

    frame = games.frame(120.0)
    if frame is None:
        return
    inputs = frame[0]

    # context windows as in run_eval, all rows
    window = torch.stack([inputs for _ in range(seq_len)], dim=-1).to(device)
    n_frames = torch.zeros(2 * n, dtype=torch.long, device=device)
    rows = torch.arange(2 * n, device=device)
    game_id = torch.zeros(n, dtype=torch.long, device=device)

    # what the learner's players saw and did, with up to seq_len frames of the last iteration
    # before as context; the info is per game
    T = rl.rollout
    # with sliding, enough context for the first new frame to be scored exactly as played, and
    # for the cache to be rebuilt exactly: n_layers * seq_len
    C = learner.agent_cfg.model.n_layers * seq_len if rl.sliding else seq_len - 1
    R = len(learn_rows)
    rec_inputs = torch.stack([inputs[learn_rows.cpu()] for _ in range(C + T)], dim=1).to(device)
    widths = models[0].preprocessor.mock_preds_as_tensordict()
    rec_actions = TensorDict(
        {h: torch.zeros(R, C + T, widths[h].shape[-1], device=device) for h in HEADS},
        batch_size=(R, C + T),
    )
    rec_info = torch.zeros(n, C + T, len(INFO), device=device)
    rec_game = torch.full((n, C + T), -1, dtype=torch.long, device=device)
    rec_decided = torch.ones(R, C + T, dtype=torch.bool, device=device)
    # with repeat: the learner's last outputs (in the order of learn_pos) and the frames each
    # row still holds them; 0 means it decides on this frame
    assert rl.repeat >= 1, 'repeat must be at least 1'
    # frame skip k (the models' own, model.frame_skip): every model decides on one frame in k,
    # and only those frames are seen, recorded and learned from; the others replay the presses
    skip = models[0].preprocessor.cfg.model.frame_skip
    assert all(m.preprocessor.cfg.model.frame_skip == skip for m in models), 'mixed frame skip'
    assert skip == 1 or rl.repeat == 1, 'frame skip or repeat, not both'
    game_frame = 0  # frames played since the start, to tell which ones decide
    out = TensorDict({}, batch_size=(0,))  # the last decision's presses (the first frame decides)
    held: Optional[TensorDict] = None
    hold_left = torch.zeros(R, dtype=torch.long, device=device)
    learn_game = learn_rows % n

    # results of finished games: per game, (learner seat(s), opponent)
    results: Dict[str, deque] = {a: deque(maxlen=200) for a in opponents(rl)}
    self_lengths: deque = deque(maxlen=200)
    last_info = torch.zeros(n, len(INFO))
    game_frames = torch.zeros(n, dtype=torch.long)

    def end_game(w: int) -> None:
        """Book the result of game w that just ended, from its last frame."""
        p1s, p1p, p2s, p2p = last_info[w].tolist()
        winner = 0 if (p1s, -p1p) > (p2s, -p2p) else 1
        a, b = seats[w]
        if a == 0 and b == 0:
            self_lengths.append(int(game_frames[w]) / 3600)
        else:
            learner_seat = 0 if a == 0 else 1
            anchor = names[b if a == 0 else a]
            results[anchor].append(float(winner == learner_seat))
        game_frames[w] = 0

    t = 0
    frames_played = 0
    clock = time.time()
    waited = 0.0
    # with overlap: the update under way, on a CUDA stream of its own
    pending: Optional[Background] = None
    compiled = {False: False, True: False}  # value-only and policy updates, compiled yet
    learn_stream = torch.cuda.Stream(device) if rl.overlap else None
    while frame is not None:
        inputs, info, new = frame
        for w in torch.nonzero(new).flatten().tolist():
            n_frames[w::n] = 0
            game_id[w] += 1
            end_game(w)
            for r in (w, n + w):
                if streams:
                    streams[int(row_stream[r])].reset(row_pos[r : r + 1].to(device))
            hold_left[learn_game == w] = 0
            if skip > 1 and game_frame % skip == 0:
                # the old game's last frame was held and unseen: its last decision books what
                # that frame changed (the final stock, say), or no frame of the game would
                rec_info[w, C + t - 1] = last_info[w].to(device)
        game_frame += 1
        if (game_frame - 1) % skip:
            # held: the last decision's presses again, nothing seen or recorded
            game_frames += 1
            last_info = info
            frames_played += n
            wait_start = time.perf_counter()
            games.send(out, order)
            frame = games.frame(30.0)
            waited += time.perf_counter() - wait_start
            continue
        full = n_frames >= seq_len
        idx = n_frames.clamp(max=seq_len - 1)
        for key, win in window.items():
            if full.any():
                win[full, :-1] = win[full, 1:].clone()
            win[rows, idx] = inputs[key].to(device)
        n_frames += 1
        game_frames += 1
        last_info = info

        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            if rl.grouped:
                out = streams[0].step(window[order, idx[order]][pad_index])[real_pos]
            elif streams:
                now = window[rows, idx]
                out = torch.cat([s.step(now[g]) for s, (_, g, _) in zip(streams, played)], dim=0)  # type: ignore
            else:
                out = torch.cat(
                    [infer[m](window[g], temperature=1.0)[ar, idx[g]] for m, g, ar in played],
                    dim=0,
                )  # type: ignore
        decided = hold_left == 0
        if rl.repeat > 1:
            if held is not None:
                keep = ~decided
                for h in HEADS:
                    out[h][learn_pos[keep]] = held[h][keep]
            held = out[learn_pos].clone()
            hold_left = torch.where(decided, rl.repeat - 1, hold_left - 1)
        wait_start = time.perf_counter()
        games.send(out, order)
        waited += time.perf_counter() - wait_start

        # record the learner's frames: the presses are the one-hots the heads sampled
        k = C + t
        rec_inputs[:, k] = window[learn_rows, idx[learn_rows]]
        learn_out = out[learn_pos]
        for h in HEADS:
            rec_actions[h][:, k] = F.one_hot(
                learn_out[h].argmax(-1), learn_out[h].shape[-1]
            ).float()
        rec_info[:, k] = info.to(device)
        rec_game[:, k] = game_id
        rec_decided[:, k] = decided
        t += 1
        frames_played += n

        if t >= T:
            rec = (rec_inputs, rec_actions, rec_info, rec_game, rec_decided)
            if rl.overlap:
                # the update under way (from the rollout before) has to end first
                join_start = time.time()
                stats = pending.wait() if pending is not None else None
                pending = None
                learn_wait = time.time() - join_start
                if stats is not None:
                    stats['learn_wait'] = learn_wait
                    if report(
                        rl,
                        learner,
                        writer,
                        results,
                        self_lengths,
                        stats,
                        frames_played,
                        clock,
                        waited,
                        join_start,
                        stop_file,
                    ):
                        break
                # learn from this rollout in the background: from copies, as the records go on
                snapshot = tuple(x.clone() for x in rec)
                shift_context(rec, C, T)
                learner.behaviour.load_state_dict(actor.state_dict())  # type: ignore
                actor.load_state_dict(learner.policy.state_dict())
                pending = Background(
                    learn_stream, update_from, rl, learner, snapshot, learn_rows, n, C
                )
                policy_update = learner.iteration >= rl.value_warmup
                if not compiled[policy_update]:
                    # this update compiles new graphs (this process's first, its first policy
                    # update); torch.compile is not thread-safe, so play waits for it
                    pending.thread.join()
                    compiled[policy_update] = compiled[False] = True
            else:
                learn_start = time.time()
                stats = update_from(rl, learner, rec, learn_rows, n, C)
                if report(
                    rl,
                    learner,
                    writer,
                    results,
                    self_lengths,
                    stats,
                    frames_played,
                    clock,
                    waited,
                    learn_start,
                    stop_file,
                ):
                    break
                shift_context(rec, C, T)
            if (
                rl.league
                and learner.iteration % rl.league_every == 0
                and learner.iteration not in league_iteration
            ):
                # the stalest slot becomes the learner as it is now; its games go on, and its
                # cache, made by the old parameters, is gone from the window within n_layers *
                # seq_len frames (the opponent is frozen, so nothing learns from that mismatch)
                k = (learner.iteration // rl.league_every - 1) % rl.league
                league[k].load_state_dict(learner.policy.state_dict())
                results[f'league-{k}'].clear()
                league_iteration[k] = learner.iteration
                logger.info(
                    f'league: slot {k} is now iteration {learner.iteration}; {league_iteration}'
                )
            if streams:
                if rl.grouped:
                    refresh(grouped, slot_models)  # the learner's and the league's new parameters
                # the learner's cache was made by its old parameters
                g = played[0][1]
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    if rl.sliding:
                        # the context: the last C frames, now at the front of the records
                        own.rebuild_sliding(
                            rec_inputs[:, :C], rec_game[learn_rows % n][:, :C], n_frames[g]
                        )
                    else:
                        own.rebuild(window[g], n_frames[g])
            t = 0
            frames_played = 0
            waited = 0.0
            clock = time.time()

        wait_start = time.perf_counter()
        frame = games.frame(30.0)
        waited += time.perf_counter() - wait_start
    if pending is not None:
        pending.wait()
    learner.save('last')
    if writer is not None:
        writer.finish()


class Background:
    """`fn(*args)` in a thread, on CUDA stream `stream`; `wait` gives its result, once the
    caller's stream has caught up with it."""

    def __init__(self, stream: torch.cuda.Stream, fn, *args) -> None:
        self.stream = stream
        self.result = None
        self.error: Optional[BaseException] = None
        stream.wait_stream(torch.cuda.current_stream())  # what it reads is written by now

        def run() -> None:
            try:
                with torch.cuda.stream(stream):
                    self.result = fn(*args)
            except BaseException as e:  # raised again in wait
                self.error = e

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def wait(self):
        self.thread.join()
        torch.cuda.current_stream().wait_stream(self.stream)
        if self.error is not None:
            raise self.error
        return self.result


def update_from(
    rl: RLConfig, learner: Learner, rec: tuple, learn_rows: torch.Tensor, n: int, C: int
) -> Dict[str, float]:
    """One PPO update from a rollout's records: inputs and actions of the learner's rows, info
    and game ids of every game, the first C frames context."""
    rec_inputs, rec_actions, rec_info, rec_game, rec_decided = rec
    device = rec_info.device
    learn_start = time.time()
    R, CT = rec_inputs.shape
    games_of = learn_rows % n
    seat_of = learn_rows // n
    rewards = torch.zeros(R, CT, device=device)
    dones = torch.zeros(R, CT, dtype=torch.bool, device=device)
    for r in range(R):
        rewards[r], dones[r] = rewards_and_dones(
            rec_info[games_of[r]], rec_game[games_of[r]], int(seat_of[r])
        )
    game = rec_game[games_of]
    truce_share = None
    if rl.truce_cost:
        assert C >= rl.truce_grace * 60, 'the context is shorter than truce_grace'
        costs = truce_costs(rl, rec_info, rec_game)
        rewards -= costs[games_of]
        truce_share = float((costs[:, C:] > 0).float().mean())
    # context frames that belong to the game the first new frame is in
    n_ctx = []
    for r in range(R):
        ok = (game[r, :C] == game[r, C]) & (game[r, :C] >= 0)
        first = C - int(ok.flip(0).long().cumprod(0).sum())
        n_ctx.append(first)
    # crop to the context actually there: windows() starts at index 0; with sliding, keep all
    # of it, so every update sees one shape (compiled once) and game ids mask what isn't there
    lo = 0 if rl.sliding else min(n_ctx)
    stats = learner.update(
        rec_inputs[:, lo:],
        rec_actions[:, lo:],
        rewards[:, lo:],
        dones[:, lo:],
        game[:, lo:],
        [C - lo] * R,
        rec_decided[:, lo:],
    )
    stats['learn_seconds'] = time.time() - learn_start
    if truce_share is not None:
        stats['truce_share'] = truce_share
    return stats


def report(
    rl: RLConfig,
    learner: Learner,
    writer,
    results: Dict[str, deque],
    self_lengths: deque,
    stats: Dict[str, float],
    frames_played: int,
    clock: float,
    waited: float,
    play_end: float,
    stop_file: Path,
) -> bool:
    """An update's stats with the rollout's, logged; saves when due. True if the run should
    stop."""
    stats['fps'] = frames_played / (time.time() - clock)
    # the share of the playing time spent in the games (the rest is the GPU's)
    stats['wait_share'] = waited / max(play_end - clock, 1e-9)
    stats['iteration'] = learner.iteration
    for a, res in results.items():
        if res:
            stats[f'win_rate_vs/{a}'] = float(np.mean(res))
            stats[f'games_vs/{a}'] = len(res)
    past = [x for a, res in results.items() if a.startswith('league-') for x in res]
    if past:
        stats['win_rate_vs/league'] = float(np.mean(past))
    if self_lengths:
        stats['self_game_minutes'] = float(np.mean(self_lengths))
    logger.info(
        f'iteration {learner.iteration}: '
        + ', '.join(f'{k} {v:.4g}' for k, v in stats.items() if isinstance(v, (int, float)))
    )
    if writer is not None:
        writer.log(stats, step=learner.iteration)
    if learner.iteration % rl.save_every == 0:
        learner.save()
    if stop_file.exists() or learner.iteration >= rl.max_iters:
        logger.info(f'Stopping at iteration {learner.iteration}')
        return True
    return False


def shift_context(rec: tuple, C: int, T: int) -> None:
    """The last C frames of the records become the next rollout's context."""
    rec_inputs, rec_actions, rec_info, rec_game, rec_decided = rec
    rec_inputs[:, :C] = rec_inputs[:, T:].clone()
    for h in HEADS:
        rec_actions[h][:, :C] = rec_actions[h][:, T:].clone()
    rec_info[:, :C] = rec_info[:, T:].clone()
    rec_game[:, :C] = rec_game[:, T:].clone()
    rec_decided[:, :C] = rec_decided[:, T:].clone()


# ------------------------------------------------------------------------------------------


def seat_plan(n_workers: int, n_self: int, n_anchors: int) -> List[Tuple[int, int]]:
    """Models in port 1 and 2 of every worker: the learner against itself, then the anchors in
    turn, the learner switching ports."""
    seats = [(0, 0)] * n_self
    for i in range(n_workers - n_self):
        anchor = 1 + i % n_anchors
        seats.append((0, anchor) if (i // n_anchors) % 2 == 0 else (anchor, 0))
    return seats


def parse_config(
    description: Optional[str], extra=None, **defaults
) -> Tuple[RLConfig, argparse.Namespace]:
    """The RLConfig from the command line, `defaults` overriding RLConfig's; `extra(parser)` adds
    options of the caller's."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--name', required=True, help='Run name; weights go to data/weights/<name>/.'
    )
    parser.add_argument(
        '--start', required=True, help='The agent to start from: <run> or <run>/<checkpoint>.'
    )
    parser.add_argument(
        '--anchors', nargs='*', default=[], help='Other frozen opponents (as --start).'
    )
    parser.add_argument(
        '--resume', action='store_true', help='Go on from data/weights/<name>/ckpt.pt.'
    )
    for field in attr.fields(RLConfig):
        if field.name in ('name', 'start', 'anchors'):
            continue
        flag = '--' + field.name.replace('_', '-')
        default = defaults.get(field.name, field.default)
        if field.type is bool or isinstance(field.default, bool):
            parser.add_argument(flag, action='store_true', default=default)
        else:
            parser.add_argument(flag, type=type(field.default), default=default)
    if extra is not None:
        extra(parser)
    args = parser.parse_args()
    values = {f.name: getattr(args, f.name) for f in attr.fields(RLConfig)}
    others = [a for a in args.anchors if a != args.start]
    values['anchors'] = others if values['no_start_anchor'] else [args.start, *others]
    rl = RLConfig(**values)
    assert rl.truce_cost >= 0, 'truce_cost is what a truce takes away'
    assert rl.anchors or rl.league or rl.n_self == rl.n_workers, 'games with no opponent'
    assert not (rl.opponent_character and rl.league), 'league slots play the learner'
    return rl, args


def main() -> None:
    rl, args = parse_config(__doc__)
    cfg = get_cfg_defaults()
    cfg = attr.evolve(cfg, eval=attr.evolve(cfg.eval, n_workers=rl.n_workers))
    setup_logger(Path(cfg.paths.logs) / 'selfplay.log')
    logger.info(f'RL config: {attr.asdict(rl)}')
    mp.set_start_method('spawn', force=True)

    seats = seat_plan(rl.n_workers, rl.n_self, len(opponents(rl)))
    run_names = [rl.start, *opponent_runs(rl)]
    weights = [weights_file(cfg.paths.weights, r) for r in run_names]
    pres = [Preprocessor(with_model_cfg(cfg, w), w.with_suffix('.stats.json')) for w in weights]
    assert len({p.seq_len for p in pres}) == 1, 'the agents differ in seq_len'
    assert all(p.cfg.model.frame_skip == 1 for p in pres), 'frame skip plays in the sim only'
    pairs = seat_characters(rl, seats)
    # each emulator plays one stage, drawn from rl.stages
    rng = np.random.default_rng(rl.seed)
    stages = rng.choice(STAGES, size=len(seats), p=stage_weights(rl.stages))
    seat_names = ['learner', *opponents(rl)]
    logger.info('Seats: ' + ', '.join(f'{seat_names[a]} v {seat_names[b]}' for a, b in seats))

    n = rl.n_workers
    mock = mock_framedata_as_tensordict(pres[0].trajectory_sampling_len)
    mock_inputs = [p.preprocess_inputs(mock, 'p1')[-1] for p in pres]
    widest = max(mock_inputs, key=lambda td: td['gamestate'].shape[-1]).clone()
    for td in mock_inputs:
        for key in td.keys():
            if key not in widest.keys():
                widest[key] = td[key]
    shared_input = share_and_pin_memory(torch.stack([widest for _ in range(2 * n)], dim=0))  # type: ignore
    shared_output = share_and_pin_memory(
        torch.stack([pres[0].mock_preds_as_tensordict() for _ in range(2 * n)], dim=0)  # type: ignore
    )
    shared_info = torch.zeros(n, len(INFO)).share_memory_()
    input_ready = [mp.Event() for _ in range(n)]
    output_ready = [mp.Event() for _ in range(n)]
    new_game = [mp.Event() for _ in range(n)]
    stops = [mp.Event() for _ in range(n)]
    stop_file = Path('jdh/stop-rl').resolve()
    stop_file.unlink(missing_ok=True)

    gpu = mp.Process(
        target=gpu_worker,
        kwargs=dict(
            rl=rl,
            cfg=cfg,
            seats=seats,
            resume=args.resume,
            stop_file=stop_file,
            shared_input=shared_input,
            shared_output=shared_output,
            shared_info=shared_info,
            input_ready=input_ready,
            output_ready=output_ready,
            new_game=new_game,
            stops=stops,
        ),
    )
    gpu.start()

    replay_root = cfg.paths.replays / 'rl' / rl.name
    ports = find_open_udp_ports(n)
    workers = []
    for w, (a, b) in enumerate(seats):
        replay_dir = replay_root / f'{w:03d}'
        replay_dir.mkdir(parents=True, exist_ok=True)
        p = mp.Process(
            target=emulator_worker,
            kwargs=dict(
                cfg=cfg,
                rank=w,
                port=ports[w],
                matchup=Matchup(
                    str(stages[w]), character(pairs[w][0]).melee, character(pairs[w][1]).melee, 0, 1
                ),
                replay_dir=replay_dir,
                preprocessors=(pres[a], pres[b]),
                shared_input=shared_input,
                shared_output=shared_output,
                shared_info=shared_info,
                input_ready=input_ready[w],
                output_ready=output_ready[w],
                new_game=new_game[w],
                stop=stops[w],
                sdi_cap=rl.sdi_cap,
            ),
        )
        p.start()
        workers.append(p)
    try:
        gpu.join()
    except KeyboardInterrupt:
        stop_file.touch()
        gpu.join()
    for event in stops:
        event.set()
    for p in workers:
        p.join(timeout=60)
    logger.info('Self-play ended')


if __name__ == '__main__':
    main()
