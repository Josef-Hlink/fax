"""
Self-play in the simulator as fax/rl/selfplay.py's play_and_learn does it, with the card kept busy.

There, a frame of 256 games takes some 23 ms of which the card works 4: it waits for the simulator,
for the preprocessing on the CPU and, most of all, for Python to launch some 550 small kernels. Here

- the simulator's processes write each frame as one block of numbers into shared memory (Shards)
- the card makes the models' inputs of it (Inputs), plays the models and picks the presses in one
  CUDA graph: a single launch a frame (Half.build)
- the games are in two halves: one half's games step while the card thinks about the other's

The games, the agents' inputs and the learning are the same: `python -m fax.rl.fastplay` checks the
inputs and the presses' odds against SimEnv's and the plain step's. Only for the settings we train
with: --sliding, RoPE models, one decision a frame.
"""

import copy
import multiprocessing as mp
import random
import time
from collections import deque
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from tensordict import TensorDict

from fax.config import CFG
from fax.model import Model
from fax.processing.preprocessor import Preprocessor
from fax.processing.transformations import _get_closest_2D_cluster, get_closest_1D_cluster
from fax.rl.cropped import features_cropped
from fax.rl.grouped import group, refresh
from fax.rl.stream import StreamingPolicy
from fax.utils.constants import INCLUDED_BUTTONS, SHOULDER_CENTERS, STICK_CENTERS

# the columns of a game's frame: per player the numbers the models read, in the order of the input
# set 'extended', then what is embedded and the presses that made the frame, as indices
NUMBERS = (
    'percent',
    'stock',
    'facing',
    'invulnerable',
    'jumps_left',
    'on_ground',
    'shield_strength',
    'position_x',
    'position_y',
    'action_frame',
    'hitstun_left',
    'hitlag_left',
    'speed_air_x_self',
    'speed_ground_x_self',
    'speed_y_self',
    'speed_x_attack',
    'speed_y_attack',
)
INDICES = ('character', 'action', 'main_stick', 'c_stick', 'shoulder', 'buttons')
P = len(NUMBERS) + len(INDICES)  # columns per player
STAGE, FRESH = 2 * P, 2 * P + 1  # the stage's index; whether the frame starts a new game
COLUMNS = 2 * P + 2
STOCK, PERCENT = NUMBERS.index('stock'), NUMBERS.index('percent')
INFO_COLUMNS = [STOCK, PERCENT, P + STOCK, P + PERCENT]  # selfplay's INFO
# the presses in the order the model decodes them, and the one SimGames.act takes them in
HEADS = ('c_stick', 'main_stick', 'buttons', 'shoulder')
ACT = [HEADS.index(h) for h in ('buttons', 'main_stick', 'c_stick', 'shoulder')]
CONTROLLER = ('main_stick', 'c_stick', 'shoulder', 'buttons')  # the order in the model's input
WIDTHS = {
    'main_stick': len(STICK_CENTERS),
    'c_stick': len(STICK_CENTERS),
    'shoulder': len(SHOULDER_CENTERS),
    'buttons': len(INCLUDED_BUTTONS),
}


# ------------------------------------------------------------------------------------------
# the simulator's processes


def write_frame(sim, out: np.ndarray, fresh: Optional[np.ndarray] = None) -> None:
    """The current frame of every game of `sim` (SimGames) into `out` (n, COLUMNS)."""
    from fax.rl.sim import NO_BUTTON, processed_stick

    f = sim.feature_arrays()
    for i, p in enumerate(('p1', 'p2')):
        for j, name in enumerate(NUMBERS):
            out[:, i * P + j] = f[f'{p}_{name}']
        k = i * P + len(NUMBERS)
        out[:, k] = f[f'{p}_character']
        out[:, k + 1] = f[f'{p}_action']
        # the presses as the preprocessor reads them back from the game: the stick's place
        # nearest to what the game reports, the trigger after Melee processed it, and L for a
        # full shoulder where no other button is held (sim.one_button)
        if not hasattr(sim, 'stick_seen'):
            centers = processed_stick(STICK_CENTERS)
            sim.stick_seen = _get_closest_2D_cluster(centers[:, 0], centers[:, 1], STICK_CENTERS)
        heads = sim.applied[i]
        out[:, k + 2] = sim.stick_seen[heads[:, 1]]
        out[:, k + 3] = sim.stick_seen[heads[:, 2]]
        out[:, k + 4] = get_closest_1D_cluster(f[f'{p}_l_shoulder'], SHOULDER_CENTERS)
        full = (heads[:, 0] == NO_BUTTON) & (SHOULDER_CENTERS[heads[:, 3]] >= 1.0)
        out[:, k + 5] = np.where(full, INCLUDED_BUTTONS.index('BUTTON_L'), heads[:, 0])
    out[:, STAGE] = f['stage']
    out[:, FRESH] = 0 if fresh is None else fresh


def _shard(conn, frames: str, heads: str, n: int, lo: int, hi: int, kw: Dict) -> None:
    """A process of Shards: steps games lo to hi whenever told to."""
    from fax.rl.sim import SimGames

    a, b = SharedMemory(frames), SharedMemory(heads)
    out = np.ndarray((n, COLUMNS), np.float32, a.buf)[lo:hi]
    act = np.ndarray((2, n, 4), np.int64, b.buf)[:, lo:hi]
    sim = SimGames(hi - lo, **kw)
    try:
        write_frame(sim, out)
        conn.send_bytes(b'.')
        while conn.recv_bytes() == b's':
            sim.act(0, act[0])
            sim.act(1, act[1])
            fresh, _ = sim.step()
            write_frame(sim, out, fresh)
            conn.send_bytes(b'.')
    except EOFError:
        pass
    finally:
        sim.close()
        del out, act
        a.close()
        b.close()


class Shards:
    """
    `n` games over `shards` processes that read the presses from and write the frames to shared
    memory: `heads` (2, n, 4) as SimGames.act takes them, `frames` (n, COLUMNS), pinned. `start`
    begins a frame, `wait` ends it.
    """

    def __init__(self, n: int, shards: int, seed: int, pairs=None, **kw) -> None:
        self.n = n
        self.memory = [
            SharedMemory(create=True, size=n * COLUMNS * 4),
            SharedMemory(create=True, size=2 * n * 4 * 8),
        ]
        self.frames = np.ndarray((n, COLUMNS), np.float32, self.memory[0].buf)
        self.heads = np.ndarray((2, n, 4), np.int64, self.memory[1].buf)
        self.heads[:] = 0
        # pinned, so the card copies the frames by itself
        self.pinned = torch.from_numpy(self.frames)
        code = torch.cuda.cudart().cudaHostRegister(
            self.pinned.data_ptr(), self.pinned.numel() * 4, 0
        )
        assert int(code) == 0, f'cudaHostRegister: {code}'
        ctx = mp.get_context('spawn')  # no CUDA or torch state in the workers
        bounds = np.cumsum([0, *[n // shards + (i < n % shards) for i in range(shards)]])
        self.conns, self.procs = [], []
        for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            parent, child = ctx.Pipe()
            own = kw | {
                'seed': seed * 1000 + i,
                'pairs': None if pairs is None else list(pairs[lo:hi]),
            }
            names = (self.memory[0].name, self.memory[1].name)
            proc = ctx.Process(
                target=_shard, args=(child, *names, n, int(lo), int(hi), own), daemon=True
            )
            proc.start()
            child.close()  # so a shard that dies is an error here, not a wait without end
            self.conns.append(parent)
            self.procs.append(proc)

    def start(self) -> None:
        for c in self.conns:
            c.send_bytes(b's')

    def wait(self) -> None:
        for c in self.conns:
            c.recv_bytes()

    def close(self) -> None:
        for c, p in zip(self.conns, self.procs):
            if p.is_alive():
                c.send_bytes(b'q')
        for c, p in zip(self.conns, self.procs):
            p.join(timeout=10)
            c.close()
        torch.cuda.cudart().cudaHostUnregister(self.pinned.data_ptr())
        del self.frames, self.heads, self.pinned
        for m in self.memory:
            m.close()
            m.unlink()


# ------------------------------------------------------------------------------------------
# the models' inputs, on the card


class Inputs:
    """
    What the models see of the frames: row w is port 1 of game w, row n + w its port 2. Each row is
    normalized with its own model's stats (`pres[seats[game][port]]`), as SimEnv does it.
    """

    def __init__(
        self, pres: Sequence[Preprocessor], seats: Sequence[Tuple[int, int]], device: torch.device
    ) -> None:
        n = len(seats)
        assert all(p.cfg.model.inputs == 'extended' for p in pres), "only the inputs 'extended'"
        tables = [self.table(p) for p in pres]
        ego = torch.tensor([seats[r % n][r // n] for r in range(2 * n)])
        # (2 n, 2 numbers): how each number of the ego and then the opponent is scaled
        port = torch.arange(2 * n) // n
        self.scale = torch.empty(4, 2 * n, 2 * len(NUMBERS))
        for m, t in enumerate(tables):  # t (4, 2 ports, numbers)
            for own in (0, 1):
                rows = (ego == m) & (port == own)
                self.scale[:, rows] = torch.cat([t[:, own], t[:, 1 - own]], dim=-1)[:, None]
        self.scale = self.scale.to(device)

    @staticmethod
    def table(pre: Preprocessor) -> torch.Tensor:
        """(4, 2, numbers): factor, offset, and lower and upper bound of each port's numbers."""
        out = torch.empty(4, 2, len(NUMBERS), dtype=torch.float64)
        names = [f for f in pre.input_config.player_features if f not in ('character', 'action')]
        assert tuple(names) == NUMBERS, 'the input set changed: its columns here must too'
        for i, p in enumerate(('p1', 'p2')):
            for j, name in enumerate(NUMBERS):
                s = pre.stats[f'{p}_{name}']
                how = pre.input_config.transformation_by_feature_name[name].__name__
                a, b, bound = {
                    'normalize': (2 / (s.max - s.min), -2 * s.min / (s.max - s.min) - 1, np.inf),
                    'invert_and_normalize': (
                        -2 / (s.max - s.min),
                        2 * s.max / (s.max - s.min) - 1,
                        np.inf,
                    ),
                    'standardize': (1 / s.std, -s.mean / s.std, np.inf),
                    'standardize_clip': (1 / s.std, -s.mean / s.std, 5.0),
                }[how]
                out[:, i, j] = torch.tensor([a, b, -bound, bound], dtype=torch.float64)
        return out.float()

    def of(
        self, frames: torch.Tensor, rows: torch.Tensor, scale: Optional[torch.Tensor] = None
    ) -> TensorDict:
        """The inputs of `rows` from `frames` (n, ..., COLUMNS), as (len(rows), ...); `scale`:
        self.scale[:, rows], if at hand."""
        n = len(frames)
        x = frames[rows % n]
        first = (rows < n).view(-1, *(1,) * (x.dim() - 1))
        ego = torch.where(first, x[..., :P], x[..., P : 2 * P])
        opp = torch.where(first, x[..., P : 2 * P], x[..., :P])
        k = len(NUMBERS)
        a, b, lo, hi = (self.scale[:, rows] if scale is None else scale).view(
            4, len(rows), *(1,) * (x.dim() - 2), 2 * k
        )
        numbers = torch.cat([ego[..., :k], opp[..., :k]], dim=-1)
        pressed = {h: ego[..., k + INDICES.index(h)] for h in CONTROLLER}
        return TensorDict(
            {
                'stage': x[..., STAGE : STAGE + 1].int(),
                'ego_character': ego[..., k : k + 1].int(),
                'opponent_character': opp[..., k : k + 1].int(),
                'ego_action': ego[..., k + 1 : k + 2].int(),
                'opponent_action': opp[..., k + 1 : k + 2].int(),
                'controller': torch.cat([one_hot(pressed[h], WIDTHS[h]) for h in CONTROLLER], -1),
                'gamestate': torch.minimum(torch.maximum(numbers * a + b, lo), hi),
            },
            batch_size=x.shape[:-1],
        )


def one_hot(index: torch.Tensor, width: int) -> torch.Tensor:
    """F.one_hot, as floats and without its checks on the host."""
    return (index[..., None] == torch.arange(width, device=index.device)).float()


def presses(heads: torch.Tensor) -> TensorDict:
    """The one-hots of recorded presses (..., 4), in the order of HEADS."""
    return TensorDict(
        {h: one_hot(heads[..., i], WIDTHS[h]) for i, h in enumerate(HEADS)},
        batch_size=heads.shape[:-1],
    )


# ------------------------------------------------------------------------------------------
# half of the games


class Half:
    """Some of the games: their processes, the models' cache for them and the step that plays."""

    def __init__(
        self,
        games: Shards,
        seats: List[Tuple[int, int]],
        models: List[Model],
        pres: List[Preprocessor],
        device: torch.device,
        dtype: torch.dtype,
        seed: int,
    ) -> None:
        self.games, self.seats, self.device, self.dtype = games, seats, device, dtype
        n = self.n = len(seats)
        self.inputs = Inputs(pres, seats, device)
        row_model = torch.tensor([seats[r % n][r // n] for r in range(2 * n)])
        groups = [torch.nonzero(row_model == m).flatten() for m in range(len(models))]
        played = [(m, g) for m, g in enumerate(groups) if len(g)]
        self.learn_rows = groups[0].to(device)
        # rows in chunks of one size, one model each, as in play_and_learn: the largest that costs
        # at most an eighth more rows; the last chunk of a model filled up with its first row
        sizes = [len(g) for _, g in played]
        chunk = next(
            c
            for c in range(max(sizes), 0, -1)
            if sum(-(-s // c) * c for s in sizes) <= 1.125 * sum(sizes)
        )
        self.slots: List[int] = []  # the model of each chunk
        padded, place = [], torch.empty(2 * n, dtype=torch.long)
        for m, g in played:
            k = -(-len(g) // chunk)
            self.slots += [m] * k
            place[g] = torch.arange(len(g)) + len(padded)
            padded += g.tolist() + [int(g[0])] * (k * chunk - len(g))
        self.padded = torch.tensor(padded, device=device)  # place in the batch -> row
        self.place = place.to(device)  # row -> its place in the batch
        self.models = models
        self.grouped = group([models[m] for m in self.slots])
        self.stream = StreamingPolicy(self.grouped, len(padded), device, dtype)
        self.stream.generator = torch.Generator(device).manual_seed(seed)
        # the learner's rows come first
        assert torch.equal(self.place[self.learn_rows], torch.arange(len(groups[0]), device=device))
        self.frames = torch.zeros(n, COLUMNS, device=device)
        self.heads = torch.zeros(2 * n, 4, dtype=torch.uint8, device=device)
        self.heads_cpu = torch.zeros(2 * n, 4, dtype=torch.uint8, pin_memory=True)
        self.done = torch.cuda.Event()

    def think(self) -> None:
        """self.frames -> self.heads: what the graph holds."""
        scale = self.inputs.scale[:, self.padded]
        inputs = self.inputs.of(self.frames, self.padded, scale)
        fresh = self.frames[self.padded % self.n, FRESH] > 0
        self.stream.t.copy_(torch.where(fresh, 0, self.stream.t))
        out = self.stream.step(inputs)
        heads = torch.stack([out[h].argmax(-1) for h in HEADS], dim=-1)
        self.heads.copy_(heads[self.place])

    def build(self) -> None:
        """Record `think` as a CUDA graph. The weights are cast in the graph (no autocast cache),
        so it plays with what `refresh` puts in them."""
        with (
            torch.no_grad(),
            torch.autocast(
                'cuda', self.dtype, enabled=self.dtype == torch.bfloat16, cache_enabled=False
            ),
        ):
            for _ in range(3):
                self.think()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            self.graph.register_generator_state(self.stream.generator)
            with torch.cuda.graph(self.graph):
                self.think()
        self.stream.t.zero_()

    def refresh(self) -> None:
        refresh(self.grouped, [self.models[m] for m in self.slots])

    def play(self) -> None:
        """Think about the frame the games are at, and let them play the next one."""
        self.frames.copy_(self.games.pinned, non_blocking=True)
        self.graph.replay()
        self.heads_cpu.copy_(self.heads, non_blocking=True)
        self.done.record()
        self.done.synchronize()
        self.games.heads[:] = self.heads_cpu.numpy()[:, ACT].reshape(2, self.n, 4)
        self.games.start()

    @torch.no_grad()
    def rebuild(self, inputs: TensorDict, game: torch.Tensor, played: torch.Tensor) -> None:
        """
        The cache of the learner's rows from scratch, with the weights they play with now, as
        StreamingPolicy.rebuild_sliding makes it: `inputs` (R, C) and `game` are their last
        C = n_layers * seq_len frames, `played` (R,) the frames of their game so far.
        """
        model, s = self.models[0], self.stream
        L, C = s.L, game.shape[1]
        for i in range(0, len(game), 64):
            memory: List[torch.Tensor] = []
            features_cropped(model, inputs[i : i + 64], game[i : i + 64], L, memory)
            t = played[i : i + 64]
            number = t[:, None] - C + torch.arange(C - L, C, device=self.device)
            slot = (number % L)[:, None, :, None]
            rows = slice(i, i + len(t))
            for layer, (block, x) in enumerate(zip(model.transformer['h'], memory)):
                h = block.ln_1(x[:, x.shape[1] - L :])
                _, k, v = block.attn.c_attn(h).split(block.attn.n_embd, dim=2)
                k = s.rotate(k.view(len(t), L, s.H, s.hs).transpose(1, 2), number)
                v = v.view(len(t), L, s.H, s.hs).transpose(1, 2)
                s.k[layer, rows].scatter_(2, slot.expand_as(k), k.to(s.k.dtype))
                s.v[layer, rows].scatter_(2, slot.expand_as(v), v.to(s.v.dtype))


# ------------------------------------------------------------------------------------------
# play and learn


def rewards_and_dones(info: torch.Tensor, game: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """selfplay.rewards_and_dones for port 1 of all games at once: info (n, T, 4), game (n, T)."""
    from fax.rl.selfplay import DAMAGE_REWARD, STOCK_REWARD

    same = game[:, 1:] == game[:, :-1]
    change = (info[:, 1:] - info[:, :-1]) * same[..., None]
    stocks = (-change[..., 2]).clamp(min=0) - (-change[..., 0]).clamp(min=0)
    damage = change[..., 3].clamp(min=0) - change[..., 1].clamp(min=0)
    r = STOCK_REWARD * stocks + DAMAGE_REWARD * damage
    return F.pad(r, (0, 1)), F.pad(~same, (0, 1))


def play_and_learn(
    rl, cfg: CFG, sim_kw: Dict, shards: int, resume: bool, stop_file: Path, n_halves: int = 2
) -> None:
    """selfplay.play_and_learn, for `rl.n_workers` games in `n_halves` parts of `shards`
    processes each; `sim_kw` goes to SimGames."""
    from fax.rl import selfplay as sp

    assert rl.sliding and rl.repeat == 1, 'fastplay needs --sliding and decides every frame'
    assert rl.n_workers % n_halves == 0 and rl.n_self % n_halves == 0, 'games do not split'
    torch.manual_seed(rl.seed)
    random.seed(rl.seed)
    device = torch.device('cuda')
    if rl.precision == 'tf32':
        torch.set_float32_matmul_precision('high')
    amp = rl.precision == 'bf16'
    dtype = torch.bfloat16 if amp else torch.float32
    learner = sp.Learner(rl, cfg, device)
    if resume:
        learner.resume()
        logger.info(f'Resumed at iteration {learner.iteration}')
    anchors = [sp.load_agent(cfg, a, device)[0].eval() for a in sp.opponent_runs(rl)]
    actor = copy.deepcopy(learner.policy).eval() if rl.overlap else learner.policy
    models: List[Model] = [actor, *anchors]
    assert all(m.preprocessor.cfg.model.frame_skip == 1 for m in models), 'no frame skip here'
    names = ['learner', *sp.opponents(rl)]
    league = models[1 + len(rl.anchors) :]
    league_iteration = [learner.iteration] * rl.league
    if resume:
        for slot in league:
            slot.load_state_dict(learner.policy.state_dict())
    writer = sp.wandb_writer(rl, cfg, learner)

    m = rl.n_workers // n_halves
    seats = sp.seat_plan(m, rl.n_self // n_halves, len(sp.opponents(rl)))
    pairs = sp.seat_characters(rl, seats)
    n = m * n_halves
    halves: List[Half] = []
    try:
        for h in range(n_halves):
            games = Shards(m, shards, seed=rl.seed * n_halves + h, pairs=pairs, **sim_kw)
            pres = [x.preprocessor for x in models]
            halves.append(Half(games, seats, models, pres, device, dtype, rl.seed + h))
        for half in halves:
            half.build()
        logger.info(
            f'fast play: {n_halves} x {m} games, {len(halves[0].slots)} slots of '
            f'{len(halves[0].padded) // len(halves[0].slots)} rows each'
        )
        _loop(rl, learner, actor, halves, names, league, league_iteration, writer, stop_file, n)
    finally:
        for half in halves:
            half.games.close()
    learner.save('last')
    if writer is not None:
        writer.finish()


def _loop(
    rl,
    learner,
    actor: Model,
    halves: List[Half],
    names: List[str],
    league: List[Model],
    league_iteration: List[int],
    writer,
    stop_file: Path,
    n: int,
) -> None:
    from fax.rl import selfplay as sp

    device, m, H = learner.device, halves[0].n, len(halves)
    amp = rl.precision == 'bf16'
    T = rl.rollout
    C = learner.agent_cfg.model.n_layers * learner.seq_len
    assert not rl.truce_cost or C >= rl.truce_grace * 60, 'the context is shorter than truce_grace'
    # every game's frames, presses and game number, the last C frames of the rollout before first;
    # the games of half h are rows h * m on
    frames = torch.zeros(n, C + T, COLUMNS, device=device)
    heads = torch.zeros(H, 2 * m, C + T, 4, dtype=torch.uint8, device=device)
    game = torch.full((n, C + T), -1, dtype=torch.long, device=device)
    number = torch.zeros(n, dtype=torch.long, device=device)  # each game's, as it goes on
    part = [slice(h * m, (h + 1) * m) for h in range(H)]
    learn_rows = halves[0].learn_rows  # the same in every half

    def views(source: torch.Tensor, upto: int) -> TensorDict:
        """The learner's inputs of the first `upto` frames, half after half."""
        return torch.cat(  # type: ignore
            [half.inputs.of(source[p, :upto], learn_rows) for half, p in zip(halves, part)]
        )

    def learn(frames: torch.Tensor, heads: torch.Tensor, game: torch.Tensor) -> Dict[str, float]:
        start = time.time()
        first, done = rewards_and_dones(frames[..., INFO_COLUMNS], game)
        rows = [torch.cat([h * m + learn_rows % m]) for h in range(H)]
        g = torch.cat(rows)  # each learning row's game
        sign = torch.where(learn_rows < m, 1.0, -1.0).repeat(H)[:, None]  # what port 1 wins
        rewards = first[g] * sign
        costs = None
        if rl.truce_cost:
            costs = sp.truce_costs(rl, frames[..., INFO_COLUMNS], game)
            rewards = rewards - costs[g]
        actions = presses(torch.cat([heads[h][learn_rows] for h in range(H)]))
        R = len(g)
        stats = learner.update(
            views(frames, C + T), actions, rewards, done[g], game[g], [C] * R, None
        )
        stats['learn_seconds'] = time.time() - start
        if costs is not None:
            stats['truce_share'] = float((costs[:, C:] > 0).float().mean())
        return stats

    results: Dict[str, deque] = {a: deque(maxlen=200) for a in names[1:]}
    lengths: deque = deque(maxlen=200)
    last = np.zeros((n, 4), np.float32)
    length = np.zeros(n, dtype=np.int64)

    def end_games(h: int, ended: np.ndarray) -> None:
        """Book the results of half h's games that just ended, from their last frames."""
        for w in ended:
            i = h * m + int(w)
            p1s, p1p, p2s, p2p = last[i].tolist()
            winner = 0 if (p1s, -p1p) > (p2s, -p2p) else 1
            a, b = halves[h].seats[w]
            if a == 0 and b == 0:
                lengths.append(int(length[i]) / 3600)
            else:
                results[names[b if a == 0 else a]].append(float(winner == (0 if a == 0 else 1)))
            length[i] = 0

    pending: Optional[sp.Background] = None
    compiled = {False: False, True: False}  # value-only and policy updates, compiled yet
    learn_stream = torch.cuda.Stream(device) if rl.overlap else None
    clock, waited = time.time(), 0.0
    while True:
        for t in range(T):
            for h, half in enumerate(halves):
                start = time.perf_counter()
                half.games.wait()
                waited += time.perf_counter() - start
                now = half.games.frames
                ended = np.flatnonzero(now[:, FRESH])
                if len(ended):
                    end_games(h, ended)
                    number[h * m + torch.from_numpy(ended).to(device)] += 1
                last[part[h]] = now[:, INFO_COLUMNS]
                length[part[h]] += 1
                half.play()
                frames[part[h], C + t] = half.frames
                heads[h, :, C + t] = half.heads
                game[part[h], C + t] = number[part[h]]

        played = n * T
        if rl.overlap:
            join = time.time()
            stats = pending.wait() if pending is not None else None
            pending = None
            if stats is not None:
                stats['learn_wait'] = time.time() - join
                if sp.report(
                    rl,
                    learner,
                    writer,
                    results,
                    lengths,
                    stats,
                    played,
                    clock,
                    waited,
                    join,
                    stop_file,
                ):
                    break
            snapshot = (frames.clone(), heads.clone(), game.clone())
            learner.behaviour.load_state_dict(actor.state_dict())
            actor.load_state_dict(learner.policy.state_dict())
            pending = sp.Background(learn_stream, learn, *snapshot)
            policy_update = learner.iteration >= rl.value_warmup
            if not compiled[policy_update]:
                # this update compiles new graphs; torch.compile is not thread-safe
                pending.thread.join()
                compiled[policy_update] = compiled[False] = True
        else:
            join = time.time()
            stats = learn(frames, heads, game)
            if sp.report(
                rl, learner, writer, results, lengths, stats, played, clock, waited, join, stop_file
            ):
                break
        clock, waited = time.time(), 0.0
        for x in (frames, heads.view(n * 2, C + T, 4), game):
            x[:, :C] = x[:, T:].clone()
        if (
            rl.league
            and learner.iteration % rl.league_every == 0
            and learner.iteration not in league_iteration
        ):
            # as in play_and_learn: the stalest slot becomes the learner as it is now
            k = (learner.iteration // rl.league_every - 1) % rl.league
            league[k].load_state_dict(learner.policy.state_dict())
            results[f'league-{k}'].clear()
            league_iteration[k] = learner.iteration
            logger.info(
                f'league: slot {k} is now iteration {learner.iteration}; {league_iteration}'
            )
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            for h, half in enumerate(halves):
                half.refresh()
                rows = learn_rows % m
                own = game[part[h]][rows, :C]
                # frames of the current game among the last C; more than C - seq_len is as good
                # as the true count for the window, but the slots go by the true count
                half.rebuild(
                    half.inputs.of(frames[part[h], :C], learn_rows),
                    own,
                    half.stream.t[half.place[learn_rows]],
                )
    if pending is not None:
        pending.wait()


# ------------------------------------------------------------------------------------------


def _check(frames: int, dtype: torch.dtype, n: int = 32) -> None:
    """The inputs, the cache after `frames` frames, with new weights halfway, and its rebuild,
    against SimEnv, a plain StreamingPolicy and rebuild_sliding, on the same games."""
    from fax.config import get_cfg_defaults
    from fax.rl.selfplay import load_agent
    from fax.rl.sim import SimEnv, SimGames

    cfg, device = get_cfg_defaults(), torch.device('cuda')
    torch.manual_seed(0)
    agents = ['masterfox-100', 'rl-scratch-100/rl-scratch-100-i2000']
    models = [load_agent(cfg, a, device)[0].eval() for a in agents]
    pres = [x.preprocessor for x in models]
    seats = [(0, 0)] * (n // 2) + [(0, 1), (1, 0)] * (n // 4)

    class Here:
        """Shards in this process, over a SimGames both sides look at."""

        def __init__(self) -> None:
            self.sim = SimGames(n, seed=3, data_dir='data/msl', stages='mix', sdi_cap=2)
            self.frames = np.zeros((n, COLUMNS), np.float32)
            self.pinned = torch.from_numpy(self.frames)
            self.heads = np.zeros((2, n, 4), np.int64)
            write_frame(self.sim, self.frames)

        def start(self) -> None:
            self.sim.act(0, self.heads[0])
            self.sim.act(1, self.heads[1])
            fresh, _ = self.sim.step()
            write_frame(self.sim, self.frames, fresh)

    games = Here()
    env = SimEnv(games.sim, pres, seats)
    amp = dtype == torch.bfloat16
    half = Half(games, seats, models, pres, device, dtype, 0)  # type: ignore
    half.build()
    learn = half.learn_rows
    plain = StreamingPolicy(models[0], len(learn), device, dtype)
    worst: Dict[str, float] = {}
    C = 4 * plain.L
    seen: deque = deque(maxlen=C)
    ids: deque = deque(maxlen=C)
    number = torch.zeros(n, dtype=torch.long)
    # no autocast cache: it would keep the casts of the old weights
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16, amp, cache_enabled=False):
        for t in range(frames):
            frame = env.frame(0)
            assert frame is not None
            want = frame[0].to(device)
            games_new = torch.from_numpy(games.frames[:, FRESH] > 0)
            number += games_new
            for w in torch.nonzero(games_new).flatten().tolist():
                plain.reset(torch.nonzero(learn % n == w).flatten())
            got = half.inputs.of(games.pinned.to(device), torch.arange(2 * n, device=device))
            for key in want.keys():
                gap = float((got[key].float() - want[key].float().view(got[key].shape)).abs().max())
                worst[key] = max(worst.get(key, 0.0), gap)
            seen.append(want[learn])
            ids.append(number.to(device)[learn % n])
            plain.step(want[learn])
            half.play()
            if t == frames // 2:
                for p in models[0].parameters():
                    p.add_(torch.randn_like(p) * p.std().nan_to_num(0) * 0.05)
                half.refresh()
    print('largest difference of the inputs:', {k: float(f'{v:.2g}') for k, v in worst.items()})
    R = len(learn)
    assert torch.equal(plain.t, half.stream.t[:R])

    def gap(a: torch.Tensor, b: torch.Tensor) -> str:
        used = (plain.distances() < plain.L)[None, :, None, :, None].expand_as(a)
        d = (a.float() - b.float())[used]
        return f'{float(d.norm() / b.float()[used].norm()):.2g}'

    k, v = half.stream.k[:, :R], half.stream.v[:, :R]
    print('cache, graph v plain step: keys', gap(k, plain.k), 'values', gap(v, plain.v))
    print(f'games started: {int(number.sum())}')
    pad = C - len(seen)
    inputs = torch.stack([seen[0]] * pad + [*seen], dim=1)
    game = torch.stack([ids[0] * 0 - 1] * pad + [*ids], dim=1)
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16, amp):
        plain.rebuild_sliding(inputs, game, plain.t.clone())
        half.rebuild(inputs, game, half.stream.t[:R])  # type: ignore
    print('rebuilt, cropped v whole: keys', gap(k, plain.k), 'values', gap(v, plain.v))


if __name__ == '__main__':
    _check(700, torch.bfloat16)
    _check(9000, torch.float32)
