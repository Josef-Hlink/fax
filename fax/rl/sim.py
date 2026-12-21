"""
Games in melee-sim-light (https://github.com/kyhavlov/melee-sim-light), a C simulator of Melee
built from the decompilation: many dittos (Fox's by default) on Battlefield in one batch, each
frame turned into the fields eval reads from libmelee (`extract_eval_gamestate_as_tensordict`), so
an agent sees what it would see in Dolphin and its preprocessor works unchanged.

Checked against Dolphin (vladfi1's exi-ai build, what eval plays on):
- Fed the recorded inputs of our own agent-vs-agent replays, the simulator reproduces positions,
  stocks and percents exactly until the game's random numbers part ways: Dolphin also draws them
  for visual effects, which the simulator does not run, so from then on a game takes another
  but equally real course (a different tumble animation, for example).
- Dolphin's pipes and the simulator map a stick value v to the same raw value, round(160 v - 80),
  so the processed stick the game reports is raw / 80 for every value the agents use.
- An analog trigger value sent through Dolphin's pipes never reaches the game: a light shoulder
  (0.4) does nothing, a full one works only by the L click eval adds. So here too.
libmelee's hitstun_left is a raw state variable in every action, hitstun only while in hitstun
(elsewhere timers of Fox's specials, up to a few hundred, which the agents use). Upstream reports
it only in hitstun. libmelee's shoulders are the trigger after Melee processed it: 0.35 while Z
is held, and kept at its last value through hitlag, which upstream does not report. So fax needs
a build that reports both as Slippi records them: branch fax-raw-misc of the simulator, marked
by melee_sim.FAX_RAW_MISC and FAX_TRIGGER (the trigger in place of ground_id, in 1/10000ths).
One field can still differ from libmelee's:
- action_frame: the simulator floors the frame counter, libmelee truncates it; they differ only
  for negative fractions. (libmelee's +1 for actions Melee counts from 0 is done here too.)

That build is a local clone, so it is not in pyproject.toml: a path source there would break
`uv sync --locked` on every machine without it. Install it into the venv by hand,
`uv pip install -e <clone>`, and sync with `uv sync --extra peppi --inexact` so syncing keeps it.
"""

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import melee
import melee_sim as msl
import numpy as np
import torch
from tensordict import TensorDict

from fax.processing.preprocessor import Preprocessor
from fax.rl.sdi_cap import SdiCap, stick_axes
from fax.utils.cast import character as cast_character
from fax.utils.constants import (
    INCLUDED_BUTTONS,
    MELEE_ACTION_ID_TO_INDEX,
    MELEE_CHARACTER_ID_TO_INDEX,
    MELEE_STAGE_ID_TO_INDEX,
    SHOULDER_CENTERS,
    STICK_CENTERS,
)
from fax.utils.stages import STAGES, stage_weights

if not (getattr(msl, 'FAX_RAW_MISC', False) and getattr(msl, 'FAX_TRIGGER', False)):
    raise ImportError(
        'fax needs the build of melee_sim that reports the raw state variable and the processed '
        'trigger (branch fax-raw-misc), see the docstring of fax/rl/sim.py'
    )

PLAYERS = ('p1', 'p2')
GAME_FRAMES = 8 * 60 * 60  # the 8-minute timer, from GO
_MSL_NAME = {'DREAMLAND': 'DREAM_LAND_N64'}
_MSL_STAGE = {name: getattr(msl.Stage, _MSL_NAME.get(name, name)) for name in STAGES}
# a stage's place in STAGES -> the index the model embeds
STAGE_EMBED = np.array([MELEE_STAGE_ID_TO_INDEX[melee.Stage[name].value] for name in STAGES])


# action id -> index the model embeds; ids libmelee does not know become UNKNOWN_ANIMATION
_UNKNOWN = MELEE_ACTION_ID_TO_INDEX[melee.Action.UNKNOWN_ANIMATION.value]
ACTION_INDEX = np.full(1 << 16, _UNKNOWN, dtype=np.int64)
for _id, _index in MELEE_ACTION_ID_TO_INDEX.items():
    ACTION_INDEX[_id] = _index
CHARACTER_INDEX = np.zeros(256, dtype=np.int64)
for _id, _index in MELEE_CHARACTER_ID_TO_INDEX.items():
    CHARACTER_INDEX[_id] = _index
# libmelee counts every action's frames from 1: for the actions Melee counts from 0 (its
# actiondata.csv, per character) it adds 1 to the game's counter, so we do too
ZERO_INDEXED = np.zeros((256, 1 << 16), dtype=np.bool_)
with open(Path(melee.__file__).parent / 'actiondata.csv') as _f:
    for _line in csv.DictReader(_f):
        if _line['zeroindex'] == 'True':
            ZERO_INDEXED[int(_line['character']), int(_line['action'])] = True

# the agents' buttons; a full shoulder also clicks L, as eval's send_controller_inputs does
NO_BUTTON = INCLUDED_BUTTONS.index('NO_BUTTON')
_SIM_BUTTON = {'BUTTON_A': 'A', 'BUTTON_B': 'B', 'BUTTON_X': 'X', 'BUTTON_Z': 'Z', 'BUTTON_L': 'L'}
# libmelee's button fields
_FEATURE_BUTTONS = ('a', 'b', 'x', 'y', 'z', 'start', 'l', 'r', 'd_up')


def processed_stick(v: np.ndarray) -> np.ndarray:
    """libmelee's 0..1 stick value for a sent one: raw = round(160 v - 80), reported as raw / 80."""
    raw = np.rint(np.asarray(v, dtype=np.float32) * 160.0 - 80.0)
    return (raw / 80.0) / 2.0 + 0.5


class SimGames:
    """
    `n` dittos of `character` (a code from cast.py, or msl.Character's name) that start over
    when they end; or, given `pairs`, each lane's own characters in port 1 and 2. Every game's
    stage is drawn by `stages` (see stage_weights): Battlefield by default. Port 1 is player 0.
    Inputs for the next frame go in with `act`, `step` plays it; `features` is the frame just
    played in libmelee's fields, with the inputs that made it.
    """

    def __init__(
        self,
        n: int,
        seed: int = 0,
        data_dir: Optional[str] = None,
        ring: int = 64,
        first_seeds: Optional[np.ndarray] = None,
        character: str = 'FOX',
        pairs: Optional[Sequence[Tuple[str, str]]] = None,
        stages: str = 'BATTLEFIELD',
        sdi_cap: int = -1,
    ):
        self.n = n
        # at most this many SDIs per hitlag window for each player (sdi_cap.py); -1: no cap
        self.sdi_caps = [SdiCap(n, sdi_cap) for _ in PLAYERS] if sdi_cap >= 0 else None
        self.sent_main = np.full((2, n, 2), 0.5, np.float32)  # the main stick each player sent last
        self.stage_p = stage_weights(stages)
        self.stage = np.zeros(n, dtype=np.int64)  # each lane's current game: its place in STAGES
        pairs = pairs if pairs is not None else [(character, character)] * n
        assert len(pairs) == n, 'one pair of characters per lane'
        self.pairs = [
            tuple(getattr(msl.Character, cast_character(c).msl) for c in pair) for pair in pairs
        ]
        self.env = msl.EnvBatch(batch_size=n, length=ring, data_dir=data_dir)
        self.rng = np.random.default_rng(seed)
        self._configure(np.arange(n), first_seeds)
        self.env.reset_all()
        self.games = np.zeros(n, dtype=np.int64)  # games started per lane, minus one
        # heads chosen per lane and player: button, main stick, c-stick, shoulder (indices)
        self.applied = np.zeros((2, n, 4), dtype=np.int64)
        self.applied[..., 0] = NO_BUTTON
        self.applied[..., 1:3] = 0  # STICK_CENTERS[0] is neutral
        self.applied[..., 3] = 0
        self.last_terminal: Optional[np.ndarray] = None

    def _configure(self, lanes: np.ndarray, seeds: Optional[np.ndarray] = None) -> None:
        if seeds is None:
            seeds = self.rng.integers(0, 2**31, len(lanes))
        self.stage[lanes] = self.rng.choice(len(STAGES), size=len(lanes), p=self.stage_p)
        configs = [
            msl.MatchConfig(
                stage=_MSL_STAGE[STAGES[self.stage[lane]]],
                players=tuple(msl.PlayerConfig(c) for c in self.pairs[lane]),
                seed=int(s),
                stocks=4,
                max_frame=GAME_FRAMES,
            )
            for lane, s in zip(lanes, seeds)
        ]
        self.env.configure_matches(configs, env_ids=lanes)

    def act(self, player: int, heads: np.ndarray) -> None:
        """Inputs of `player` (0 or 1) for the next frame: (n, 4) head indices as in `applied`."""
        self.applied[player] = heads
        p = self.env.current_action_frame['players'][:, player]
        button = heads[:, 0]
        main = STICK_CENTERS[heads[:, 1]].astype(np.float32)
        if self.sdi_caps is not None:
            s = self.env.current_frame['slots'][:, player]
            axes = stick_axes(main)
            hold = self.sdi_caps[player].filter(axes, s['action_id'], s['hitlag'])
            main[hold] = self.sent_main[player, hold]
        self.sent_main[player] = main
        c = STICK_CENTERS[heads[:, 2]]
        # in Dolphin, the analog trigger never reaches the game through the pipes: a light press
        # does nothing, a full one only by the L click eval adds (send_controller_inputs)
        shoulder = np.where(SHOULDER_CENTERS[heads[:, 3]] >= 1.0, 1.0, 0.0)
        p['main_stick_x'] = main[:, 0]
        p['main_stick_y'] = main[:, 1]
        p['c_stick_x'] = c[:, 0]
        p['c_stick_y'] = c[:, 1]
        p['shoulder'] = shoulder
        for name in ('A', 'B', 'X', 'Y', 'Z', 'L', 'R', 'D_UP'):
            p['buttons'][name] = False
        for b, name in _SIM_BUTTON.items():
            p['buttons'][name] = button == INCLUDED_BUTTONS.index(b)
        p['buttons']['L'] |= shoulder >= 1.0
        # a click reads as a full analog press in Dolphin's replays too
        p['shoulder'] = np.where(p['buttons']['L'], 1.0, 0.0)

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Plays a frame. Returns which lanes start a new game with it (their inputs were ignored
        and they show the new game's first frame) and the terminal records.
        """
        if self.last_terminal is not None:
            ending = np.flatnonzero(self.last_terminal['done'])
            if len(ending):
                self._configure(ending)  # a fresh seed for the next game
        fresh, terminal = self.env.step_and_reset()
        terminal = terminal.copy()
        self.last_terminal = terminal
        if fresh.any():
            self.games[fresh] += 1
            if self.sdi_caps is not None:
                for cap in self.sdi_caps:
                    cap.reset(fresh)
            self.sent_main[:, fresh] = 0.5
            self.applied[:, fresh, 0] = NO_BUTTON
            self.applied[:, fresh, 1:] = 0
        return fresh, terminal

    def features(self) -> TensorDict:
        """Every lane's current frame in the fields of `extract_eval_gamestate_as_tensordict`."""
        out = self.feature_arrays()
        return TensorDict({k: torch.from_numpy(v) for k, v in out.items()}, batch_size=(self.n,))

    def feature_arrays(self) -> Dict[str, np.ndarray]:
        """`features` as numpy arrays."""
        frame = self.env.current_frame
        out: Dict[str, np.ndarray] = {
            'frame': frame['frame_id'].astype(np.int64),
            'stage': STAGE_EMBED[self.stage],
        }
        for i, p in enumerate(PLAYERS):
            s = frame['slots'][:, i]
            out[f'{p}_character'] = CHARACTER_INDEX[s['char_id']]
            out[f'{p}_stock'] = s['stocks'].astype(np.int64)
            out[f'{p}_facing'] = s['facing'].astype(np.int64)
            out[f'{p}_invulnerable'] = (s['hurtbox_state'] != 0).astype(np.int64)
            out[f'{p}_position_x'] = s['pos_x'].astype(np.float32)
            out[f'{p}_position_y'] = s['pos_y'].astype(np.float32)
            out[f'{p}_percent'] = np.trunc(s['percent']).astype(np.int64)
            out[f'{p}_shield_strength'] = s['shield_hp'].astype(np.float32)
            out[f'{p}_jumps_left'] = s['jumps_left'].astype(np.int64)
            out[f'{p}_action'] = ACTION_INDEX[s['action_id']]
            out[f'{p}_action_frame'] = (
                s['action_frame'].astype(np.int16).astype(np.int64)
                + (ZERO_INDEXED[s['char_id'], s['action_id']])
            )
            out[f'{p}_invulnerability_left'] = np.zeros(self.n, dtype=np.int64)
            out[f'{p}_hitlag_left'] = s['hitlag'].astype(np.int64)
            out[f'{p}_hitstun_left'] = s['hitstun'].astype(np.int16).astype(np.int64)
            out[f'{p}_on_ground'] = s['on_ground'].astype(np.int64)
            for k in (
                'speed_air_x_self',
                'speed_y_self',
                'speed_x_attack',
                'speed_y_attack',
                'speed_ground_x_self',
            ):
                out[f'{p}_{k}'] = s[k].astype(np.float32)
            out.update(self._controller(i, p))
        return out

    def _controller(self, player: int, p: str) -> Dict[str, np.ndarray]:
        """The inputs that made this frame as libmelee reports them: the chosen button, and L too
        with a full shoulder."""
        heads = self.applied[player]
        button, shoulder = heads[:, 0], heads[:, 3]
        out: Dict[str, np.ndarray] = {
            f'{p}_button_{b}': np.zeros(self.n, dtype=np.int64) for b in _FEATURE_BUTTONS
        }
        for b, field in (
            ('BUTTON_A', 'a'),
            ('BUTTON_B', 'b'),
            ('BUTTON_X', 'x'),
            ('BUTTON_Z', 'z'),
            ('BUTTON_L', 'l'),
        ):
            out[f'{p}_button_{field}'] = (button == INCLUDED_BUTTONS.index(b)).astype(np.int64)
        out[f'{p}_button_l'] |= (SHOULDER_CENTERS[shoulder] >= 1.0).astype(np.int64)
        main = STICK_CENTERS[heads[:, 1]]
        c = STICK_CENTERS[heads[:, 2]]
        out[f'{p}_main_stick_x'] = processed_stick(main[:, 0])
        out[f'{p}_main_stick_y'] = processed_stick(main[:, 1])
        out[f'{p}_c_stick_x'] = processed_stick(c[:, 0])
        out[f'{p}_c_stick_y'] = processed_stick(c[:, 1])
        trigger = (
            self.env.current_frame['slots'][:, player]['ground_id'].astype(np.float32) / 10000.0
        )
        out[f'{p}_l_shoulder'] = trigger
        out[f'{p}_r_shoulder'] = trigger
        return out

    def info(self) -> torch.Tensor:
        """(n, 4): stocks and percents of port 1 and 2, as selfplay's INFO."""
        return torch.from_numpy(self.info_array())

    def info_array(self) -> np.ndarray:
        s = self.env.current_frame['slots']
        return np.stack(
            [
                s[:, 0]['stocks'],
                np.trunc(s[:, 0]['percent']),
                s[:, 1]['stocks'],
                np.trunc(s[:, 1]['percent']),
            ],
            axis=1,
        ).astype(np.float32)

    def close(self) -> None:
        self.env.close()


def _shard(
    conn,
    n: int,
    seed: int,
    data_dir: Optional[str],
    character: str,
    pairs: Optional[Sequence[Tuple[str, str]]] = None,
    stages: str = 'BATTLEFIELD',
    sdi_cap: int = -1,
) -> None:
    """A worker of SimShards: steps its own SimGames whenever it is sent the heads to play."""
    sim = SimGames(
        n,
        seed=seed,
        data_dir=data_dir,
        character=character,
        pairs=pairs,
        stages=stages,
        sdi_cap=sdi_cap,
    )
    try:
        conn.send((sim.feature_arrays(), sim.info_array(), np.zeros(n, dtype=np.bool_)))
        while True:
            heads = conn.recv()
            if heads is None:
                break
            sim.act(0, heads[0])
            sim.act(1, heads[1])
            fresh, _ = sim.step()
            conn.send((sim.feature_arrays(), sim.info_array(), fresh))
    finally:
        sim.close()


class SimShards:
    """
    SimGames split over `shards` worker processes, which step their games at the same time; as
    SimGames to SimEnv. One process steps about 30,000 frames a second.
    """

    def __init__(
        self,
        n: int,
        shards: int,
        seed: int = 0,
        data_dir: Optional[str] = None,
        character: str = 'FOX',
        pairs: Optional[Sequence[Tuple[str, str]]] = None,
        stages: str = 'BATTLEFIELD',
        sdi_cap: int = -1,
    ) -> None:
        import multiprocessing as mp

        self.n = n
        sizes = [n // shards + (i < n % shards) for i in range(shards)]
        self.bounds = np.cumsum([0, *sizes])
        ctx = mp.get_context('spawn')  # no CUDA or torch state in the workers
        self.conns, self.procs = [], []
        for i, m in enumerate(sizes):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_shard,
                args=(
                    child,
                    m,
                    seed * 1000 + i,
                    data_dir,
                    character,
                    None if pairs is None else list(pairs[self.bounds[i] : self.bounds[i + 1]]),
                    stages,
                    sdi_cap,
                ),
                daemon=True,
            )
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)
        self.heads = np.zeros((2, n, 4), dtype=np.int64)
        self._receive()

    def _receive(self) -> None:
        replies = [c.recv() for c in self.conns]
        self._features = {k: np.concatenate([r[0][k] for r in replies]) for k in replies[0][0]}
        self._info = np.concatenate([r[1] for r in replies])
        self._fresh = np.concatenate([r[2] for r in replies])

    def act(self, player: int, heads: np.ndarray) -> None:
        self.heads[player] = heads

    def step(self) -> Tuple[np.ndarray, None]:
        for c, lo, hi in zip(self.conns, self.bounds[:-1], self.bounds[1:]):
            c.send(self.heads[:, lo:hi].copy())
        self._receive()
        return self._fresh, None

    def features(self) -> TensorDict:
        return TensorDict(
            {k: torch.from_numpy(v) for k, v in self._features.items()}, batch_size=(self.n,)
        )

    def info(self) -> torch.Tensor:
        return torch.from_numpy(self._info)

    def close(self) -> None:
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(timeout=10)


def one_button(td: TensorDict) -> TensorDict:
    """
    `td` without the L click of a full shoulder where another button is held. Eval preprocesses
    a frame on its own, so the model sees the leftmost button held (a, b, x/y, z, l/r) and the
    click changes nothing; but preprocessing treats a batch as a sequence when it picks a button,
    and with one button held per lane at most, each lane gets the one eval would.
    """
    td = td.clone()
    for p in PLAYERS:
        other = sum(td[f'{p}_button_{b}'] for b in ('a', 'b', 'x', 'y', 'z')) > 0
        td[f'{p}_button_l'] = td[f'{p}_button_l'] * (~other).long()
    return td


class SimEnv:
    """
    SimGames as fax.rl.selfplay's Games: game w's port 1 is row w, port 2 row n + w, each
    preprocessed by its model's preprocessor. `preprocessors[m]` is model m's, `seats[w]` the
    models in game w.
    """

    def __init__(
        self,
        sim: 'SimGames | SimShards',
        preprocessors: Sequence[Preprocessor],
        seats: Sequence[Tuple[int, int]],
    ) -> None:
        self.sim = sim
        n = sim.n
        assert len(seats) == n
        # models that preprocess alike share the work (the learner and the agent it started from):
        # alike by the input preset's name and the stats' text, since == fails on both (the
        # config holds functions made per call, and some stats are NaN)
        self.unique: List[Preprocessor] = []
        keys: List[Tuple[str, str]] = []
        of_model = []
        for pre in preprocessors:
            key = (pre.cfg.model.inputs, repr(sorted(pre.stats.items())))
            if key not in keys:
                keys.append(key)
                self.unique.append(pre)
            of_model.append(keys.index(key))
        self.row_pre = torch.tensor([of_model[seats[r % n][r // n]] for r in range(2 * n)])
        self.fresh = torch.zeros(n, dtype=torch.bool)

    def frame(self, timeout: float) -> Optional[Tuple[TensorDict, torch.Tensor, torch.Tensor]]:
        td = one_button(self.sim.features())
        inputs: Optional[TensorDict] = None
        for k, pre in enumerate(self.unique):
            x = torch.cat([pre.preprocess_inputs(td, 'p1'), pre.preprocess_inputs(td, 'p2')])
            if inputs is None:
                inputs = x
            else:
                assert x['gamestate'].shape == inputs['gamestate'].shape, 'inputs differ in width'
                inputs[self.row_pre == k] = x[self.row_pre == k]
        assert inputs is not None
        return inputs, self.sim.info(), self.fresh

    def send(self, out: TensorDict, rows: torch.Tensor) -> None:
        n = self.sim.n
        chosen = torch.stack(
            [out[h].argmax(-1) for h in ('buttons', 'main_stick', 'c_stick', 'shoulder')], dim=-1
        )
        heads = np.empty((2 * n, 4), dtype=np.int64)
        heads[rows.cpu().numpy()] = chosen.cpu().numpy()
        self.sim.act(0, heads[:n])
        self.sim.act(1, heads[n:])
        fresh, _ = self.sim.step()
        self.fresh = torch.from_numpy(fresh.astype(np.bool_))
