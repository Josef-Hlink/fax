"""
Games in melee-sim-light (https://github.com/kyhavlov/melee-sim-light), a C simulator of Melee
built from the decompilation: many Fox dittos on Battlefield in one batch, each frame turned into
the fields eval reads from libmelee (`extract_eval_gamestate_as_tensordict`), so an agent sees what
it would see in Dolphin and its preprocessor works unchanged.

Checked against Dolphin (vladfi1's exi-ai build, what eval plays on):
- Fed the recorded inputs of our own agent-vs-agent replays, the simulator reproduces positions,
  stocks and percents exactly until the game's random numbers part ways: Dolphin also draws them
  for visual effects, which the simulator does not run, so from then on a game takes another
  but equally real course (a different tumble animation, for example).
- Dolphin's pipes and the simulator map a stick value v to the same raw value, round(160 v - 80),
  so the processed stick the game reports is raw / 80 for every value the agents use. (Eval also
  clicks L for a full shoulder.)
libmelee's hitstun_left is a raw state variable in every action, hitstun only while in hitstun
(elsewhere timers of Fox's specials, up to a few hundred, which the agents use). Upstream reports
it only in hitstun. libmelee's shoulders are the trigger after Melee processed it: 0.35 while Z
is held, and kept at its last value through hitlag, which upstream does not report. So fax needs
a build that reports both as Slippi records them: branch fax-raw-misc of the simulator, marked
by melee_sim.FAX_RAW_MISC and FAX_TRIGGER (the trigger in place of ground_id, in 1/10000ths).
One field can still differ from libmelee's:
- action_frame: the simulator floors the frame counter, libmelee truncates it; they differ only
  for negative fractions. (libmelee's +1 for actions Melee counts from 0 is done here too.)
"""

import csv
from pathlib import Path
from typing import Dict, Optional, Tuple

import melee
import melee_sim as msl
import numpy as np
import torch
from tensordict import TensorDict

from fax.utils.constants import (
    INCLUDED_BUTTONS,
    MELEE_ACTION_ID_TO_INDEX,
    MELEE_CHARACTER_ID_TO_INDEX,
    MELEE_STAGE_ID_TO_INDEX,
    SHOULDER_CENTERS,
    STICK_CENTERS,
)

if not (getattr(msl, 'FAX_RAW_MISC', False) and getattr(msl, 'FAX_TRIGGER', False)):
    raise ImportError(
        'fax needs the build of melee_sim that reports the raw state variable and the processed '
        'trigger (branch fax-raw-misc), see the docstring of fax/rl/sim.py'
    )

PLAYERS = ('p1', 'p2')
STAGE_INDEX = MELEE_STAGE_ID_TO_INDEX[melee.Stage.BATTLEFIELD.value]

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
    `n` Fox dittos on Battlefield that start over when they end. Port 1 is player 0. Inputs for
    the next frame go in with `act`, `step` plays it; `features` is the frame just played in
    libmelee's fields, with the inputs that made it.
    """

    def __init__(
        self,
        n: int,
        seed: int = 0,
        data_dir: Optional[str] = None,
        ring: int = 64,
        first_seeds: Optional[np.ndarray] = None,
    ):
        self.n = n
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
        players = (msl.PlayerConfig(msl.Character.FOX), msl.PlayerConfig(msl.Character.FOX))
        configs = [
            msl.MatchConfig(
                stage=msl.Stage.BATTLEFIELD,
                players=players,
                seed=int(s),
                stocks=4,
            )
            for s in seeds
        ]
        self.env.configure_matches(configs, env_ids=lanes)

    def act(self, player: int, heads: np.ndarray) -> None:
        """Inputs of `player` (0 or 1) for the next frame: (n, 4) head indices as in `applied`."""
        self.applied[player] = heads
        p = self.env.current_action_frame['players'][:, player]
        button = heads[:, 0]
        main = STICK_CENTERS[heads[:, 1]]
        c = STICK_CENTERS[heads[:, 2]]
        shoulder = SHOULDER_CENTERS[heads[:, 3]]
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
            self.applied[:, fresh, 0] = NO_BUTTON
            self.applied[:, fresh, 1:] = 0
        return fresh, terminal

    def features(self) -> TensorDict:
        """Every lane's current frame in the fields of `extract_eval_gamestate_as_tensordict`."""
        frame = self.env.current_frame
        out: Dict[str, np.ndarray] = {
            'frame': frame['frame_id'].astype(np.int64),
            'stage': np.full(self.n, STAGE_INDEX, dtype=np.int64),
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
        return TensorDict({k: torch.from_numpy(v) for k, v in out.items()}, batch_size=(self.n,))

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
        s = self.env.current_frame['slots']
        return torch.from_numpy(
            np.stack(
                [
                    s[:, 0]['stocks'],
                    np.trunc(s[:, 0]['percent']),
                    s[:, 1]['stocks'],
                    np.trunc(s[:, 1]['percent']),
                ],
                axis=1,
            ).astype(np.float32)
        )

    def close(self) -> None:
        self.env.close()
