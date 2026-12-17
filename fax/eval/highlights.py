#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Find the moments worth watching in a directory of replays: combos, zero-to-deaths, gimps,
edgeguards, quick kills and self-destructs. Writes them to a JSON file, best first, with the
frames to cut, for a montage or just to know where to look.

A combo is counted much as slippi-js counts a conversion: it starts with a hit or a grab and
goes on for as long as the victim keeps getting hit before having been back in control for 45
frames. Back in control means free to act (not in hitstun or tumble, grabbed, down, teching or
dying) and safe: on the stage or holding the ledge, not drifting offstage, where a hit can
still send one to the blast zone, so a gimp counts as a kill. A stock lost by either player
ends a combo, so one never runs into the next stock, and so does an opening for the victim (a
hit that puts the attacker in hitstun). A clip runs from a little before the combo's first hit
to a little after its end: the victim back in control, or the kill.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import attr
import numpy as np
from loguru import logger
from peppi_py import read_slippi

from fax.utils.cast import BY_CODE

COMBO_RESET_FRAMES = 45
PRE_ROLL_FRAMES = 90  # how much of a clip comes before the first hit
CONTROL_TAIL_FRAMES = 40  # how much comes after the victim is back in control: less than 45
KILL_TAIL_FRAMES = 75  # and after a kill, for the blast
QUICK_KILL_FRAMES = 600  # a kill this soon after the victim's respawn is quick
SELF_DESTRUCT_FRAMES = 300  # a death this long after the last hit is nobody's doing
# a combo is worth less for every second it takes past the first few: the same damage dealt
# fast is better to watch, and a montage fits more of them
SLOW_AFTER_SECONDS = 6.0
SLOW_PENALTY = 4.0  # per second
# x of the ledges, by slippi stage id
STAGE_EDGE = {2: 63.35, 3: 87.75, 8: 56.0, 28: 77.27, 31: 68.4, 32: 85.57}
MOVE_NAMES = {
    2: 'jab',
    3: 'jab',
    4: 'jab',
    5: 'rapid jab',
    6: 'dash attack',
    7: 'forward tilt',
    8: 'up tilt',
    9: 'down tilt',
    10: 'forward smash',
    11: 'up smash',
    12: 'down smash',
    13: 'nair',
    14: 'fair',
    15: 'bair',
    16: 'up air',
    17: 'dair',
    18: 'neutral B',
    19: 'side B',
    20: 'up B',
    21: 'down B',
    50: 'getup attack',
    51: 'getup attack',
    52: 'pummel',
    53: 'forward throw',
    54: 'back throw',
    55: 'up throw',
    56: 'down throw',
    61: 'ledge attack',
    62: 'ledge attack',
}


@attr.s(auto_attribs=True)
class Highlight:
    kind: str  # combo, zero-to-death, gimp, edgeguard, quick kill, self-destruct
    file: str
    attacker: int  # port index (0 or 1) of the player it is a highlight of
    start_frame: int  # index into the replay's frames: where the clip starts
    end_frame: int  # and where it ends
    score: float
    first_hit_frame: int = 0  # where the combo starts
    combo_end_frame: int = 0  # where it ends: the victim back in control, or the stock lost
    earliest_frame: int = 0  # a clip starting before this would show the previous stock's end
    hits: int = 0
    damage: float = 0.0
    start_percent: float = 0.0
    end_percent: float = 0.0
    kill: bool = False
    moves: List[str] = attr.Factory(list)
    text: str = ''
    costumes: List[int] = attr.Factory(list)  # of port 0 and 1, to caption each in its colour
    characters: List[int] = attr.Factory(list)  # of port 0 and 1, by internal ID


@attr.s(auto_attribs=True)
class Combo:
    start: int  # the first hit or grab
    hits: List[int]  # frames the victim's percent went up
    end: int = 0  # the first frame of the victim's last stretch in control, or the stock lost
    kill: bool = False
    fell: bool = False  # the attacker lost a stock, and the victim did not


# the specials by name, per character (internal ID, as replays have it frame by frame)
SPECIAL_NAMES = {
    BY_CODE['FX'].internal: {18: 'laser', 21: 'shine'},
    BY_CODE['FL'].internal: {18: 'laser', 21: 'shine'},
    BY_CODE['CF'].internal: {
        18: 'falcon punch',
        19: 'raptor boost',
        20: 'falcon dive',
        21: 'falcon kick',
    },
    BY_CODE['MT'].internal: {
        18: 'shield breaker',
        19: 'dancing blade',
        20: 'dolphin slash',
        21: 'counter',
    },
}


def _player_arrays(port: Any) -> Dict[str, np.ndarray]:
    post = port.leader.post
    return {
        'percent': np.asarray(post.percent.to_numpy(), dtype=np.float32),
        'stocks': np.asarray(post.stocks.to_numpy(), dtype=np.int32),
        'state': np.asarray(post.state.to_numpy(), dtype=np.int32),
        'age': np.asarray(post.state_age.to_numpy(), dtype=np.float32),
        'x': np.asarray(post.position.x.to_numpy(), dtype=np.float32),
        'y': np.asarray(post.position.y.to_numpy(), dtype=np.float32),
        'last_attack': np.asarray(post.last_attack_landed.to_numpy(), dtype=np.int32),
        'character': np.asarray(post.character.to_numpy(), dtype=np.int32),
    }


def _between(state: np.ndarray, first: int, last: int) -> np.ndarray:
    return (state >= first) & (state <= last)


def _grabbed(state: np.ndarray) -> np.ndarray:
    """
    Held, pummelled or thrown, by a grab or a command grab; not breaking free (CaptureCut,
    CaptureJump).
    """
    return (
        _between(state, 0xDF, 0xE4)
        | _between(state, 0xE7, 0xE8)
        | _between(state, 0xEF, 0xF3)  # thrown
        | _between(state, 0x10A, 0x130)
        | _between(state, 0x147, 0x152)
    )


def _compromised(state: np.ndarray) -> np.ndarray:
    """In hitstun or tumble, grabbed, lying down, teching or dying: not free to act."""
    return (
        _between(state, 0x4B, 0x5B)  # damage
        | (state == 0x26)  # tumble
        | _grabbed(state)
        | _between(state, 0xB7, 0xC6)  # down, jab reset
        | _between(state, 0xC7, 0xCC)  # tech
        | _between(state, 0x00, 0x0A)  # dying
    )


def _offstage(player: Dict[str, np.ndarray], edge: float) -> np.ndarray:
    """Past the ledge or below the stage, and not holding or leaving the ledge."""
    on_ledge = _between(player['state'], 0xFC, 0x107)
    return ((np.abs(player['x']) > edge) | (player['y'] < -5)) & ~on_ledge


def combos(
    attacker: Dict[str, np.ndarray], victim: Dict[str, np.ndarray], edge: float
) -> List[Combo]:
    """
    Every combo of `attacker` on `victim`: every opening, most of them a single hit. Frame by
    frame, as slippi-js does, but with time offstage not counting as being back in control.
    """
    n = len(victim['percent'])
    hit = np.zeros(n, dtype=bool)
    hit[1:] = (np.diff(victim['percent']) > 0) & (np.diff(victim['stocks']) == 0)
    stock_lost = np.zeros(n, dtype=bool)
    stock_lost[1:] = (np.diff(victim['stocks']) < 0) | (np.diff(attacker['stocks']) < 0)
    victim_died = np.zeros(n, dtype=bool)
    victim_died[1:] = np.diff(victim['stocks']) < 0
    attacker_died = np.zeros(n, dtype=bool)
    attacker_died[1:] = np.diff(attacker['stocks']) < 0
    # the victim getting an opening of its own (a hit that puts the attacker in hitstun or a
    # grab, not a laser) is the victim back in control too
    countered = np.zeros(n, dtype=bool)
    countered[1:] = (np.diff(attacker['percent']) > 0) & (np.diff(attacker['stocks']) == 0)
    countered &= _compromised(attacker['state'])
    attacker_grabbed = _grabbed(attacker['state'])
    countered[1:] |= attacker_grabbed[1:] & ~attacker_grabbed[:-1]
    grabbed = _grabbed(victim['state'])
    held = _compromised(victim['state']) | _offstage(victim, edge)

    found: List[Combo] = []
    combo: Optional[Combo] = None
    in_control = 0  # frames the victim has been back in control for
    for f in range(1, n):
        if combo is not None and stock_lost[f]:
            combo.end, combo.kill = f, bool(victim_died[f])
            combo.fell = bool(attacker_died[f]) and not combo.kill
            found.append(combo)
            combo = None
            continue
        if combo is None:
            if hit[f] or (grabbed[f] and not grabbed[f - 1]):
                combo, in_control = Combo(start=f, hits=[]), 0
            else:
                continue
        if hit[f]:
            combo.hits.append(f)
        if countered[f] and not hit[f]:
            combo.end = f
            found.append(combo)
            combo = None
            continue
        in_control = 0 if held[f] else in_control + 1
        if in_control > COMBO_RESET_FRAMES:
            combo.end = f - in_control + 1
            found.append(combo)
            combo = None
    if combo is not None:
        combo.end = n - 1
        found.append(combo)
    return [c for c in found if c.hits]


def move_names(attacker: Dict[str, np.ndarray], hits: List[int]) -> List[str]:
    """
    The moves of a combo. A move that hits several times (a drill, a throw and its lasers, a
    rapid jab) counts once: the attacker is in the same action the whole time.
    """
    moves: List[str] = []
    state, age = attacker['state'], attacker['age']
    names = MOVE_NAMES | SPECIAL_NAMES.get(int(attacker['character'][0]), {})
    for i, f in enumerate(hits):
        if i > 0:
            previous = hits[i - 1]
            same = bool(np.all(state[previous : f + 1] == state[f])) and age[f] >= age[previous]
            if same:
                continue
        moves.append(names.get(int(attacker['last_attack'][f]), 'hit'))
    return moves


def read_game(file: Path) -> Optional[Any]:
    """The replay, or None when it cannot be read or is not a 1 vs 1."""
    try:
        game = read_slippi(file.as_posix())
    except Exception as e:
        logger.debug(f'Skipping {file.name}: {e}')
        return None
    if game.frames is None or len(game.frames.ports) != 2:
        return None
    return game


def find_highlights(file: Path) -> List[Highlight]:
    """All highlights of both players in one replay."""
    game = read_game(file)
    if game is None:
        return []
    file = file.absolute()  # dolphin waits forever for a file it cannot find
    players = [_player_arrays(port) for port in game.frames.ports]
    costumes = [int(p.costume) for p in game.start.players]
    characters = [int(p['character'][0]) for p in players]
    n_frames = len(players[0]['percent'])
    last = n_frames - 1
    edge = STAGE_EDGE.get(int(game.start.stage), 68.4)
    # every stock lost, by either player: no clip reaches back past one
    stock_losses = np.flatnonzero(
        (np.diff(players[0]['stocks']) < 0) | (np.diff(players[1]['stocks']) < 0)
    )
    stock_losses = stock_losses + 1

    def earliest(frame: int) -> int:
        before = stock_losses[stock_losses < frame]
        return int(before[-1]) + 1 if len(before) else 0

    def latest(frame: int) -> int:
        """The last frame before the next stock lost after `frame`."""
        after = stock_losses[stock_losses > frame]
        return int(after[0]) - 1 if len(after) else last

    highlights: List[Highlight] = []
    for a, v in ((0, 1), (1, 0)):
        attacker, victim = players[a], players[v]
        hit_frames = np.flatnonzero(np.diff(victim['percent']) > 0) + 1
        death_frames = np.flatnonzero(np.diff(victim['stocks']) < 0) + 1
        offstage = _offstage(victim, edge)
        spawn_frames = np.concatenate([[0], death_frames])

        for combo in combos(attacker, victim, edge):
            if combo.fell:
                continue  # ending in one's own death is no highlight
            start, last_hit = combo.start, combo.hits[-1]
            start_percent = float(victim['percent'][max(0, combo.hits[0] - 1)])
            end_percent = float(victim['percent'][last_hit])
            damage = end_percent - start_percent
            moves = move_names(attacker, combo.hits)
            n_hits = len(moves)
            since_spawn = start - int(spawn_frames[spawn_frames <= start][-1])
            hit_offstage = bool(offstage[last_hit])
            kill = combo.kill

            kind: Optional[str] = None
            score = damage + 6 * n_hits + (40 if kill else 0)
            if kill and start_percent < 1 and n_hits >= 3:
                kind, score = 'zero-to-death', score + 60
            elif kill and hit_offstage and end_percent < 60:
                kind, score = 'gimp', score + 70 - end_percent
            elif kill and hit_offstage and n_hits >= 2:
                kind, score = 'edgeguard', score + 25
            elif kill and since_spawn < QUICK_KILL_FRAMES and start_percent < 1:
                kind, score = 'quick kill', score + 30
            elif n_hits >= 4 and damage >= 40:
                kind = 'combo'
            elif kill and n_hits >= 3 and damage >= 30:
                kind = 'combo'
            if kind is None:
                continue
            score -= SLOW_PENALTY * max(0.0, (combo.end - start) / 60 - SLOW_AFTER_SECONDS)
            tail = KILL_TAIL_FRAMES if kill else CONTROL_TAIL_FRAMES
            ending = f', kills at {end_percent:.0f}%' if kill else ''
            highlights.append(
                Highlight(
                    kind=kind,
                    file=file.as_posix(),
                    attacker=a,
                    start_frame=max(earliest(start), start - PRE_ROLL_FRAMES),
                    first_hit_frame=start,
                    combo_end_frame=combo.end,
                    earliest_frame=earliest(start),
                    end_frame=min(latest(combo.end), combo.end + tail),
                    score=round(float(score), 1),
                    hits=n_hits,
                    damage=round(damage, 1),
                    start_percent=round(start_percent, 1),
                    end_percent=round(end_percent, 1),
                    kill=kill,
                    moves=moves,
                    text=f'{n_hits} hit{"s" * (n_hits != 1)}, {damage:.0f}%{ending}: '
                    + ', '.join(moves[-6:]),
                    costumes=costumes,
                    characters=characters,
                )
            )

        # deaths that nobody caused, for the blooper reel
        for death in death_frames:
            recent_hits = hit_frames[
                (hit_frames > death - SELF_DESTRUCT_FRAMES) & (hit_frames < death)
            ]
            if len(recent_hits) == 0:
                percent = float(victim['percent'][death - 1])
                highlights.append(
                    Highlight(
                        kind='self-destruct',
                        file=file.as_posix(),
                        attacker=v,
                        start_frame=max(earliest(int(death)), int(death) - 240),
                        first_hit_frame=int(death),
                        combo_end_frame=int(death),
                        earliest_frame=earliest(int(death)),
                        end_frame=min(latest(int(death)), int(death) + KILL_TAIL_FRAMES),
                        score=round(20 + max(0.0, 60 - percent), 1),
                        end_percent=round(percent, 1),
                        text=f'dies untouched at {percent:.0f}%',
                        costumes=costumes,
                        characters=characters,
                    )
                )
    return highlights


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replays', type=Path, help='Directory with .slp files (searched in depth).')
    parser.add_argument('--out', type=Path, default=None, help='JSON file to write to.')
    parser.add_argument('--top', type=int, default=20, help='How many to print per kind.')
    parser.add_argument('--n-workers', type=int, default=8, help='Replays to read at once.')
    args = parser.parse_args()

    found: List[Highlight] = []
    files = sorted(args.replays.glob('**/*.slp'))
    with ProcessPoolExecutor(args.n_workers) as pool:
        for of_file in pool.map(find_highlights, files, chunksize=8):
            found.extend(of_file)
    found.sort(key=lambda h: -h.score)
    logger.info(f'{len(found)} highlights in {len(files)} replays')
    for kind in sorted({h.kind for h in found}):
        of_kind = [h for h in found if h.kind == kind]
        logger.info(f'{kind}: {len(of_kind)}')
        for h in of_kind[: args.top]:
            logger.info(
                f'  {h.score:6.1f}  p{h.attacker + 1}  {Path(h.file).name}  '
                f'frames {h.start_frame}-{h.end_frame}  {h.text}'
            )
    if args.out is not None:
        args.out.write_text(json.dumps([attr.asdict(h) for h in found], indent=1))
