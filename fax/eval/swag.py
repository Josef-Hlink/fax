#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
The few seconds of a set of replays that make a player look dangerous, cut into one short silent
loop: kill confirms, reads and fast strings, two seconds at most each, back to back.

highlights.py finds long combos and frames them with time to breathe; this looks for a handful
of patterns and cuts tight around them:

- a string: the victim hit again and again, each hit within STRING_GAP frames of the last
- a kill confirm: a string whose last hit takes the stock (the victim dies soon after it)
- a read: the first hit lands while the victim is committed to a special (a side-B above all),
  an aerial, a smash or its landing lag
- a shine into a finisher: Fox's or Falco's down-B, then within SHINE_LINK frames an up smash or
  an aerial that kills

Each moment is scored on those and on its speed (hits per second), a low-percent kill and an
offstage finish, and its clip runs from LEAD_IN frames before the first hit to a few frames
after the death (or the last hit), never more than MAX_CLIP frames: a longer string loses its
first hits, not its end. The best go into the loop, at most PER_GAME from a game, and kinds
alternate. The agent is the player in the port named by the replays' directory
(<p1>-v-<p2>, as eval writes them), or --port.

    python fax/eval/swag.py data/replays-ava/i10000 --agent i10000 --out data/logs/swag.json
    python fax/eval/swag.py data/replays-ava/i10000 --agent i10000 --loop /tmp/scratch/loop.mp4 \\
        --iso data/<the ISO> --top 10
"""

import argparse
import json
import os
import signal
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import attr
import numpy as np
from loguru import logger

from fax.eval.highlights import (
    MOVE_NAMES,
    SPECIAL_NAMES,
    STAGE_EDGE,
    _offstage,
    _player_arrays,
    read_game,
)
from fax.eval.montage import (
    DOLPHIN_INI,
    DUMP_EXTRA_FRAMES,
    FIRST_FRAME,
    FPS,
    GFX_INI,
    dumped_frames,
    wait_until_written,
    xvfb_command,
)

STRING_GAP = 40  # frames between two hits of one string
MULTI_HIT = 15  # percent going up again within this many frames, by the same move, is one hit
KILL_AFTER = 110  # a death this soon after the last hit is that hit's doing
SHINE_LINK = 30  # frames from a shine to the finisher it leads into
LEAD_IN = 18  # frames shown before the first hit
TAIL = 8  # and after the death or the last hit
MAX_CLIP = 120
MIN_CLIP = 45
PER_GAME = 2
SAME_END, SAME_KIND = 0.75, 0.9  # what a pick is worth for each before it alike
DOWN_B, UP_SMASH = 21, 11
FINISHERS = {UP_SMASH, 10, 12, 14, 15, 16, 17}  # smashes and aerials
LASER, PUMMEL = 18, 52
DULL = {LASER, PUMMEL}  # Fox's and Falco's neutral B and a pummel make no string look good
SHINERS = {'FX', 'FL'}
SHINER_IDS = {1, 22}  # their internal IDs
# a victim in these states has committed to something: aerials, smashes, their landing lag
COMMITTED = [(0x3A, 0x45), (0x46, 0x4A)]
FIRST_OWN_STATE = 341  # specials and the like, per character, from here on
SIDE_B = {'FX': (347, 352), 'FL': (347, 352)}  # illusion / phantasm, as in the decomp


@attr.s(auto_attribs=True)
class Moment:
    file: str
    attacker: int
    start_frame: int
    end_frame: int
    score: float
    kind: str
    hits: int
    seconds: float
    kill: bool
    moves: List[str]
    text: str = ''


def _code(internal: int) -> str:
    from fax.utils.cast import CAST

    for c in CAST:
        if c.internal == internal:
            return c.code
    return '?'


def _hits(victim: Dict[str, np.ndarray], attacker: Dict[str, np.ndarray]) -> List[int]:
    """Frames the victim's percent went up, a multi-hit move counted once."""
    up = np.flatnonzero(np.diff(victim['percent']) > 0) + 1
    out: List[int] = []
    for f in up:
        move = attacker['last_attack'][f]
        if move < 2 or (move in DULL and int(attacker['character'][f]) in SHINER_IDS):
            continue  # 0 and 1 are no attack: a fall, the ledge
        if out and f - out[-1] < MULTI_HIT and move == attacker['last_attack'][out[-1]]:
            continue
        out.append(int(f))
    return out


def _move(attacker: Dict[str, np.ndarray], frame: int) -> str:
    a = int(attacker['last_attack'][frame])
    specials = SPECIAL_NAMES.get(int(attacker['character'][frame]), {})
    return specials.get(a) or MOVE_NAMES.get(a, f'move {a}')


def find_moments(file: Path, port: int) -> List[Moment]:
    """Every scored moment of the player in `port` in one replay."""
    game = read_game(file)
    if game is None:
        return []
    players = [_player_arrays(p) for p in game.frames.ports]
    attacker, victim = players[port], players[1 - port]
    code = _code(int(attacker['character'][0]))
    vcode = _code(int(victim['character'][0]))
    edge = STAGE_EDGE.get(int(game.start.stage), 68.4)
    n = len(victim['percent'])
    deaths = np.flatnonzero(np.diff(victim['stocks']) < 0) + 1
    own_deaths = np.flatnonzero(np.diff(attacker['stocks']) < 0) + 1
    offstage = _offstage(victim, edge)
    hits = _hits(victim, attacker)

    # strings: hits within STRING_GAP of each other, never across a stock
    strings: List[List[int]] = []
    for f in hits:
        if (
            strings
            and f - strings[-1][-1] <= STRING_GAP
            and not ((deaths > strings[-1][-1]) & (deaths <= f)).any()
        ):
            strings[-1].append(f)
        else:
            strings.append([f])

    moments: List[Moment] = []
    for s in strings:
        last = s[-1]
        after = deaths[(deaths > last) & (deaths <= last + KILL_AFTER)]
        kill = len(after) > 0
        finish = int(after[0]) if kill else last
        # the clip: up to MAX_CLIP frames back from the end; a longer string loses its first hits
        end = min(finish + TAIL, n - 1)
        start = max(s[0] - LEAD_IN, end - MAX_CLIP, 0)
        s = [f for f in s if f >= start + LEAD_IN // 2]
        if not s:
            continue
        first = s[0]
        if end - start < MIN_CLIP:
            start = max(0, end - MIN_CLIP)
        if ((own_deaths >= start) & (own_deaths <= end)).any():
            continue  # it lost a stock in the clip: not the look we want
        k = len(s)
        dur = max((last - first) / FPS, 0.25)
        moves = [_move(attacker, f) for f in s]
        score, tags = 0.0, []
        if k >= 2:
            score += 2.0 * (k - 1) ** 1.3
            score += 4.0 * min(1.0, (k - 1) / dur / 6.0)  # up to 6 hits a second
        if k >= 3:
            tags.append(f'{k} hits in {dur:.1f} s')
        if kill:
            score += 6.0
            pct = float(victim['percent'][last])
            score += 4.0 * float(np.clip((120 - pct) / 80, 0, 1))
            if k >= 2:
                score += 4.0
                tags.append('kill confirm')
            if offstage[last]:
                score += 2.0
        # a read: the first hit lands on a committed victim
        vstate = int(victim['state'][first - 1]) if first else 0
        side = SIDE_B.get(vcode)
        if side and side[0] <= vstate <= side[1]:
            score += 7.0
            tags.append('side-B read')
        elif vstate >= FIRST_OWN_STATE:
            score += 4.0
            tags.append('special punished')
        elif any(lo <= vstate <= hi for lo, hi in COMMITTED):
            score += 2.5
            tags.append('whiff punish')
        # a shine into a finisher
        if code in SHINERS:
            for a, b in zip(s, s[1:]):
                if (
                    attacker['last_attack'][a] == DOWN_B
                    and b - a <= SHINE_LINK
                    and attacker['last_attack'][b] in FINISHERS
                ):
                    score += 6.0 if (kill and b == last) else 3.0
                    tags.append(f'shine into {_move(attacker, b)}')
                    break
            score += 0.8 * sum(attacker['last_attack'][f] == DOWN_B for f in s)
        if score < 6.0:
            continue
        kind = (
            'kill'
            if kill
            else ('read' if any('read' in t or 'punish' in t for t in tags) else 'string')
        )
        text = ', '.join(tags) or ' then '.join(moves)
        moments.append(
            Moment(str(file.absolute()), port, start, end, score, kind, k, dur, kill, moves, text)
        )
    return moments


def port_of(file: Path, agent: str) -> Optional[int]:
    """
    The agent's port from the directory a replay is under: <p1>-v-<p2> with the agent's name,
    or a name ending in -p1 or -p2, the agent's port (as eval rounds with the agent in both
    ports write them).
    """
    for part in reversed(file.parts):
        if part.endswith(('-p1', '-p2')):
            return int(part[-1]) - 1
        if '-v-' in part:
            p1, p2 = part.split('-v-', 1)
            if p1 == agent:
                return 0
            if p2 == agent:
                return 1
    return None


def pick(moments: List[Moment], top: int) -> List[Moment]:
    """
    The best, at most PER_GAME a game, each pick worth less for every one before it with the
    same finishing move (and less again with the same kind); kinds then alternate in order.
    """
    left = sorted(moments, key=lambda m: -m.score)
    chosen: List[Moment] = []
    per: Dict[str, int] = {}

    def worth(m: Moment) -> float:
        same_end = sum(c.moves[-1] == m.moves[-1] for c in chosen)
        same_kind = sum(c.kind == m.kind for c in chosen)
        return m.score * SAME_END**same_end * SAME_KIND**same_kind

    while left and len(chosen) < top:
        left = [m for m in left if per.get(m.file, 0) < PER_GAME]
        if not left:
            break
        best = max(left[:200], key=worth)
        chosen.append(best)
        left.remove(best)
        per[best.file] = per.get(best.file, 0) + 1
    out: List[Moment] = []
    while chosen:
        prev = out[-1].kind if out else None
        nxt = next((m for m in chosen if m.kind != prev), chosen[0])
        out.append(nxt)
        chosen.remove(nxt)
    return out


def render(m: Moment, out: Path, playback: Path, iso: Path, height: int) -> bool:
    """One moment to a silent mp4, the game's 4:3 picture only."""
    with tempfile.TemporaryDirectory(prefix='fax-swag-') as tmp_name:
        tmp = Path(tmp_name)
        (tmp / 'user' / 'Config').mkdir(parents=True)
        (tmp / 'user' / 'Config' / 'Dolphin.ini').write_text(DOLPHIN_INI)
        (tmp / 'user' / 'Config' / 'GFX.ini').write_text(GFX_INI)
        comm = {
            'mode': 'queue',
            'replay': '',
            'isRealTimeMode': False,
            'outputOverlayFiles': False,
            'commandId': out.stem,
            'queue': [
                {
                    'path': m.file,
                    'startFrame': m.start_frame + FIRST_FRAME,
                    'endFrame': m.end_frame + DUMP_EXTRA_FRAMES + FIRST_FRAME,
                }
            ],
        }
        (tmp / 'comm.json').write_text(json.dumps(comm))
        command = [
            *xvfb_command(),
            '-a',
            '-s',
            '-screen 0 1280x1024x24',
            playback.as_posix(),
            '-i',
            (tmp / 'comm.json').as_posix(),
            '-b',
            '-e',
            iso.as_posix(),
            '-u',
            (tmp / 'user').as_posix(),
            '--cout',
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        video = tmp / 'user' / 'Dump' / 'Frames' / 'framedump0.avi'
        try:
            assert process.stdout is not None
            for line in process.stdout:
                if '[NO_GAME]' in line:
                    break
            wait_until_written(video)
        finally:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()
        frames = m.end_frame - m.start_frame
        if not video.exists() or dumped_frames(video) < frames:
            logger.warning(f'too few frames dumped for {out.name}')
            return False
        width = height * 4 // 3
        result = subprocess.run(
            [
                'ffmpeg', '-v', 'error', '-y', '-i', video.as_posix(),
                '-vf', f'scale={width}:{height},setsar=1', '-frames:v', str(frames),
                '-an', '-r', str(FPS), '-c:v', 'libx264', '-crf', '14', '-preset', 'fast',
                '-pix_fmt', 'yuv420p', out.as_posix(),
            ],
            capture_output=True,
            text=True,
        )  # fmt: skip
        if not out.exists():
            logger.warning(f'ffmpeg failed for {out.name}: {result.stderr[:400]}')
            return False
    return True


def loop(clips: List[Path], out: Path, crf: int) -> None:
    """The clips back to back as one silent, web-ready loop, and a poster frame next to it."""
    with tempfile.TemporaryDirectory(prefix='fax-swag-') as tmp:
        listing = Path(tmp) / 'list.txt'
        listing.write_text(''.join(f"file '{c.as_posix()}'\n" for c in clips))
        subprocess.run(
            [
                'ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0',
                '-i', listing.as_posix(),
                '-an', '-c:v', 'libx264', '-crf', str(crf), '-preset', 'slow', '-g', '30',
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out.as_posix(),
            ],
            check=True,
        )  # fmt: skip
    subprocess.run(
        ['ffmpeg', '-v', 'error', '-y', '-ss', '0.4', '-i', out.as_posix(), '-frames:v', '1',
         '-q:v', '3', out.with_suffix('.jpg').as_posix()],
        check=True,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        'replays', type=Path, nargs='+', help='Directories of replays (searched recursively).'
    )
    parser.add_argument(
        '--agent', default='', help="The agent's name in <p1>-v-<p2> directories, if they are."
    )
    parser.add_argument('--port', type=int, choices=(0, 1), help='Or its port in every replay.')
    parser.add_argument('--out', type=Path, help='Write the picked moments here (JSON).')
    parser.add_argument('--top', type=int, default=10)
    parser.add_argument('--loop', type=Path, help='Render the picked moments to this mp4.')
    parser.add_argument('--iso', type=Path, help='The Melee ISO, to render.')
    parser.add_argument(
        '--playback',
        type=Path,
        default=Path.home() / '.config/Slippi Launcher/playback/Slippi_Playback-x86_64.AppImage',
    )
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--crf', type=int, default=27)
    parser.add_argument('--n-workers', type=int, default=4)
    args = parser.parse_args()

    files = sorted({f for d in args.replays for f in d.rglob('*.slp')})
    jobs = []
    for f in files:
        port = args.port if args.port is not None else port_of(f, args.agent)
        if port is not None:
            jobs.append((f, port))
    logger.info(f'{len(jobs)} of {len(files)} replays have the agent')
    moments: List[Moment] = []
    with ProcessPoolExecutor(args.n_workers) as pool:
        for found in pool.map(find_moments, *zip(*jobs)):
            moments += found
    picked = pick(moments, args.top)
    kinds = {k: sum(m.kind == k for m in moments) for k in ('kill', 'read', 'string')}
    logger.info(f'{len(moments)} moments ({kinds}); picked {len(picked)}:')
    for m in picked:
        logger.info(
            f'  {m.score:5.1f} {m.kind:6} {(m.end_frame - m.start_frame) / FPS:.1f} s  {m.text}  '
            f'[{" then ".join(m.moves)}]  {Path(m.file).name}@{m.start_frame}'
        )
    if args.out:
        args.out.write_text(json.dumps([attr.asdict(m) for m in picked], indent=1))
    if args.loop:
        assert args.iso, 'rendering needs --iso'
        clip_dir = args.loop.with_suffix('')
        clip_dir.mkdir(parents=True, exist_ok=True)
        outs = [clip_dir / f'{i:02d}.mp4' for i in range(len(picked))]
        with ThreadPoolExecutor(args.n_workers) as pool:
            ok = list(
                pool.map(
                    lambda mo: render(mo[0], mo[1], args.playback, args.iso, args.height),
                    zip(picked, outs),
                )
            )
        clips = [o for o, good in zip(outs, ok) if good]
        loop(clips, args.loop, args.crf)
        seconds = sum((m.end_frame - m.start_frame) for m, good in zip(picked, ok) if good) / FPS
        logger.info(
            f'{args.loop}: {len(clips)} clips, {seconds:.1f} s, '
            f'{args.loop.stat().st_size // 1024} KiB'
        )


if __name__ == '__main__':
    main()
