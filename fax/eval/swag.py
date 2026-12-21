#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
The few seconds of a set of replays that make a player look dangerous, cut into one short silent
loop: kill confirms, reads and fast strings, two seconds at most each, back to back.

highlights.py finds long combos and frames them with time to breathe; this looks for a handful
of patterns and cuts tight around them:

- a string: the victim hit again and again, each hit within STRING_GAP frames of the last, or
  within COMBO_GAP while the victim could hardly act (in hitstun, tumble, knocked down, teching,
  grabbed or thrown for all but FREE_FRAMES of it): a throw, a tech chase, a juggle
- a kill confirm: a string whose last hit takes the stock: the victim dies soon after it, free to
  act for at most KILL_FREE frames before (a fall after it got control back is its own doing)
- a read: the first hit lands while the victim is committed to a special (a side-B above all),
  an aerial, a smash or its landing lag
- a shine into a finisher: Fox's or Falco's down-B, then within SHINE_LINK frames an up smash or
  an aerial that kills

Each moment is scored on those, on the damage it does and on its speed (hits per second), a
low-percent kill and an offstage finish, and its clip runs from LEAD_IN frames before the first
hit to a few frames after the death (or the last hit), never more than MAX_CLIP frames: a longer
string loses its first hits, not its end. The best go into the loop, at most PER_GAME from a
game, and kinds alternate. The agent is the player in the port named by the replays' directory
(<p1>-v-<p2>, as eval writes them), or --port.

    python fax/eval/swag.py data/replays-ava/i10000 --agent i10000 --out data/logs/swag.json
    python fax/eval/swag.py data/replays-ava/i10000 --agent i10000 --loop /tmp/scratch/loop.mp4 \\
        --iso data/<the ISO> --top 10

--reel makes a longer review reel instead: clips up to --max-seconds, numbered, each with the
opponent's name and the game's sound (its music off), one or more --music tracks under all of
them, in parts of at most --part-minutes, with a JSON list of what each number is.
"""

import argparse
import json
import os
import re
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
    _compromised,
    _offstage,
    _player_arrays,
    read_game,
)
from fax.eval.montage import (
    DOLPHIN_INI,
    DUMP_EXTRA_FRAMES,
    DUMP_SLACK_FRAMES,
    DUMP_TRIES,
    FIRST_FRAME,
    FPS,
    GFX_INI,
    dumped_frames,
    duration,
    wait_until_written,
    xvfb_command,
)

STRING_GAP = 40  # frames between two hits of one string
COMBO_GAP = 90  # or up to this many, if the victim was free to act for at most
FREE_FRAMES = 20  # this many of them
MULTI_HIT = 15  # percent going up again within this many frames, by the same move, is one hit
KILL_AFTER = (
    300  # a death this soon after the last hit, none between, is its doing (star KOs: ~4 s)
)
KILL_FREE = 40  # frames a victim may act between the last hit and its death, for a kill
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
ZELDA = 19  # internal ID
# action states a hit can come from: attacks (jab to aerials), grabs and throws, specials; for Fox
# and Falco not the blaster, whose shots land long after (a stale last attack would name them)
ATTACKS, THROWS, SPECIALS, BLASTER = range(44, 70), range(212, 233), 341, range(341, 347)
# a victim in these states has committed to something: aerials, smashes, their landing lag
COMMITTED = [(0x3A, 0x45), (0x46, 0x4A)]
FIRST_OWN_STATE = 341  # specials and the like, per character, from here on
SIDE_B = {'FX': (347, 352), 'FL': (347, 352)}  # illusion / phantasm, as in the decomp
# a victim in these states can hardly act: tumble, hitstun, knocked down, teching, grabbed, thrown
TRAPPED = np.zeros(400, bool)
for lo, hi in [(38, 38), (75, 91), (183, 204), (223, 232), (239, 243)]:
    TRAPPED[lo : hi + 1] = True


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
    damage: float = 0.0  # percent the string did
    source: str = ''  # the opponent, as the replays' directory names it


def _code(internal: int) -> str:
    from fax.utils.cast import CAST

    for c in CAST:
        if c.internal == internal:
            return c.code
    return '?'


def _attacking(attacker: Dict[str, np.ndarray], f: int) -> bool:
    """Was the attacker in an attacking action at frame f or the 3 before?"""
    shiner = int(attacker['character'][f]) in SHINER_IDS
    for s in attacker['state'][max(0, f - 3) : f + 1]:
        s = int(s)
        if s in ATTACKS or s in THROWS or (s >= SPECIALS and not (shiner and s in BLASTER)):
            return True
    return False


def _hits(victim: Dict[str, np.ndarray], attacker: Dict[str, np.ndarray]) -> List[int]:
    """Frames the victim's percent went up, a multi-hit move counted once."""
    up = np.flatnonzero(np.diff(victim['percent']) > 0) + 1
    out: List[int] = []
    for f in up:
        move = attacker['last_attack'][f]
        if move < 2 or (move in DULL and int(attacker['character'][f]) in SHINER_IDS):
            continue  # 0 and 1 are no attack: a fall, the ledge
        if not _attacking(attacker, f):
            continue  # a laser or an item, from a distance
        if out and move == attacker['last_attack'][out[-1]]:
            if f - out[-1] < MULTI_HIT:
                continue
            state, age = attacker['state'][out[-1] : f + 1], attacker['age'][out[-1] : f + 1]
            if (state == state[0]).all() and (np.diff(age) > 0).all():
                continue  # still the same action: an up throw's lasers, a multi-hit aerial
        out.append(int(f))
    return out


def _linked(victim: Dict[str, np.ndarray], a: int, b: int) -> bool:
    """Is a hit at frame b part of the string whose last hit was at a?"""
    if b - a <= STRING_GAP:
        return True
    states = victim['state'][a:b].astype(int)
    trapped = TRAPPED[np.clip(states, 0, len(TRAPPED) - 1)]
    return b - a <= COMBO_GAP and int((~trapped).sum()) <= FREE_FRAMES


def _move(attacker: Dict[str, np.ndarray], frame: int) -> str:
    a = int(attacker['last_attack'][frame])
    specials = SPECIAL_NAMES.get(int(attacker['character'][frame]), {})
    return specials.get(a) or MOVE_NAMES.get(a, f'move {a}')


def find_moments(
    file: Path, port: int, max_clip: int = MAX_CLIP, lead_in: int = LEAD_IN, tail: int = TAIL
) -> List[Moment]:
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

    # strings: hits linked to the one before (see _linked), never across a stock
    strings: List[List[int]] = []
    for f in hits:
        if (
            strings
            and _linked(victim, strings[-1][-1], f)
            and not ((deaths > strings[-1][-1]) & (deaths <= f)).any()
        ):
            strings[-1].append(f)
        else:
            strings.append([f])

    moments: List[Moment] = []
    for s in strings:
        last = s[-1]
        later = [f for f in hits if f > last]
        until = min(last + KILL_AFTER, later[0] if later else n)
        after = deaths[(deaths > last) & (deaths <= until)]
        kill = len(after) > 0
        if kill:
            # free frames from the last damage it took: a hit _hits leaves out may finish it
            rises = np.flatnonzero(np.diff(victim['percent'][last : after[0]]) > 0)
            took = last + (int(rises[-1]) + 1 if len(rises) else 0)
            kill = int((~_compromised(victim['state'][took : after[0]])).sum()) <= KILL_FREE
        finish = int(after[0]) if kill else last
        # the clip: up to MAX_CLIP frames back from the end; a longer string loses its first hits
        end = min(finish + tail, n - 1)
        start = max(s[0] - lead_in, end - max_clip, 0)
        s = [f for f in s if f >= start + min(lead_in, LEAD_IN) // 2]
        if not s:
            continue
        first = s[0]
        if end - start < MIN_CLIP:
            start = max(0, end - MIN_CLIP)
        if (victim['character'][start : end + 1] == ZELDA).any():
            continue  # the Sheik agent starts Dolphin games as Zelda till it transforms: no fight
        if ((own_deaths >= start) & (own_deaths <= end)).any():
            continue  # it lost a stock in the clip: not the look we want
        k = len(s)
        dur = max((last - first) / FPS, 0.25)
        moves = [_move(attacker, f) for f in s]
        damage = float(victim['percent'][last] - victim['percent'][max(first - 1, 0)])
        score, tags = 0.0, []
        if k >= 2:
            score += 2.0 * (k - 1) ** 1.3
            score += 4.0 * min(1.0, (k - 1) / dur / 6.0)  # up to 6 hits a second
            score += 0.08 * damage
        if k >= 3:
            tags.append(f'{k} hits, {damage:.0f}%, in {dur:.1f} s')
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
            Moment(
                str(file.absolute()),
                port,
                start,
                end,
                score,
                kind,
                k,
                dur,
                kill,
                moves,
                text,
                damage=damage,
            )
        )
    return moments


def source_of(file: Path, agent: str) -> str:
    """The opponent, from the directory a replay is under (see port_of)."""
    for part in reversed(file.parts):
        if part.endswith(('-p1', '-p2')):
            return part[:-3].removeprefix('v-')
        if '-v-' in part:
            p1, p2 = part.split('-v-', 1)
            return p2 if p1 == agent else p1
    return ''


def opponent_label(source: str) -> str:
    """A source as the label shows it: falcon2 and i6500-b are second rounds of falcon and i6500."""
    name = source.split('-')[0]
    return name if re.fullmatch(r'i\d+', name) else re.sub(r'\d+$', '', name)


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


def pick(moments: List[Moment], top: int, per_game: int = PER_GAME) -> List[Moment]:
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
        left = [m for m in left if per.get(m.file, 0) < per_game]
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


def render(*args, **kwargs) -> bool:
    """render_once, tried again when dolphin dumps too few frames (it sometimes does)."""
    return any(render_once(*args, **kwargs) for _ in range(DUMP_TRIES))


def render_once(
    m: Moment,
    out: Path,
    playback: Path,
    iso: Path,
    height: int,
    label: str = '',
    font: str = '',
) -> bool:
    """
    One moment to an mp4, the game's 4:3 picture only: silent, or with `label` (top left) and
    the game's sound without its music.
    """
    with tempfile.TemporaryDirectory(prefix='fax-swag-') as tmp_name:
        tmp = Path(tmp_name)
        (tmp / 'user' / 'Config').mkdir(parents=True)
        (tmp / 'user' / 'Config' / 'Dolphin.ini').write_text(DOLPHIN_INI)
        (tmp / 'user' / 'Config' / 'GFX.ini').write_text(GFX_INI)
        if label:
            (tmp / 'user' / 'GameSettings').mkdir()
            (tmp / 'user' / 'GameSettings' / 'GALE01.ini').write_text(
                '[Gecko_Enabled]\n$Optional: Game Music OFF\n'
            )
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
        dumped = dumped_frames(video) if video.exists() else 0
        if dumped < frames - DUMP_SLACK_FRAMES:
            logger.warning(f'{dumped} of {frames} frames dumped for {out.name}')
            return False
        frames = min(frames, dumped)
        width = height * 4 // 3
        vf = f'scale={width}:{height},setsar=1'
        command = ['ffmpeg', '-v', 'error', '-y', '-i', video.as_posix()]
        if label:
            (tmp / 'label.txt').write_text(label)
            size = height // 16
            vf += (
                f",drawtext=fontfile='{font}':textfile='{tmp / 'label.txt'}':expansion=none"
                f':fontsize={size}:fontcolor=white:box=1:boxcolor=0x000000AA'
                f':boxborderw={size // 3}:x={size // 2}:y={size // 2}'
            )
            audio = [
                f
                for f in (tmp / 'user' / 'Dump' / 'Audio').glob('*.wav')
                if f.stat().st_size > 10_000
            ]
            seconds = f'{frames / FPS:.3f}'
            if audio:
                command += ['-i', audio[0].as_posix()]
                command += ['-filter_complex', f'[0:v]{vf}[v];[1:a]apad,atrim=0:{seconds}[a]']
            else:
                command += ['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo']
                command += ['-filter_complex', f'[0:v]{vf}[v];[1:a]atrim=0:{seconds}[a]']
            command += ['-map', '[v]', '-map', '[a]', '-c:a', 'aac', '-ar', '48000', '-ac', '2']
            command += ['-t', seconds]
        else:
            command += ['-vf', vf, '-an']
        command += ['-frames:v', str(frames), '-r', str(FPS), '-c:v', 'libx264', '-crf', '14']
        command += ['-preset', 'fast', '-pix_fmt', 'yuv420p', out.as_posix()]
        result = subprocess.run(command, capture_output=True, text=True)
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


def music_bed(tracks: List[Path], out: Path, volume: float) -> None:
    """The tracks one after the other, twice, as one stereo file at `volume`."""
    command = ['ffmpeg', '-v', 'error', '-y']
    for t in tracks * 2:
        command += ['-i', t.as_posix()]
    n = len(tracks) * 2
    ins = ''.join(f'[{i}:a]' for i in range(n))
    graph = (
        f'{ins}concat=n={n}:v=0:a=1,aresample=48000,aformat=channel_layouts=stereo,'
        f'volume={volume}[m]'
    )
    command += ['-filter_complex', graph, '-map', '[m]', '-c:a', 'flac', out.as_posix()]
    subprocess.run(command, check=True)


def reel(clips: List[Path], out: Path, crf: int, bed: Optional[Path], offset: float) -> None:
    """The clips back to back with their sound, and the music bed from `offset` under them."""
    with tempfile.TemporaryDirectory(prefix='fax-swag-') as tmp:
        listing = Path(tmp) / 'list.txt'
        listing.write_text(''.join(f"file '{c.as_posix()}'\n" for c in clips))
        command = ['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0']
        command += ['-i', listing.as_posix()]
        if bed is not None:
            command += ['-ss', f'{offset:.3f}', '-i', bed.as_posix()]
            graph = '[0:a][1:a]amix=inputs=2:duration=first:normalize=0[a]'
        else:
            graph = '[0:a]anull[a]'
        command += ['-filter_complex', graph, '-map', '0:v', '-map', '[a]']
        command += ['-c:v', 'libx264', '-crf', str(crf), '-preset', 'medium', '-pix_fmt']
        command += ['yuv420p', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart']
        command.append(out.as_posix())
        subprocess.run(command, check=True)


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
    parser.add_argument('--max-seconds', type=float, default=MAX_CLIP / FPS)
    parser.add_argument('--per-game', type=int, default=PER_GAME)
    parser.add_argument(
        '--lead-in', type=float, default=LEAD_IN / FPS, help='Seconds before a hit.'
    )
    parser.add_argument(
        '--tail', type=float, default=TAIL / FPS, help='Seconds after a death or hit.'
    )
    parser.add_argument(
        '--min-hits',
        type=int,
        default=1,
        help='Leave out moments with fewer hits (a kill confirm may have one fewer).',
    )
    parser.add_argument(
        '--exclude', nargs='*', default=[], help='Opponents (as source) to leave out.'
    )
    parser.add_argument('--reel', type=Path, help='Render a numbered review reel to this mp4.')
    parser.add_argument('--minutes', type=float, default=10.0, help="The reel's length.")
    parser.add_argument('--part-minutes', type=float, default=4.0)
    parser.add_argument('--music', type=Path, nargs='*', default=[])
    parser.add_argument('--music-volume', type=float, default=0.35)
    parser.add_argument('--font', default=None)
    args = parser.parse_args()
    max_clip = int(args.max_seconds * FPS)
    lead_in, tail = int(args.lead_in * FPS), int(args.tail * FPS)

    files = sorted({f for d in args.replays for f in d.rglob('*.slp')})
    jobs = []
    for f in files:
        port = args.port if args.port is not None else port_of(f, args.agent)
        if port is not None:
            jobs.append((f, port))
    logger.info(f'{len(jobs)} of {len(files)} replays have the agent')
    moments: List[Moment] = []
    with ProcessPoolExecutor(args.n_workers) as pool:
        files_, ports = zip(*jobs)
        n = len(jobs)
        found_all = pool.map(find_moments, files_, ports, [max_clip] * n, [lead_in] * n, [tail] * n)
        for f, found in zip(files_, found_all):
            source = source_of(f, args.agent)
            if source in args.exclude:
                continue
            for m in found:
                m.source = source
            moments += [m for m in found if m.hits + m.kill >= args.min_hits]
    if args.reel:
        # enough of the best to fill the reel
        by_score = pick(moments, len(moments), args.per_game)
        picked, total = [], 0
        for m in by_score:
            if total >= args.minutes * 60 * FPS:
                break
            picked.append(m)
            total += m.end_frame - m.start_frame
    else:
        picked = pick(moments, args.top, args.per_game)
    kinds = {k: sum(m.kind == k for m in moments) for k in ('kill', 'read', 'string')}
    logger.info(f'{len(moments)} moments ({kinds}); picked {len(picked)}:')
    for m in picked:
        logger.info(
            f'  {m.score:5.1f} {m.kind:6} {(m.end_frame - m.start_frame) / FPS:.1f} s  {m.text}  '
            f'[{" then ".join(m.moves)}]  {Path(m.file).name}@{m.start_frame}'
        )
    if args.out:
        args.out.write_text(json.dumps([attr.asdict(m) for m in picked], indent=1))
    if args.reel:
        assert args.iso, 'rendering needs --iso'
        font = (
            args.font
            or subprocess.run(
                ['fc-match', '-f', '%{file}', 'sans:bold'], capture_output=True, text=True
            ).stdout.strip()
        )
        clip_dir = args.reel.with_suffix('')
        clip_dir.mkdir(parents=True, exist_ok=True)
        outs = [clip_dir / f'{i + 1:03d}.mp4' for i in range(len(picked))]
        labels = [f'{i + 1}   vs {opponent_label(m.source)}' for i, m in enumerate(picked)]
        with ThreadPoolExecutor(args.n_workers) as pool:
            ok = list(
                pool.map(
                    lambda x: render(x[0], x[1], args.playback, args.iso, args.height, x[2], font),
                    zip(picked, outs, labels),
                )
            )
        listing, parts, part, t = [], [], [], 0.0
        for i, (m, o, good) in enumerate(zip(picked, outs, ok)):
            if not good:
                continue
            if part and t + (m.end_frame - m.start_frame) / FPS > args.part_minutes * 60:
                parts.append(part)
                part, t = [], 0.0
            listing.append(
                attr.asdict(m) | {'number': i + 1, 'part': len(parts) + 1, 'at': round(t, 2)}
            )
            part.append(o)
            t += (m.end_frame - m.start_frame) / FPS
        if part:
            parts.append(part)
        bed = None
        if args.music:
            bed = clip_dir / 'music.flac'
            music_bed(args.music, bed, args.music_volume)
        offset = 0.0
        for k, clips in enumerate(parts):
            name = args.reel.with_name(f'{args.reel.stem}-{k + 1}{args.reel.suffix}')
            reel(clips, name, args.crf, bed, offset)
            offset += sum(duration(c) for c in clips)
            logger.info(f'{name}: {len(clips)} clips, {name.stat().st_size // 1024} KiB')
        args.reel.with_suffix('.json').write_text(json.dumps(listing, indent=1))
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
