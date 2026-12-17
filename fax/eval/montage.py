#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Cut the best highlights (see highlights.py) into one mp4 of about a given length.

Every clip is rendered by Slippi's playback Dolphin, which can dump the frames and the audio
of a part of a replay, on a virtual display: no desktop is needed. ffmpeg puts the picture,
in its own 4:3, next to a panel that says what happens, and joins the clips between a title
card and an end card. A clip is never cut short: it runs from the start to the end that
highlights.py gives it, or it is left out. With --music, the clips are rendered without the
game's music (Slippi's "Game Music OFF" code), and one track runs under the whole montage
instead of starting over with every clip.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from fax.utils.cast import BY_CODE

FIRST_FRAME = -123  # game frame number of a replay's first frame
MAX_CLIP_FRAMES = 20 * 60  # a longer highlight is left out, rather than cut
MIN_CLIP_FRAMES = int(4.5 * 60)  # shorter is over before one sees what happens
# dolphin is asked for this many frames past the clip: the last few of a dump are often lost
# or damaged
DUMP_EXTRA_FRAMES = 12
DUMP_SLACK_FRAMES = 3  # a dump this much short is still good: a clip that ends with the game
DUMP_TRIES = 3
FPS = 60
WIDTH, HEIGHT = 1280, 720
PICTURE_WIDTH = 960  # the game's 4:3 at the full height; the panel takes the rest
CARD_SECONDS = 4.0
FADE_SECONDS = 0.2
# the share of the running time each kind of highlight gets, and how many at most
SHARE = {
    'combo': 0.34,
    'zero-to-death': 0.26,
    'edgeguard': 0.14,
    'gimp': 0.12,
    'quick kill': 0.06,
    'self-destruct': 0.08,
}
MOST = {'self-destruct': 3, 'quick kill': 3}
TITLES = {
    'zero-to-death': 'ZERO TO DEATH',
    'gimp': 'GIMP',
    'combo': 'COMBO',
    'edgeguard': 'EDGEGUARD',
    'quick kill': 'QUICK KILL',
    'self-destruct': 'OOPS',
}
# caption colours by costume, per character (internal ID), for dittos; Fox's: default (white
# jacket), orange, lavender, green
FOX_COLOURS = ['white', '0xFF9A3C', '0xB49BFF', '0x6FD46F']
COSTUME_COLOURS = {
    BY_CODE['FX'].internal: FOX_COLOURS,
    # default (blue), red, blue, green
    BY_CODE['FL'].internal: ['0x7FB2FF', '0xFF6B6B', '0x5A7DFF', '0x6FD46F'],
    # default (blue suit, red helmet), black, red, white, green, blue
    BY_CODE['CF'].internal: ['0x7FB2FF', 'gray', '0xFF6B6B', 'white', '0x6FD46F', '0x7FD8FF'],
    # default (blue), red, green, black, white
    BY_CODE['MT'].internal: ['0x7FB2FF', '0xFF6B6B', '0x6FD46F', 'gray', 'white'],
}
# and one per character, for two different ones
CHARACTER_COLOURS = {
    BY_CODE['FX'].internal: 'white',
    BY_CODE['FL'].internal: '0x7FB2FF',
    BY_CODE['CF'].internal: '0xFF6B6B',
    BY_CODE['MT'].internal: '0xB49BFF',
}
# an agent that won more clips than the other gets this much less credit for its next ones,
# per clip ahead: the montage should show both
LEAD_PENALTY = 0.85

DOLPHIN_INI = """[Movie]
DumpFrames = True
DumpFramesSilent = True
[DSP]
DumpAudio = True
DumpAudioSilent = True
Backend = Null
[Core]
EmulationSpeed = 0.0
[Interface]
ConfirmStop = False
"""
GFX_INI = """[Settings]
AspectRatio = 6
InternalResolutionFrameDumps = True
EFBScale = 4
BitrateKbps = 25000
[Hardware]
VSync = False
"""


def clip_frames(highlight: Dict[str, Any]) -> tuple[int, int]:
    """
    The first and last replay frame of a highlight's clip. A short one starts earlier, but not
    so early that it shows the end of the stock before; a long one is never cut.
    """
    start, end = highlight['start_frame'], highlight['end_frame']
    earliest = highlight.get('earliest_frame', 0)
    return max(0, earliest, min(start, end - MIN_CLIP_FRAMES)), end


def clip_seconds(highlight: Dict[str, Any]) -> float:
    start, end = clip_frames(highlight)
    return (end - start) / FPS


def pick(
    highlights: List[Dict[str, Any]],
    seconds: float,
    names: Any,
    share: Dict[str, float] = SHARE,
) -> List[Dict[str, Any]]:
    """
    The best highlights, about `seconds` of them in all, in the order to show them. Every kind
    gets its share of the time, the agents about the same number of clips, and no game more
    than one clip; none longer than MAX_CLIP_FRAMES. `names(h)` gives the names of the two
    players of highlight h. Each one picked says why in `why`: its rank among its kind.
    """
    by_kind = {
        kind: sorted((h for h in highlights if h['kind'] == kind), key=lambda h: -h['score'])
        for kind in share
    }
    for kind, of_kind in by_kind.items():
        for rank, h in enumerate(of_kind):
            h['why'] = f'#{rank + 1} of {len(of_kind)} {kind}s by score'
        by_kind[kind] = [h for h in of_kind if clip_seconds(h) <= MAX_CLIP_FRAMES / FPS]
    used = {kind: 0.0 for kind in share}
    clips: Dict[str, int] = {}
    games: set = set()
    picked: List[Dict[str, Any]] = []
    total = 0.0

    def who(h: Dict[str, Any]) -> str:
        return names(h)[h['attacker']]

    def credit(h: Dict[str, Any]) -> float:
        mine = clips.get(who(h), 0)
        others = max((n for name, n in clips.items() if name != who(h)), default=0)
        return h['score'] * LEAD_PENALTY ** max(0, mine - others)

    while total < seconds:
        open_kinds = [
            k
            for k in share
            if any(h['file'] not in games for h in by_kind[k])
            and sum(p['kind'] == k for p in picked) < MOST.get(k, 1_000)
        ]
        if not open_kinds:
            break
        # the kind furthest behind its share of the time
        kind = min(open_kinds, key=lambda k: used[k] / share[k])
        h = max((h for h in by_kind[kind] if h['file'] not in games), key=credit)
        if total + clip_seconds(h) / 2 > seconds:
            break  # it would run over by more than it fills
        picked.append(h)
        games.add(h['file'])
        clips[who(h)] = clips.get(who(h), 0) + 1
        used[kind] += clip_seconds(h)
        total += clip_seconds(h)

    # open strong with the second best, then from good to best, the best last; the bloopers
    # spread out in between, for a breather
    oops = [h for h in picked if h['kind'] == 'self-destruct']
    order = sorted((h for h in picked if h['kind'] != 'self-destruct'), key=lambda h: h['score'])
    if len(order) >= 3:
        order = [order[-2], *order[:-2], order[-1]]
    for i, h in enumerate(oops):
        order.insert((i + 1) * len(order) // (len(oops) + 1) + i, h)
    return order


def player_names(file: Path, names: Optional[List[str]], alias: Dict[str, str]) -> List[str]:
    """Names of player 1 and 2: as given, or else from a directory called `<p1>-v-<p2>`."""
    if not names:
        names = ['player 1', 'player 2']
        for parent in file.parents:
            if '-v-' in parent.name:
                names = parent.name.split('-v-', 1)
                break
    return [alias.get(n, n) for n in names]


def xvfb_command() -> List[str]:
    if shutil.which('xvfb-run'):
        return ['xvfb-run']
    return ['nix', 'shell', 'nixpkgs#xvfb-run', '-c', 'xvfb-run']


def text_filter(
    tmp: Path, name: str, text: str, font: str, size: int, colour: str, x: Any, y: Any
) -> str:
    """A drawtext filter for `text`, written to a file so that no character needs escaping."""
    (tmp / name).write_text(text)
    return (
        f"drawtext=fontfile='{font}':textfile='{tmp / name}':fontsize={size}"
        f':expansion=none:fontcolor={colour}:x={x}:y={y}:line_spacing={size // 3}'
    )


def panel_filters(highlight: Dict[str, Any], names: List[str], tmp: Path, font: str) -> List[str]:
    """What the panel next to the picture says: the kind, who did it to whom, and the moves."""
    attacker = highlight['attacker']
    costumes = highlight.get('costumes') or [0, 1]
    characters = highlight.get('characters') or [BY_CODE['FX'].internal] * 2
    if characters[0] != characters[1]:
        colours = [CHARACTER_COLOURS.get(c, 'white') for c in characters]
    else:
        table = COSTUME_COLOURS.get(characters[0], FOX_COLOURS)
        colours = [table[c % len(table)] for c in costumes]
    x = PICTURE_WIDTH + 28
    kind = highlight['kind']
    filters = [
        text_filter(tmp, 'title.txt', TITLES.get(kind) or kind.upper(), font, 34, 'white', x, 40),
        text_filter(tmp, 'who.txt', names[attacker], font, 30, colours[attacker], x, 104),
    ]
    if kind == 'self-destruct':
        filters.append(
            text_filter(tmp, 'facts.txt', highlight['text'], font, 22, '0xC8C8C8', x, 150)
        )
        return filters
    filters += [
        text_filter(tmp, 'vs.txt', 'vs', font, 24, '0x808080', x, 146),
        text_filter(
            tmp, 'versus.txt', names[1 - attacker], font, 30, colours[1 - attacker], x, 178
        ),
    ]
    hits = highlight['hits']
    facts = f'{hits} hit{"s" * (hits != 1)}, {highlight["damage"]:.0f}%'
    if highlight.get('kill'):
        facts += f'\nkills at {highlight["end_percent"]:.0f}%'
    filters.append(text_filter(tmp, 'facts.txt', facts, font, 26, 'white', x, 250))
    moves = highlight.get('moves') or []
    shown = moves[-12:]
    lines = (['…'] if len(moves) > len(shown) else []) + shown
    filters.append(text_filter(tmp, 'moves.txt', '\n'.join(lines), font, 22, '0xA0A0A0', x, 350))
    return filters


def wait_until_written(path: Path, quiet: float = 2.0, most: float = 120.0) -> None:
    """Wait until `path` has stopped growing for `quiet` seconds, or for `most` in all."""
    size, still, waited = -1, 0.0, 0.0
    while still < quiet and waited < most:
        time.sleep(0.25)
        waited += 0.25
        now = path.stat().st_size if path.exists() else -1
        still = still + 0.25 if now == size else 0.0
        size = now


def dumped_frames(video: Path) -> int:
    """How many frames a dump covers, the ones dolphin skipped (a gap in time) included."""
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'packet=pts']
        + ['-of', 'csv=p=0', video.as_posix()],
        capture_output=True,
        text=True,
    ).stdout
    stamps = [int(x) for x in out.split() if x.strip().lstrip('-').isdigit()]
    return max(stamps) + 1 if stamps else 0


def render_clip(
    highlight: Dict[str, Any],
    out: Path,
    playback: Path,
    iso: Path,
    names: List[str],
    font: str,
    music_off: bool = False,
) -> bool:
    """
    Render one highlight to an mp4 with its panel, with the game's music unless `music_off`.
    Returns whether that worked.
    """
    if not Path(highlight['file']).exists():
        logger.warning(f'{highlight["file"]} is gone')  # dolphin would wait for it forever
        return False
    start, end = clip_frames(highlight)
    with tempfile.TemporaryDirectory(prefix='fax-montage-') as tmp_name:
        tmp = Path(tmp_name)
        (tmp / 'user' / 'Config').mkdir(parents=True)
        (tmp / 'user' / 'Config' / 'Dolphin.ini').write_text(DOLPHIN_INI)
        (tmp / 'user' / 'Config' / 'GFX.ini').write_text(GFX_INI)
        if music_off:
            # one of the optional codes Slippi's playback build ships (Sys/GameSettings)
            (tmp / 'user' / 'GameSettings').mkdir()
            (tmp / 'user' / 'GameSettings' / 'GALE01.ini').write_text(
                '[Gecko_Enabled]\n$Optional: Game Music OFF\n'
            )
        queue = [
            {
                'path': highlight['file'],
                'startFrame': start + FIRST_FRAME,
                'endFrame': end + DUMP_EXTRA_FRAMES + FIRST_FRAME,
            }
        ]
        comm = {
            'mode': 'queue',
            'replay': '',
            'isRealTimeMode': False,
            'outputOverlayFiles': False,
            'commandId': out.stem,
            'queue': queue,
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
        # dolphin does not exit when the queue is done, it only says so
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
            # the replay is over, but the frames are written behind it: hundreds of them when
            # the machine is busy, which killing dolphin now would lose, cutting the clip short
            wait_until_written(video)
        finally:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()

        audio = [
            f for f in (tmp / 'user' / 'Dump' / 'Audio').glob('*.wav') if f.stat().st_size > 10_000
        ]
        if not video.exists():
            logger.warning(f'No frames dumped for {out.name}')
            return False
        dumped = dumped_frames(video)
        if dumped < end - start - DUMP_SLACK_FRAMES:
            logger.warning(f'Only {dumped} of {end - start} frames dumped for {out.name}')
            return False

        seconds = (end - start) / FPS
        fade_out = max(0.0, seconds - FADE_SECONDS)
        filters = ','.join(
            [
                f'scale={PICTURE_WIDTH}:{HEIGHT},setsar=1',
                f'pad={WIDTH}:{HEIGHT}:0:0:0x101010',
                *panel_filters(highlight, names, tmp, font),
                f'fade=t=in:st=0:d={FADE_SECONDS}',
                f'fade=t=out:st={fade_out:.3f}:d={FADE_SECONDS}',
            ]
        )
        ffmpeg = ['ffmpeg', '-v', 'error', '-y', '-i', video.as_posix()]
        for f in audio:
            ffmpeg += ['-i', f.as_posix()]
        # one filter graph for both: ffmpeg does not take -vf next to -filter_complex
        graph = f'[0:v]{filters}[v]'
        if audio:
            mix = ''.join(f'[{i + 1}:a]' for i in range(len(audio)))
            graph += (
                f';{mix}amix=inputs={len(audio)}:normalize=0,'
                f'afade=t=in:st=0:d={FADE_SECONDS},afade=t=out:st={fade_out:.3f}:d={FADE_SECONDS}[a]'
            )
        else:
            graph += f';anullsrc=r=48000:cl=stereo,atrim=0:{seconds:.3f}[a]'
        ffmpeg += ['-filter_complex', graph, '-map', '[v]', '-map', '[a]']
        ffmpeg += ['-c:v', 'libx264', '-crf', '16', '-preset', 'fast', '-pix_fmt', 'yuv420p']
        ffmpeg += [
            '-r',
            str(FPS),
            '-c:a',
            'aac',
            '-ar',
            '48000',
            '-ac',
            '2',
            '-t',
            f'{seconds:.3f}',
        ]
        ffmpeg.append(out.as_posix())
        # the dump's last frame is often damaged, which ffmpeg reports but gets past
        result = subprocess.run(ffmpeg, capture_output=True, text=True)
        if not out.exists() or out.stat().st_size == 0:
            logger.warning(f'ffmpeg failed for {out.name}: {result.stderr[:600]}')
            return False
    return True


def render_card(lines: List[str], out: Path, font: str, seconds: float = CARD_SECONDS) -> None:
    """A black card with lines of text, the first one big, all centred, fading in and out."""
    with tempfile.TemporaryDirectory(prefix='fax-card-') as tmp_name:
        tmp = Path(tmp_name)
        filters = []
        y = HEIGHT // 2 - 40 * len(lines)
        for i, line in enumerate(lines):
            size = 56 if i == 0 else 32
            colour = 'white' if i == 0 else '0xB0B0B0'
            filters.append(
                text_filter(tmp, f'line{i}.txt', line, font, size, colour, '(w-tw)/2', y)
            )
            y += size + 34
        filters += [
            f'fade=t=in:st=0:d={FADE_SECONDS * 2}',
            f'fade=t=out:st={seconds - FADE_SECONDS * 2}:d={FADE_SECONDS * 2}',
        ]
        command = ['ffmpeg', '-v', 'error', '-y']
        command += ['-f', 'lavfi', '-i', f'color=c=0x101010:s={WIDTH}x{HEIGHT}:r={FPS}:d={seconds}']
        command += ['-f', 'lavfi', '-i', f'anullsrc=r=48000:cl=stereo:d={seconds}']
        command += [
            '-vf',
            ','.join(filters),
            '-c:v',
            'libx264',
            '-crf',
            '16',
            '-pix_fmt',
            'yuv420p',
        ]
        command += ['-c:a', 'aac', '-ar', '48000', '-ac', '2', '-t', str(seconds), out.as_posix()]
        subprocess.run(command, check=True)


def duration(path: Path) -> float:
    """Seconds of a media file, by ffprobe."""
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return float(out)


def join(
    clips: List[Path],
    out: Path,
    crf: int,
    width: int,
    music: Optional[Path] = None,
    music_volume: float = 0.45,
) -> None:
    """
    Join the clips by decoding and encoding again: copying the streams one after the other
    leaves the sound of every clip a little shorter or longer than its picture, and players
    disagree on what to do with that. With `music`, it plays under all of them, from its
    start, looped if it is too short, fading out with the last clip.
    """
    command = ['ffmpeg', '-v', 'error', '-y']
    for clip in clips:
        command += ['-i', clip.as_posix()]
    streams = ''.join(f'[{i}:v][{i}:a]' for i in range(len(clips)))
    graph = f'{streams}concat=n={len(clips)}:v=1:a=1[j][sfx]'
    graph += f';[j]scale={width}:-2[v]' if width != WIDTH else ';[j]null[v]'
    if music is None:
        graph += ';[sfx]anull[a]'
    else:
        total = sum(map(duration, clips))
        fade = max(0.0, total - CARD_SECONDS)
        command += ['-stream_loop', '-1', '-i', music.as_posix()]
        graph += (
            f';[{len(clips)}:a]aresample=48000,aformat=channel_layouts=stereo,'
            f'volume={music_volume},atrim=0:{total:.3f},'
            f'afade=t=out:st={fade:.3f}:d={CARD_SECONDS}[m]'
            ';[sfx][m]amix=inputs=2:duration=first:normalize=0[a]'
        )
    command += ['-filter_complex', graph]
    command += [
        '-map',
        '[v]',
        '-map',
        '[a]',
        '-c:v',
        'libx264',
        '-crf',
        str(crf),
        '-preset',
        'slow',
    ]
    command += ['-pix_fmt', 'yuv420p', '-r', str(FPS), '-c:a', 'aac', '-ar', '48000', '-ac', '2']
    command += ['-movflags', '+faststart', out.as_posix()]
    subprocess.run(command, check=True)


def notes(shown: List[tuple[Dict[str, Any], Path]], names: Any, first: float) -> str:
    """A table of the clips: where each starts in the montage, what happens and why it is in."""
    lines = ['| at | clip | who | what | why |', '|---|---|---|---|---|']
    at = first
    for h, clip in shown:
        start, end = clip_frames(h)
        who = names(h)[h['attacker']]
        lines.append(
            f'| {int(at // 60)}:{at % 60:04.1f} | {clip.stem} | {who} | {h["text"]} '
            f'({(end - start) / FPS:.1f} s) | {h.get("why", "")}, score {h["score"]:.0f} |'
        )
        at += duration(clip)
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('highlights', type=Path, help='JSON file written by highlights.py.')
    parser.add_argument('out', type=Path, help='The mp4 to write.')
    parser.add_argument('--iso', type=Path, required=True, help='The Melee ISO.')
    parser.add_argument(
        '--playback',
        type=Path,
        default=Path.home() / '.config/Slippi Launcher/playback/Slippi_Playback-x86_64.AppImage',
        help="Slippi's playback Dolphin.",
    )
    parser.add_argument(
        '--minutes', type=float, default=5.0, help='About how long the montage runs.'
    )
    parser.add_argument('--names', nargs=2, default=None, help='Names of player 1 and 2.')
    parser.add_argument(
        '--only', default=None, help="Only this player's highlights (a name, before --alias)."
    )
    parser.add_argument(
        '--kinds', nargs='*', default=list(SHARE), help='The kinds of highlight to show.'
    )
    parser.add_argument(
        '--alias',
        nargs='*',
        default=[],
        help='short=long: names to show for those in the directory names, as in E=everyfox-2k.',
    )
    parser.add_argument('--title', nargs='*', default=[], help='Lines of the title card, if any.')
    parser.add_argument('--outro', nargs='*', default=[], help='Lines of the end card, if any.')
    parser.add_argument(
        '--small',
        type=int,
        default=0,
        help='Also write a copy this many pixels wide (…-small.mp4).',
    )
    parser.add_argument('--n-workers', type=int, default=3, help='Clips to render at once.')
    parser.add_argument('--dry-run', action='store_true', help='Only list the clips it would pick.')
    parser.add_argument('--font', default=None, help='Font file for the captions.')
    parser.add_argument(
        '--music',
        type=Path,
        default=None,
        help=(
            "One track to play under the whole montage, in place of the game's music, which "
            "would start over with every clip. Battlefield's is sp_zako.hps on the ISO; "
            'vgmstream-cli decodes it to a wav.'
        ),
    )
    parser.add_argument(
        '--music-volume',
        type=float,
        default=0.45,
        help="Level of --music; the game's own mix is about 0.45 (measured on Battlefield).",
    )
    args = parser.parse_args()

    font = (
        args.font
        or subprocess.run(
            ['fc-match', '-f', '%{file}', 'sans:bold'], capture_output=True, text=True
        ).stdout
    )
    alias = dict(a.split('=', 1) for a in args.alias)

    def names_of(h: Dict[str, Any]) -> List[str]:
        return player_names(Path(h['file']), args.names, alias)

    cards = (CARD_SECONDS if args.title else 0) + (CARD_SECONDS if args.outro else 0)
    candidates = json.loads(args.highlights.read_text())
    if args.only:
        candidates = [
            h
            for h in candidates
            if player_names(Path(h['file']), args.names, {})[h['attacker']] == args.only
        ]
    share = {k: v for k, v in SHARE.items() if k in args.kinds}
    picked = pick(candidates, args.minutes * 60 - cards, names_of, share)
    logger.info(
        f'Rendering {len(picked)} clips, {sum(map(clip_seconds, picked)) / 60:.1f} min: '
        + ', '.join(f'{k} {sum(h["kind"] == k for h in picked)}' for k in SHARE)
    )
    if args.dry_run:
        for h in picked:
            logger.info(
                f'{h["kind"]:13s} {h["score"]:6.1f} {names_of(h)[h["attacker"]]:14s} {h["text"]}'
            )
        raise SystemExit(0)
    clip_dir = args.out.with_suffix('.clips')
    clip_dir.mkdir(parents=True, exist_ok=True)
    clips = [clip_dir / f'{i:02d}-{h["kind"].replace(" ", "-")}.mp4' for i, h in enumerate(picked)]

    def render(job: Any) -> bool:
        h, clip = job
        ok = render_clip(
            h, clip, args.playback, args.iso, names_of(h), font, music_off=args.music is not None
        )
        logger.info(f'{clip.name}: {"done" if ok else "FAILED"} ({h["text"]})')
        return ok

    with ThreadPoolExecutor(args.n_workers) as pool:
        done = list(pool.map(render, zip(picked, clips)))
    # several dolphins starting at once sometimes leave one without a display, or a dump short:
    # try those again, one at a time
    for _ in range(DUMP_TRIES - 1):
        done = [ok or render(job) for ok, job in zip(done, zip(picked, clips))]

    good = [c for c, ok in zip(clips, done) if ok]
    if args.title:
        render_card(args.title, clip_dir / 'title.mp4', font)
        good.insert(0, clip_dir / 'title.mp4')
    if args.outro:
        render_card(args.outro, clip_dir / 'outro.mp4', font)
        good.append(clip_dir / 'outro.mp4')
    join(good, args.out, 20, WIDTH, args.music, args.music_volume)
    if args.small:
        small = args.out.with_name(args.out.stem + '-small.mp4')
        join(good, small, 26, args.small, args.music, args.music_volume)
    (clip_dir / 'picked.json').write_text(json.dumps(picked, indent=1))
    shown = [(h, c) for h, c, ok in zip(picked, clips, done) if ok]
    (clip_dir / 'notes.md').write_text(notes(shown, names_of, CARD_SECONDS if args.title else 0))
    logger.info(f'Wrote {args.out} with {sum(done)} of {len(picked)} clips')
