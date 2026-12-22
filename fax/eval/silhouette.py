#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ruff: noqa: E501

"""
Draw a recorded simulator game (fax/rl/record.py) as an mp4: the stage and both characters as
flat outlines, one per animation frame, with percents, stocks and the clock. No Dolphin needed.

    python fax/eval/silhouette.py games.npz out.mp4 [--lane 12] [--start 0 --seconds 60]

The outlines are Slippi Lab's (github.com/frankborden/slippilab, MIT), fetched once into
data/slippilab. Any character it has can be drawn, on the six legal stages. Not in a recording,
so approximate: the angle of a firefox (taken from its movement), a shield's tilt and size, and
Fountain of Dreams' side platforms, which are drawn where they start. Lasers and other
projectiles, and characters while thrown (the last pose is held), are missing.
"""

import argparse
import json
import math
import re
import subprocess
import urllib.request
import zipfile
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import melee
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fax.rl.sim import ZERO_INDEXED
from fax.utils.cast import CAST
from fax.utils.constants import MELEE_CHARACTER_IDS, MELEE_STAGE_IDS

Point = Tuple[float, float]

REPO = 'https://raw.githubusercontent.com/frankborden/slippilab/main/'
ASSETS = Path(__file__).resolve().parents[2] / 'data' / 'slippilab'
FILES = {'FX': 'fox', 'FL': 'falco', 'CF': 'captainFalcon', 'MT': 'marth', 'SK': 'sheik', 'PC': 'peach', 'JP': 'jigglypuff',
         'SM': 'samus', 'LG': 'luigi', 'IC': 'iceClimbers', 'GN': 'ganondorf', 'DR': 'doctorMario', 'PK': 'pikachu', 'YS': 'yoshi',
         'DK': 'donkeyKong', 'LK': 'link', 'NS': 'ness', 'MR': 'mario', 'MW': 'mewtwo', 'GW': 'mrGameAndWatch', 'RY': 'roy',
         'BW': 'bowser', 'YL': 'youngLink', 'ZD': 'zelda', 'KB': 'kirby', 'PU': 'pichu'}  # fmt: skip
COLOURS = {'FX': '#ffa53a', 'FL': '#8fd0ff', 'CF': '#ff5a6e', 'MT': '#6680ff', 'SK': '#2fc4a0', 'PC': '#ffec5c',
           'JP': '#ff8fd8', 'MW': '#9b6bff'}  # fmt: skip
OTHER, SECOND = '#c4cbe0', '#39d0ff'  # a character without a colour; the second player of a ditto
NIGHT, STAGE, LINE, TEXT, MUTED = '#070a14', '#232b45', '#9da8c9', '#f0f3fc', '#9da8c9'

# the game's action IDs, and Slippi Lab's animation for the ones it leaves without
ACTION = [a.value for a in melee.Action]
STAND_IN = {
    'AttackS4Hi': 'AttackS4',
    'AttackS4HiS': 'AttackS4',
    'AttackS4Lw': 'AttackS4',
    'AttackS4LwS': 'AttackS4',
}

# ground outline, then platforms as (left, right, height), in game units
STAGES: Dict[str, Tuple[List[Point], List[Tuple[float, float, float]]]] = {
    'BATTLEFIELD': (
        [(-68.4, 0), (68.4, 0), (65, -6), (36, -19), (39, -21), (33, -25), (30, -29), (29, -35), (10, -40), (10, -30),
         (-10, -30), (-10, -40), (-29, -35), (-30, -29), (-33, -25), (-39, -21), (-36, -19), (-65, -6)],
        [(-57.6, -20, 27.2), (20, 57.6, 27.2), (-18.8, 18.8, 54.4)]),
    'DREAMLAND': (
        [(-76.5, -11), (-77.25, 0), (77.25, 0), (76.5, -11), (65.75, -36), (-65.75, -36)],
        [(-61.393, -31.725, 30.142), (31.704, 63.075, 30.243), (-19.018, 19.017, 51.425)]),
    'FINAL_DESTINATION': (
        [(-85.6, 0), (85.6, 0), (85.6, -10), (65, -20), (65, -30), (60, -47), (50, -55), (45, -56), (-45, -56), (-50, -55),
         (-60, -47), (-65, -30), (-65, -20), (-85.6, -10)], []),
    'YOSHIS_STORY': (
        [(-54, -91), (-54, -47), (-53, -46), (-53, -31), (-54, -30), (-54, -28), (-53, -27), (-53, -12), (-54, -11), (-55, -8),
         (-56, -7), (-56, -3.5), (-39, 0), (39, 0), (56, -3.5), (56, -7), (55, -8), (54, -11), (53, -12), (53, -27), (54, -28),
         (54, -30), (53, -31), (53, -46), (54, -47), (54, -91)],
        [(-59.5, -28, 23.45), (28, 59.5, 23.45), (-15.75, 15.75, 42)]),
    'FOUNTAIN_OF_DREAMS': (
        [(-63.33, 0.62), (-53.5, 0.62), (-51, 0), (51, 0), (53.5, 0.62), (63.33, 0.62), (63.35, -4.5), (59.33, -15), (56.9, -19.5),
         (55, -27), (52, -32), (48, -38), (41, -42), (19, -49.5), (13, -54.5), (10, -62), (8.8, -72), (8.8, -150), (-8.8, -150),
         (-8.8, -72), (-10, -62), (-13, -54.5), (-19, -49.5), (-41, -42), (-48, -38), (-52, -32), (-55, -27), (-56.9, -19.5),
         (-59.33, -15), (-63.35, -4.5)],
        [(-49.5, -21, 16.125), (21, 49.5, 22.125), (-14.25, 14.25, 42.75)]),
    'POKEMON_STADIUM': (
        [(87.75, 0), (87.75, -4), (73.75, -15), (73.75, -17.75), (60, -17.75), (60, -38), (15, -60), (15, -112), (-15, -112),
         (-15, -60), (-60, -38), (-60, -17.75), (-73.75, -17.75), (-73.75, -15), (-87.75, -4), (-87.75, 0)],
        [(-55, -25, 25), (25, 55, 25)]),
}  # fmt: skip


def asset(path: str) -> Path:
    """A file of Slippi Lab's repo, fetched the first time."""
    out = ASSETS / Path(path).name
    if not out.exists():
        ASSETS.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix('.part')
        with urllib.request.urlopen(REPO + path, timeout=60) as r:
            part.write_bytes(r.read())
        part.rename(out)
    return out


_NUMBER = re.compile(r'[\s,]*([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)')
_FLAG = re.compile(r'[\s,]*([01])')
_SIZE = {'M': 2, 'L': 2, 'H': 1, 'V': 1, 'C': 6, 'S': 4, 'Q': 4, 'T': 2, 'A': 7, 'Z': 0}


def _numbers(args: str, command: str) -> List[float]:
    """A path command's numbers; an arc's two flags may run into the number after them."""
    out: List[float] = []
    i = 0
    while m := (_FLAG if command == 'A' and len(out) % 7 in (3, 4) else _NUMBER).match(args, i):
        out.append(float(m[1]))
        i = m.end()
    return out


def _arc(p: Point, a: List[float], q: Point, n: int = 6) -> List[Point]:
    """Points along an SVG arc from p to q; a: both radii, the tilt and the two flags."""
    rx, ry, tilt, large, sweep = abs(a[0]), abs(a[1]), math.radians(a[2]), a[3], a[4]
    if p == q or not rx or not ry:
        return [q]
    c, s = math.cos(tilt), math.sin(tilt)
    dx, dy = (p[0] - q[0]) / 2, (p[1] - q[1]) / 2
    x, y = c * dx + s * dy, -s * dx + c * dy
    grow = max(1.0, math.hypot(x / rx, y / ry))
    rx, ry = rx * grow, ry * grow
    off = (rx * y) ** 2 + (ry * x) ** 2
    m = math.sqrt(max(0.0, (rx * ry) ** 2 - off) / off) * (-1 if large == sweep else 1)
    cx, cy = m * rx * y / ry, -m * ry * x / rx
    t0, t1 = math.atan2((y - cy) / ry, (x - cx) / rx), math.atan2((-y - cy) / ry, (-x - cx) / rx)
    if sweep and t1 < t0:
        t1 += 2 * math.pi
    elif not sweep and t1 > t0:
        t1 -= 2 * math.pi
    ox, oy = c * cx - s * cy + (p[0] + q[0]) / 2, s * cx + c * cy + (p[1] + q[1]) / 2
    out = []
    for i in range(1, n + 1):
        t = t0 + (t1 - t0) * i / n
        u, v = rx * math.cos(t), ry * math.sin(t)
        out.append((ox + c * u - s * v, oy + s * u + c * v))
    return out


def polygons(d: str) -> List[List[Point]]:
    """An SVG path's subpaths as polygons, curves cut into short lines."""
    out: List[List[Point]] = []
    cur: List[Point] = []
    p = start = ctrl = (0.0, 0.0)
    before = ''
    for command, args in re.findall(r'([MLHVCSQTAZ])([^MLHVCSQTAZ]*)', d, re.I):
        kind, rel = command.upper(), command.islower()
        if kind == 'Z':
            out.append(cur)
            cur, p, before = [start], start, 'Z'
            continue
        v, size = _numbers(args, kind), _SIZE[kind]
        for i in range(0, len(v) - size + 1, size):
            a = v[i : i + size]
            o = p if rel else (0.0, 0.0)
            if kind == 'M' and i == 0:
                out.append(cur)
                p = start = (o[0] + a[0], o[1] + a[1])
                cur = [p]
                before = 'M'
                continue
            if kind in 'ML':
                q = (o[0] + a[0], o[1] + a[1])
                cur.append(q)
            elif kind == 'H':
                q = (o[0] + a[0], p[1])
                cur.append(q)
            elif kind == 'V':
                q = (p[0], o[1] + a[0])
                cur.append(q)
            elif kind == 'A':
                q = (o[0] + a[5], o[1] + a[6])
                cur += _arc(p, a, q)
            else:
                pts = [(o[0] + a[k], o[1] + a[k + 1]) for k in range(0, size, 2)]
                if kind in 'ST':  # the first control point mirrors the last curve's
                    smooth = before and before in ('CS' if kind == 'S' else 'QT')
                    pts.insert(0, (2 * p[0] - ctrl[0], 2 * p[1] - ctrl[1]) if smooth else p)
                ctrl, q = pts[-2], pts[-1]
                for t in (0.2, 0.4, 0.6, 0.8, 1.0):
                    b = [p, *pts]
                    while len(b) > 1:
                        b = [
                            ((1 - t) * m[0] + t * n[0], (1 - t) * m[1] + t * n[1])
                            for m, n in zip(b, b[1:])
                        ]
                    cur.append(b[0])
            p, before = q, kind
    out.append(cur)
    return [poly for poly in out if len(poly) > 2]


class Look:
    """One character's animations, by the game's action ID and the animation's frame."""

    def __init__(self, code: str) -> None:
        source = asset(f'src/viewer/characters/{FILES[code]}.ts').read_text()
        ids = asset('src/common/ids.ts').read_text().split('actionNameById')[1].split('];')[0]
        self.names = re.findall(r'^\s*"(\w+)",\s*// \d+, 0x', ids, re.M)
        self.animation = dict(re.findall(r'\["(\w+)", "(\w*)"\]', source)) | STAND_IN
        self.special = {int(a): b for a, b in re.findall(r'\[(\d+), "(\w+)"\]', source)}
        self.scale = float(re.search(r'scale: ([\d.]+)', source)[1])  # type: ignore[index]
        numbers = re.search(r'shieldOffset: \[([^\]]+)\]', source)[1]  # type: ignore[index]
        self.shield_at = [
            float(np.divide(*map(float, n.split('/')))) if '/' in n else float(n)
            for n in numbers.split(',')
        ]
        size = re.search(r'shieldSize: ([\d.]+) \* ([\d.]+)', source)
        self.shield_size = float(size[1]) * float(size[2]) if size else 12.0
        self.zip = zipfile.ZipFile(asset(f'public/zips/{FILES[code]}.zip'))
        self.files = set(self.zip.namelist())

    @lru_cache(maxsize=None)
    def frames(self, animation: str) -> List[str]:
        name = f'{animation}.json'
        return json.loads(self.zip.read(name)) if name in self.files else []

    def pose(self, action: int, frame: int) -> Tuple[str, Optional[str]]:
        """The animation's name and its outline (None: Slippi Lab has none; '': not on screen)."""
        name = self.names[action] if action < len(self.names) else ''
        animation = self.animation.get(name) or self.special.get(action) or name
        if name.startswith('Dead') or name == 'Sleep':
            return animation, ''
        frames = self.frames(animation)
        if not frames:
            return animation, None
        d = frames[max(0, frame) % len(frames)]
        return animation, frames[int(d[5:])] if d.startswith('frame') else d


def track(
    z: Any, lane: int, player: int, first: int, last: int
) -> Tuple[Look, str, List[Dict[str, Any]]]:
    """How to draw one player on every frame of [first, last): outline, place, turn, shield, shine."""
    internal = MELEE_CHARACTER_IDS[int(z['character'][first, lane, player])]
    code = next(c.code for c in CAST if c.internal == internal)
    look = Look(code)
    column = lambda k: z[k][:last, lane, player]  # noqa: E731
    action, counter, facing = column('action'), column('action_frame'), column('facing')
    x, y = column('position_x').astype(float), column('position_y').astype(float)
    percent, stock, shield = column('percent'), column('stock'), column('shield_strength')
    out: List[Dict[str, Any]] = []
    start, held = 0, ''
    for i in range(last):
        if i and (action[i] != action[i - 1] or counter[i] < counter[i - 1]):
            start = i
        if i < first:
            continue
        value = ACTION[action[i]]
        frame = int(counter[i]) - int(ZERO_INDEXED[internal, value])
        name, d = look.pose(value, frame)
        held = d = held if d is None else d
        # an animation that turns the character around shows it by itself; jumps and up-Bs don't
        face = (
            facing[i] if 'Jump' in name or name in ('SpecialHi', 'SpecialAirHi') else facing[start]
        )
        face = 1 if face > 0 else -1
        turn = 0.0
        if i and code in ('FX', 'FL') and value in (355, 356):
            turn = math.degrees(math.atan2(y[i] - y[i - 1], x[i] - x[i - 1])) - (
                0 if face > 0 else 180
            )
        elif i and name == 'DamageFlyRoll':
            turn = math.degrees(math.atan2(y[i] - y[i - 1], x[i] - x[i - 1])) - 90
        guard = name in ('GuardOn', 'Guard', 'GuardDamage')
        out.append({
            'shape': d, 'x': x[i], 'y': y[i], 'face': face, 'turn': turn,
            'shield': float(shield[i]) if guard else 0.0,
            'shine': code in ('FX', 'FL') and ('SpecialLw' in name or 'SpecialAirLw' in name),
            'percent': int(percent[i]), 'stock': int(stock[i]),
        })  # fmt: skip
    return look, code, out


def place(poly: List[Point], look: Look, s: Dict[str, Any]) -> np.ndarray:
    """An outline's polygon in game units: scaled, mirrored to the way it faces, turned, moved."""
    p = (np.asarray(poly) - 500) * np.array([0.1 * look.scale * s['face'], -0.1 * look.scale])
    if s['turn']:
        c, n = math.cos(math.radians(s['turn'])), math.sin(math.radians(s['turn']))
        p = (p - [0, 8]) @ np.array([[c, n], [-n, c]]) + [0, 8]
    return p + [s['x'], s['y']]


def hex_rgb(colour: str) -> Tuple[int, int, int]:
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


class Scene:
    """Draws frames of one game at twice the size, then halves them."""

    def __init__(self, args: argparse.Namespace) -> None:
        z = np.load(args.games)
        self.first = args.start * 60
        end = int(z['last'][args.lane]) + 1
        self.last = min(end, self.first + round(args.seconds * 60)) if args.seconds else end
        assert self.first < self.last, f'the game ends at {end / 60:.0f} s'
        self.stage = melee.Stage(MELEE_STAGE_IDS[int(z['stage'][args.lane])]).name
        self.players = [track(z, args.lane, p, self.first, self.last) for p in (0, 1)]
        codes = [p[1] for p in self.players]
        self.colours = [COLOURS.get(c, OTHER) for c in codes]
        if self.colours[0] == self.colours[1]:
            self.colours[1] = TEXT if codes[1] in ('FL', 'MT') else SECOND
        name = {c.code: c.name for c in CAST}
        self.names = args.names or [name[c] for c in codes]
        self.w, self.h = args.width * 2, args.width * 9 // 16 * 2
        self.font = lambda size: ImageFont.truetype(args.font, round(size * self.w / 1280))
        self.shapes = lru_cache(maxsize=4000)(polygons)

        # one still camera that holds the stage and wherever the game goes, short of the edges
        ground = STAGES[self.stage][0]
        on = [s for _, _, ss in self.players for s in ss if s['shape']]
        xs, ys = np.array([s['x'] for s in on]), np.array([s['y'] for s in on])
        reach = max(max(x for x, _ in ground) + 12, min(150, np.percentile(np.abs(xs), 99) + 10))
        low, high = (
            min(-34.0, max(-75, np.percentile(ys, 1) - 6)),
            max(72.0, min(120, np.percentile(ys, 99) + 20)),
        )
        self.k = min(self.w / (2 * reach), 0.86 * self.h / (high - low))
        self.cx, self.cy = self.w / 2, 0.86 * self.h + low * self.k
        self.back = Image.new('RGB', (self.w, self.h), NIGHT)
        draw = ImageDraw.Draw(self.back)
        draw.polygon([self.at(p) for p in ground], fill=STAGE)
        for x0, x1, y in STAGES[self.stage][1]:
            draw.line([self.at((x0, y)), self.at((x1, y))], fill=LINE, width=round(1.2 * self.k))

    def at(self, p: Any) -> Tuple[float, float]:
        return self.cx + p[0] * self.k, self.cy - p[1] * self.k

    def frame(self, i: int) -> bytes:
        im = self.back.copy()
        draw = ImageDraw.Draw(im, 'RGBA')
        if self.stage == 'YOSHIS_STORY':
            y, x0, x1 = melee.stages.randall_position(self.first + i)
            x0, x1 = (
                (max(x0, 56), x1) if x1 > 0 else (x0, min(x1, -56))
            )  # it passes behind the stage
            if x0 < x1:
                draw.line(
                    [self.at((x0, y)), self.at((x1, y))], fill=LINE, width=round(1.2 * self.k)
                )
        for (look, _, states), colour in zip(self.players, self.colours):
            s = states[i]
            rgb = hex_rgb(colour)
            if s['shape']:
                polys = [[self.at(q) for q in place(p, look, s)] for p in self.shapes(s['shape'])]
                # holes: a subpath inside another one is cut out (even-odd), on a mask of its box
                flat = np.concatenate([np.asarray(p) for p in polys])
                x0, y0 = np.floor(flat.min(0)).astype(int) - 4
                x1, y1 = np.ceil(flat.max(0)).astype(int) + 4
                mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
                for p in polys:
                    one = Image.new('1', (x1 - x0, y1 - y0))
                    ImageDraw.Draw(one).polygon([(a - x0, b - y0) for a, b in p], fill=1)
                    mask ^= np.asarray(one)
                    draw.line([*p, p[0]], fill=NIGHT, width=7, joint='curve')
                im.paste(rgb, (int(x0), int(y0)), Image.fromarray(mask))
            if s['shield']:
                x, y = self.at((s['x'] + look.shield_at[0] * s['face'], s['y'] + look.shield_at[1]))
                r = look.shield_size * (0.15 + 0.85 * s['shield'] / 60) * self.k
                draw.ellipse([x - r, y - r, x + r, y + r], fill=(*rgb, 110))
            if s['shine']:
                x, y = self.at((s['x'], s['y'] + look.shield_at[1] * 0.75))
                r = 6 * self.k
                six = [
                    (x + r * math.sin(a), y - r * math.cos(a)) for a in np.arange(7) * math.pi / 3
                ]
                draw.line(six, fill=(*hex_rgb(TEXT), 255), width=round(1.4 * self.k), joint='curve')
        self.hud(draw, i)
        return im.reduce(2).tobytes()

    def hud(self, draw: ImageDraw.ImageDraw, i: int) -> None:
        u = self.w / 1280
        left = max(0, 8 * 3600 - self.first - i) / 60
        draw.text(
            (self.w / 2, 24 * u),
            f'{int(left // 60)}:{int(left % 60):02d}',
            font=self.font(30),
            fill=TEXT,
            anchor='ma',
        )
        for p, ((_, _, states), colour) in enumerate(zip(self.players, self.colours)):
            x, y, s = self.w * (0.3 if p == 0 else 0.7), self.h - 96 * u, states[i]
            draw.text((x, y), f'{s["percent"]}%', font=self.font(40), fill=colour, anchor='ma')
            draw.text((x, y + 48 * u), self.names[p], font=self.font(19), fill=MUTED, anchor='ma')
            for k in range(s['stock']):
                cx = x + (k - (s['stock'] - 1) / 2) * 16 * u
                draw.ellipse([cx - 5 * u, y - 14 * u, cx + 5 * u, y - 4 * u], fill=colour)


_scene: Optional[Scene] = None


def _start(args: argparse.Namespace) -> None:
    global _scene
    _scene = Scene(args)


def _frame(i: int) -> bytes:
    assert _scene is not None
    return _scene.frame(i)


def render(args: argparse.Namespace) -> None:
    scene = Scene(args)
    n = scene.last - scene.first
    size = f'{scene.w // 2}x{scene.h // 2}'
    command = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', size, '-r', '60', '-i', '-',
               '-c:v', 'libx264', '-crf', '20', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
               args.out.as_posix()]  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert ffmpeg.stdin is not None
    with Pool(args.n_workers, _start, (args,)) as pool:
        frames: Iterator[bytes] = pool.imap(_frame, range(n), chunksize=16)
        for frame in frames:
            ffmpeg.stdin.write(frame)
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit('ffmpeg failed')
    print(
        f'{args.out}: {n / 60:.0f} s of {" v ".join(scene.names)} on {scene.stage.title().replace("_", " ")}'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    parser.add_argument('games', type=Path, help='A recording of fax/rl/record.py.')
    parser.add_argument('out', type=Path)
    parser.add_argument('--lane', type=int, default=0, help='Which of the recorded games.')
    parser.add_argument('--start', type=int, default=0, help='Seconds into the game.')
    parser.add_argument('--seconds', type=float, default=0, help='How long (0: to the end).')
    parser.add_argument('--names', nargs=2, help="Instead of the characters' names, in port order.")
    parser.add_argument('--width', type=int, default=1280, help='In pixels; the picture is 16:9.')
    parser.add_argument('--n-workers', type=int, default=6)
    font = subprocess.run(
        ['fc-match', '-f', '%{file}', 'DejaVu Sans:bold'], capture_output=True, text=True
    ).stdout
    parser.add_argument('--font', default=font)
    render(parser.parse_args())


if __name__ == '__main__':
    main()
