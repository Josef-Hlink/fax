#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stats of a head-to-head between two agents, from its replays: who won, by how much, and how,
per game and summed up per agent. The players are named by the directory a replay is in,
`<p1>-v-<p2>` (see montage.py), and every replay below the given directory counts.

Writes JSON with the games and the summary, for a report.
"""

import argparse
import json
import math
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger

from fax.config import get_cfg_defaults
from fax.eval.highlights import (
    STAGE_EDGE,
    _player_arrays,
    combos,
    find_highlights,
    move_names,
    read_game,
)
from fax.utils.runs import log_eval

SELF_DESTRUCT_FRAMES = 300  # a death with no hit this long before it is nobody's kill


def names_from_path(
    file: Path, alias: Dict[str, str], names: Optional[List[str]]
) -> Optional[List[str]]:
    """Names of player 1 and 2: from a directory called `<p1>-v-<p2>`, else as given."""
    for parent in file.parents:
        if '-v-' in parent.name:
            names = parent.name.split('-v-', 1)
            break
    return None if names is None else [alias.get(n, n) for n in names]


def rising(mask: np.ndarray) -> int:
    """How often `mask` goes from False to True."""
    return int(np.count_nonzero(mask[1:] & ~mask[:-1]))


def game_stats(job: tuple) -> Optional[Dict[str, Any]]:
    """The stats of one replay, or None when it cannot be read or the game was cut off."""
    file, alias, given = job
    names = names_from_path(file, alias, given)
    game = read_game(file)
    if game is None or names is None:
        return None
    players = [_player_arrays(port) for port in game.frames.ports]
    final_stocks = [int(p['stocks'][-1]) for p in players]
    if min(final_stocks) != 0:
        return None  # the emulator stopped mid-game
    n_frames = len(players[0]['percent'])
    edge = STAGE_EDGE.get(int(game.start.stage), 68.4)
    winner = 0 if final_stocks[1] == 0 else 1
    deaths = [np.flatnonzero(np.diff(p['stocks']) < 0) + 1 for p in players]
    hits_on = [np.flatnonzero(np.diff(p['percent']) > 0) + 1 for p in players]

    def unforced(death: int, hits: np.ndarray) -> bool:
        return not np.any((hits > death - SELF_DESTRUCT_FRAMES) & (hits < death))

    first_death = min(((int(d[0]), i) for i, d in enumerate(deaths) if len(d)), default=None)

    # the biggest lead in stocks the loser ever had: a comeback when it was 2 or more
    lead = players[1 - winner]['stocks'].astype(int) - players[winner]['stocks'].astype(int)

    kinds = Counter((h.attacker, h.kind) for h in find_highlights(file))
    stats: Dict[str, Any] = {
        'file': file.as_posix(),
        # the eval job it came from: r01, r02, ... (see jdh/bin queues)
        'run': next((p.name for p in file.parents if re.fullmatch(r'r\d+', p.name)), ''),
        'names': names,
        'winner': names[winner],
        'winner_port': winner,
        'stocks_left': int(players[winner]['stocks'][-1]),
        'minutes': round(n_frames / 60 / 60, 2),
        'first_blood': names[1 - first_death[1]] if first_death else None,
        'comeback': int(lead.max()) >= 2,
        'players': [],
    }
    for a, v in ((0, 1), (1, 0)):
        attacker, victim = players[a], players[v]
        hit_frames = hits_on[v]
        kills, kill_moves, kill_percents = 0, [], []
        for death in deaths[v]:
            if unforced(death, hit_frames):
                continue
            kills += 1
            last_hit = int(hit_frames[hit_frames < death][-1])
            kill_moves.append(move_names(attacker, [last_hit])[0])
            kill_percents.append(round(float(victim['percent'][death - 1]), 1))
        openings = [c.hits for c in combos(attacker, victim, edge)]
        damage = float(np.clip(np.diff(victim['percent']), 0, None).sum())
        pre = game.frames.ports[a].leader.pre
        buttons = np.asarray(pre.buttons_physical.to_numpy(), dtype=np.int64)
        presses = sum(rising((buttons >> bit & 1).astype(bool)) for bit in range(16))
        l_cancel = np.asarray(game.frames.ports[a].leader.post.l_cancel.to_numpy())
        l_cancel = np.nan_to_num(l_cancel.astype(np.float32)).astype(np.int32)
        offstage = (np.abs(attacker['x']) > edge) | (attacker['y'] < -5)
        stats['players'].append(
            {
                'name': names[a],
                'port': a + 1,
                'costume': int(game.start.players[a].costume),
                'won': a == winner,
                'kills': kills,
                'self_destructs': sum(unforced(death, hits_on[a]) for death in deaths[a]),
                'kill_moves': kill_moves,
                'kill_percents': kill_percents,
                'damage': round(damage, 1),
                'openings': len(openings),
                'longest_string': max((len(move_names(attacker, s)) for s in openings), default=0),
                'presses_per_min': round(presses / (n_frames / 3600), 1),
                'l_cancels': [rising(l_cancel == 1), rising(l_cancel == 2)],
                'offstage': round(float(offstage.mean()), 3),
                'highlights': {kind: n for (who, kind), n in kinds.items() if who == a},
            }
        )
    return stats


def wilson(wins: int, n: int, z: float = 1.96) -> List[float]:
    """The 95% interval of a win rate."""
    if n == 0:
        return [0.0, 1.0]
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def summarise(games: List[Dict[str, Any]]) -> Dict[str, Any]:
    names = sorted({n for g in games for n in g['names']})
    summary: Dict[str, Any] = {'games': len(games), 'agents': {}}
    for name in names:
        mine = [(g, next(p for p in g['players'] if p['name'] == name)) for g in games]
        wins = sum(g['winner'] == name for g, _ in mine)
        by_seat = {}
        for port in (1, 2):
            seat = [(g, p) for g, p in mine if p['port'] == port]
            seat_wins = sum(p['won'] for _, p in seat)
            by_seat[port] = {
                'wins': seat_wins,
                'games': len(seat),
                'ci': wilson(seat_wins, len(seat)),
            }
        won = [g for g, p in mine if p['won']]
        n = max(1, len(mine))
        kill_moves = Counter(m for _, p in mine for m in p['kill_moves'])
        kill_percents = [k for _, p in mine for k in p['kill_percents']]
        openings = sum(p['openings'] for _, p in mine)
        kills = sum(p['kills'] for _, p in mine)
        damage = sum(p['damage'] for _, p in mine)
        minutes = sum(g['minutes'] for g, _ in mine)
        l_ok = sum(p['l_cancels'][0] for _, p in mine)
        l_all = l_ok + sum(p['l_cancels'][1] for _, p in mine)
        highlights = Counter()
        for _, p in mine:
            highlights.update(p['highlights'])
        summary['agents'][name] = {
            'wins': wins,
            'games': len(mine),
            'win_rate': round(wins / n, 4),
            'ci': wilson(wins, len(mine)),
            'by_port': by_seat,
            'stocks_left_when_winning': dict(
                sorted(Counter(g['stocks_left'] for g in won).items())
            ),
            'first_blood': sum(g['first_blood'] == name for g, _ in mine),
            'won_after_first_blood': sum(
                g['first_blood'] == name and g['winner'] == name for g, _ in mine
            ),
            'comebacks': sum(g['comeback'] and g['winner'] == name for g, _ in mine),
            'kills': kills,
            'self_destructs': sum(p['self_destructs'] for _, p in mine),
            'kill_moves': dict(kill_moves.most_common()),
            'kill_percent_median': float(np.median(kill_percents)) if kill_percents else None,
            'damage_per_min': round(damage / max(minutes, 1e-9), 1),
            'openings_per_kill': round(openings / max(kills, 1), 2),
            'damage_per_opening': round(damage / max(openings, 1), 1),
            'neutral_wins': openings,
            'longest_string': max((p['longest_string'] for _, p in mine), default=0),
            'presses_per_min': round(float(np.mean([p['presses_per_min'] for _, p in mine])), 1),
            'l_cancel_rate': round(l_ok / l_all, 3) if l_all else None,
            'offstage': round(float(np.mean([p['offstage'] for _, p in mine])), 3),
            'highlights': dict(highlights.most_common()),
        }
    total_openings = sum(a['neutral_wins'] for a in summary['agents'].values())
    for a in summary['agents'].values():
        a['neutral_win_share'] = round(a['neutral_wins'] / max(total_openings, 1), 4)
    summary['minutes'] = {
        'median': float(np.median([g['minutes'] for g in games])),
        'mean': round(float(np.mean([g['minutes'] for g in games])), 2),
    }
    runs: Dict[str, Dict[str, int]] = {}
    for g in games:
        runs.setdefault(g['run'], Counter())[g['winner']] += 1
    summary['by_run'] = {r: dict(c) for r, c in sorted(runs.items())}
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replays', type=Path, help='Directory with .slp files (searched in depth).')
    parser.add_argument('--out', type=Path, required=True, help='JSON file to write to.')
    parser.add_argument('--alias', nargs='*', default=[], help='short=long, such as E=everyfox-2k.')
    parser.add_argument(
        '--names', nargs=2, default=None, help='Names of player 1 and 2 where no directory says.'
    )
    parser.add_argument('--n-workers', type=int, default=8, help='Replays to read at once.')
    parser.add_argument(
        '--wandb',
        nargs=2,
        metavar=('A', 'B'),
        help='Log the result as an eval run in the line of A, A and B being the names of the two '
        'agents here (after --alias) and run or run/checkpoint names, as in rl-marth-100/'
        'rl-marth-100-i0100: alias the directory names to them.',
    )
    args = parser.parse_args()
    alias = dict(a.split('=', 1) for a in args.alias)

    files = sorted(args.replays.glob('**/*.slp'))
    with ProcessPoolExecutor(args.n_workers) as pool:
        games = [
            g
            for g in pool.map(game_stats, [(f, alias, args.names) for f in files], chunksize=8)
            if g
        ]
    logger.info(f'{len(games)} finished games in {len(files)} replays')
    summary = summarise(games)
    for name, a in summary['agents'].items():
        logger.info(f'{name}: {a["wins"]}/{a["games"]} ({a["win_rate"]:.1%}, 95% {a["ci"]})')
    args.out.write_text(json.dumps({'summary': summary, 'games': games}, indent=1))
    if args.wandb:
        log_eval(get_cfg_defaults().paths.weights, 'dolphin', *args.wandb, summary)
