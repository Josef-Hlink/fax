#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Elo ratings for every agent that has played a head-to-head in the simulator (the JSON logs
fax/rl/simeval.py writes with --out), fitted at once over all games (Bradley–Terry, by maximum
likelihood), so the order games were played in doesn't matter. On the usual Elo scale: 400 points
apart, the stronger agent wins 10 games to 1.

- **Agents** keep their character (a cross-character game is just another game) and are named
  like simeval's arguments, shortened: a run's own weights by the run (`masterfox-100`), other
  checkpoints by their weights name (`rl-r512-i6500`).
- **`-last` weights** are resolved to the checkpoint they were when the game was played, from the
  log's start (`started`, or its mtime less the games' length) and the checkpoints' mtimes.
- **Old names** from before the 15 Dec renaming are mapped to the current ones (RENAMED).
- **Whitewashes:** every pair counts half a win each way, so a 1024–0 result gives about 1,300
  points instead of infinity; read the rating gap over such a pair as a floor.
- **Intervals** (95%) come from replaying each pair's results by its observed win rate.
- **Anchor:** --anchor gives one agent a fixed rating (masterfox-2k at 1500 by default).

Ratings only compare well between agents linked by games, ideally against each other: a long
chain of self-play checkpoints, each beating the last, inflates its top end.

    python -m fax.eval.elo                      # every sim log in data/logs
    python -m fax.eval.elo data/logs/rr-*.json  # only these
    python -m fax.eval.elo --exclude 'sim-h2h-e-v-m*' --out data/logs/elo.json
"""

import argparse
import fnmatch
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from fax.config import get_cfg_defaults

# Names in logs from before the 15 Dec renaming (the vault keeps the full list).
RENAMED = {
    'rl-masterfox-slide-1': 'rl-overnight-5h',
    'rl-masterfox-1': 'rl-pilot-2048',
    'masterfox-slide-bf16': 'masterfox-slide',
    'masterfox-slide-1': 'masterfox-slide-tf32',
    'everyfox-slide-1': 'everyfox-slide',
}

# A checkpoint saved within this many seconds of `-last` is the same weights.
SAME_SAVE = 120


def checkpoints(weights: Path, run: str) -> List[Tuple[float, str]]:
    """(mtime, weights name) of a run's numbered checkpoints, oldest first."""
    found = []
    for p in (weights / run).glob(f'{run}-i[0-9]*.pth'):
        if re.fullmatch(rf'{re.escape(run)}-i\d+', p.stem):
            found.append((p.stat().st_mtime, p.stem))
    return sorted(found)


def canonical(agent: str, started: float, weights: Path) -> str:
    """An agent's name as in the ratings, `-last` resolved to the checkpoint it was at `started`."""
    run, _, name = agent.partition('/')
    name = name or run
    if run in RENAMED:
        name = RENAMED[run] + name[len(run) :] if name.startswith(run) else name
        run = RENAMED[run]
    if name == f'{run}-last':
        last = weights / run / f'{name}.pth'
        saves = checkpoints(weights, run)
        if last.exists() and last.stat().st_mtime <= started:
            # Not changed since the game: the run's final weights, unless a checkpoint holds them.
            if saves and last.stat().st_mtime - saves[-1][0] <= SAME_SAVE:
                return saves[-1][1]
            return run
        before = [n for t, n in saves if t <= started]
        if before:
            return before[-1]
        return run  # weights gone: the run's final word
    return run if name == run else name


def load(
    paths: List[Path], weights: Path
) -> Tuple[Dict[Tuple[str, str], List[int]], Dict[str, List[str]]]:
    """Wins per ordered pair (a, b) -> [a's wins, b's wins], and the logs each pair came from."""
    results: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])
    sources: Dict[str, List[str]] = defaultdict(list)
    for path in paths:
        try:
            log = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(log, dict) or not log.get('games') or 'port1' not in log['games'][0]:
            continue  # not a simeval log (Dolphin logs have per-game names)
        summary = log['summary']
        names = list(summary['agents'])
        if len(names) != 2:
            continue
        wins = [sum(g['winner'] == i for g in log['games']) for i in (0, 1)]
        assert wins[0] == summary['agents'][names[0]]['wins'], f'{path}: winners out of order'
        started = summary.get('started')
        if started is None:
            fps = summary.get('frames_per_second') or 1
            started = path.stat().st_mtime - sum(g['frames'] for g in log['games']) / fps
        a, b = (canonical(n, started, weights) for n in names)
        if a == b:
            continue
        key, w = ((a, b), wins) if a < b else ((b, a), wins[::-1])
        results[key][0] += w[0]
        results[key][1] += w[1]
        sources[f'{key[0]} v {key[1]}'].append(path.name)
    return dict(results), dict(sources)


def fit(
    agents: List[str], results: Mapping[Tuple[str, str], Sequence[float]], prior: float = 0.5
) -> np.ndarray:
    """
    Bradley–Terry ratings by maximum likelihood, `prior` wins added to each side of every pair;
    on the Elo scale, centred on 0.
    """
    from scipy.optimize import minimize

    index = {a: i for i, a in enumerate(agents)}
    i = np.array([index[a] for a, _ in results])
    j = np.array([index[b] for _, b in results])
    wi = np.array([w[0] for w in results.values()], dtype=float) + prior
    wj = np.array([w[1] for w in results.values()], dtype=float) + prior

    def loss(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        d = theta[i] - theta[j]
        # -log P(i beats j) = log(1 + e^-d), stably
        nll = (wi * np.logaddexp(0, -d) + wj * np.logaddexp(0, d)).sum() + 1e-6 * (theta**2).sum()
        p = 1 / (1 + np.exp(-d))
        g = -(wi * (1 - p) - wj * p)
        grad = np.bincount(i, g, len(agents)) - np.bincount(j, g, len(agents)) + 2e-6 * theta
        return nll, grad

    theta = minimize(
        loss, np.zeros(len(agents)), jac=True, method='L-BFGS-B', options={'gtol': 1e-9}
    ).x
    return 400 / math.log(10) * (theta - theta.mean())


def components(agents: List[str], pairs: List[Tuple[str, str]]) -> List[List[str]]:
    """Groups of agents linked by games, largest first."""
    parent = {a: a for a in agents}

    def root(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        parent[root(a)] = root(b)
    groups: Dict[str, List[str]] = defaultdict(list)
    for a in agents:
        groups[root(a)].append(a)
    return sorted(groups.values(), key=len, reverse=True)


def ratings(
    results: Dict[Tuple[str, str], List[int]],
    anchor: Tuple[str, float],
    boot: int = 500,
    seed: int = 0,
) -> List[Dict]:
    """One row per agent of the anchor's group, best first: rating, 95% interval, games, score."""
    agents = sorted({a for pair in results for a in pair})
    groups = components(agents, list(results))
    group = next((g for g in groups if anchor[0] in g), groups[0])  # the anchor's, else the largest
    agents = sorted(group)
    results = {k: v for k, v in results.items() if k[0] in group}
    name, value = anchor
    if name not in group:
        print(f'{name} played none of these: their mean is set to {value:.0f}')

    def anchored(r: np.ndarray) -> np.ndarray:
        return r - (r[agents.index(name)] if name in group else r.mean()) + value

    elo = anchored(fit(agents, results))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        resampled = {}
        for k, (wa, wb) in results.items():
            n = wa + wb
            wa2 = rng.binomial(n, (wa + 0.5) / (n + 1))
            resampled[k] = [wa2, n - wa2]
        draws.append(anchored(fit(agents, resampled)))
    lo, hi = elo, elo
    if draws:
        # a resample gets the prior a second time, which pulls lopsided pairs together and every
        # rating towards the anchor: the spread is right, its centre is not, so centre it on elo
        spread = np.array(draws) - np.median(draws, axis=0)
        lo, hi = elo + np.percentile(spread, [2.5, 97.5], axis=0)

    played: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    opponents: Dict[str, set] = defaultdict(set)
    for (a, b), (wa, wb) in results.items():
        played[a][0] += wa
        played[a][1] += wa + wb
        played[b][0] += wb
        played[b][1] += wa + wb
        opponents[a].add(b)
        opponents[b].add(a)
    rows = [
        {
            'agent': a,
            'elo': round(float(elo[i])),
            'ci': [round(float(lo[i])), round(float(hi[i]))],
            'games': played[a][1],
            'score': round(played[a][0] / played[a][1], 3),
            'opponents': len(opponents[a]),
        }
        for i, a in enumerate(agents)
    ]
    left_out = [a for g in groups if g is not group for a in g]
    if left_out:
        print(f'not linked to the others by any game, left out: {", ".join(sorted(left_out))}')
    return sorted(rows, key=lambda r: -r['elo'])


def surprises(rows: List[Dict], results: Mapping[Tuple[str, str], Sequence[int]]) -> List[Dict]:
    """Pairs whose results the ratings fit worst, by how far off in standard errors, worst first."""
    elo = {r['agent']: r['elo'] for r in rows}
    out = []
    for (a, b), (wa, wb) in results.items():
        if a not in elo or b not in elo:
            continue
        n = wa + wb
        expected = 1 / (1 + 10 ** ((elo[b] - elo[a]) / 400))
        off = (wa - n * expected) / math.sqrt(n * expected * (1 - expected) + 0.25)
        out.append(
            {
                'a': a,
                'b': b,
                'games': n,
                'won': round(wa / n, 3),
                'expected': round(expected, 3),
                'z': round(off, 1),
            }
        )
    return sorted(out, key=lambda x: -abs(x['z']))


def table(rows: List[Dict]) -> str:
    width = max(len(r['agent']) for r in rows)
    head = ('', 'agent', 'elo', '95% interval', 'games', 'score', 'opp')
    lines = ['{:>3} {:<{w}} {:>5}  {:>13} {:>6} {:>6} {:>4}'.format(*head, w=width)]
    for k, r in enumerate(rows, 1):
        ci = f'{r["ci"][0]}–{r["ci"][1]}'
        cells = (k, r['agent'], r['elo'], ci, r['games'], r['score'], r['opponents'])
        lines.append('{:>3} {:<{w}} {:>5}  {:>13} {:>6} {:>6.1%} {:>4}'.format(*cells, w=width))
    return '\n'.join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        'logs', nargs='*', type=Path, help='simeval logs (default: every JSON in data/logs)'
    )
    parser.add_argument(
        '--exclude', action='append', default=[], help='leave out logs whose name matches'
    )
    parser.add_argument(
        '--anchor', default='masterfox-2k=1500', help='agent=rating to fix (masterfox-2k=1500)'
    )
    parser.add_argument(
        '--boot', type=int, default=500, help='resamples for the intervals (0: none)'
    )
    parser.add_argument(
        '--out', type=Path, help='write the ratings and the pairs behind them as JSON'
    )
    args = parser.parse_args(argv)

    cfg = get_cfg_defaults()
    paths = args.logs or sorted(Path(cfg.paths.logs).glob('*.json'))
    paths = [p for p in paths if not any(fnmatch.fnmatch(p.name, x) for x in args.exclude)]
    results, sources = load(paths, Path(cfg.paths.weights))
    if not results:
        raise SystemExit('no simulator head-to-heads found')
    name, _, value = args.anchor.partition('=')
    rows = ratings(results, (name, float(value or 1500)), boot=args.boot)
    print(table(rows))
    worst = surprises(rows, results)
    print('worst fits (a won, the ratings expect):')
    for x in worst[:5]:
        print(
            f'  {x["a"]} v {x["b"]}: {x["won"]:.1%} of {x["games"]}, expected {x["expected"]:.1%}'
        )
    used = len({log for logs in sources.values() for log in logs})
    print(f'{sum(sum(v) for v in results.values())} games, {len(results)} pairs, from {used} logs')
    if args.out:
        pairs = [
            {'a': a, 'b': b, 'wins': w, 'logs': sources[f'{a} v {b}']}
            for (a, b), w in sorted(results.items())
        ]
        args.out.write_text(
            json.dumps(
                {'anchor': args.anchor, 'ratings': rows, 'pairs': pairs, 'fit': worst}, indent=1
            )
        )


if __name__ == '__main__':
    main()
