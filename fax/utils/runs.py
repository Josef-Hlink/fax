# -*- coding: utf-8 -*-

"""
What wandb gets to know of a run, alike for every kind. Every new run goes to one project, with
its kind as the job type (imitation, slide, rl, eval) and its line as the group: the imitation
run an agent descends from, so an RL run and its evals sit with the run they started from.
Runs started before this keep their old project (fax26, fax26-rl) when they resume.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from fax.utils.cast import learner, learns_fox, set_name

PROJECT = os.environ.get('WANDB_PROJECT', 'fax26-cast')
OLD_IMITATION_PROJECT = 'fax26'  # where the runs before PROJECT went, when their records lack it


def weights_file(weights: Path, agent: str) -> Path:
    """An agent's weights: <run> is the run's own, <run>/<name> one of its checkpoints."""
    run, _, name = agent.partition('/')
    return weights / run / f'{name or run}.pth'


def run_of(agent: str) -> str:
    """The run an agent (<run> or <run>/<checkpoint>) is from."""
    return agent.partition('/')[0]


def run_info(weights: Path, run: str) -> Dict[str, Any]:
    """The run.json of the run `run` in the weights folder: {} for one without it."""
    path = weights / run / 'run.json'
    return json.loads(path.read_text()) if path.exists() else {}


def line_of(weights: Path, run: str) -> str:
    """
    The line of a run: its group; for a run from before groups, the line of the agent it was
    finetuned from or started RL from, or its own name.
    """
    info = run_info(weights, run)
    if info.get('group'):
        return info['group']
    parent = info.get('finetuned_from') or info.get('rl', {}).get('start')
    return line_of(weights, parent) if parent and parent != run else run


def character_of(matchup: Optional[str]) -> Optional[str]:
    """The code of the character a set learns from: FX for the Fox sets, None for XvA and XvX."""
    if matchup is None:
        return None
    found = learner(matchup)
    if found is not None:
        return found.code
    return 'FX' if learns_fox(matchup) else None


def summary_fields(matchup: Optional[str], group: str, **more: Any) -> Dict[str, Any]:
    """Fields every run puts at the top of its wandb config, to filter and group runs by."""
    matchup = set_name(matchup) if matchup else None
    return {'character': character_of(matchup), 'matchup': matchup, 'group': group, **more}


def log_eval(weights: Path, where: str, a: str, b: str, summary: Dict[str, Any], **config: Any):
    """
    A head-to-head of `a` against `b` (run or run/checkpoint names, as simeval takes them) as an
    eval run in a's line: who played and where (sim or dolphin) in its config, the outcome in its
    summary, so wandb shows each agent's results next to the runs that made it.
    """
    import wandb

    group = line_of(weights, a.partition('/')[0])
    run = wandb.init(
        project=PROJECT,
        job_type='eval',
        group=group,
        name=f'{a} v {b} ({where})',
        config={'a': a, 'b': b, 'where': where, 'group': group, **config},
    )
    out: Dict[str, Any] = {
        'games': summary['games'],
        'minutes_median': summary.get('minutes', {}).get('median'),
    }
    for role, name in (('a', a), ('b', b)):
        agent = summary['agents'][name]
        for key in ('wins', 'win_rate', 'damage_per_min'):
            out[f'{role}/{key}'] = agent.get(key)
        out[f'{role}/ci_low'], out[f'{role}/ci_high'] = agent['ci']
    run.summary.update(out)
    run.finish()
