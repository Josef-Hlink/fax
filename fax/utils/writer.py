# -*- coding: utf-8 -*-

from typing import Dict, Optional

import wandb
from fax.config import CFG
from fax.utils.runs import PROJECT, summary_fields


class WandbWriter:
    """Logging results to Weight and Biases.

    ### Args:
    `Config` cfg: full configuration of the experiment.
    `str` run_id: id of an earlier run to continue (on resuming from a checkpoint).
    `str` project: the project of that run; a new run goes to PROJECT.
    An imitation run starts a line of agents: it is its own group (see runs.py).
    """

    def __init__(
        self, cfg: CFG, run_name: str, run_id: Optional[str] = None, project: Optional[str] = None
    ) -> None:
        config = cfg.to_dict() | summary_fields(cfg.training.matchup, run_name)
        common = dict(name=run_name, config=config, job_type='imitation', group=run_name)
        if run_id is None:
            self.run = wandb.init(project=PROJECT, **common)
            self.first_step = 0
        else:
            self.run = wandb.init(project=project or PROJECT, id=run_id, resume='must', **common)
            # the run already holds the steps below this one, logged before it stopped
            self.first_step = self.run.step
        return

    @property
    def run_id(self) -> Optional[str]:
        return self.run.id

    @property
    def project(self) -> Optional[str]:
        return self.run.project

    def log(self, data: Dict, step: Optional[int], commit=False) -> None:
        """Log results to wandb. A resumed run skips the steps it already holds."""
        if step is not None and step < self.first_step:
            return
        self.run.log(data, step=step, commit=commit)
        return

    def update_summary(self, data: Dict) -> None:
        """Log summary to wandb."""
        self.run.summary.update(data)
        return

    def finish(self) -> None:
        """Finish wandb run."""
        # push any remaining data to wandb by comitting an empty log
        self.run.log({}, commit=True)
        self.run.finish()
        return


class DummyWriter:
    """Dummy writer that does nothing."""

    def __init__(
        self, cfg: CFG, run_name: str, run_id: Optional[str] = None, project: Optional[str] = None
    ) -> None:
        _ = cfg, run_name, run_id, project
        return

    @property
    def run_id(self) -> Optional[str]:
        return None

    @property
    def project(self) -> Optional[str]:
        return None

    def log(self, data: Dict, step: Optional[int], commit=False) -> None:
        _ = data, step, commit
        return

    def update_summary(self, data: Dict) -> None:
        _ = data
        return

    def finish(self) -> None:
        return
