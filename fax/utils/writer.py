# -*- coding: utf-8 -*-

import os
from typing import Dict, Optional

import wandb
from fax.config import CFG

# every run goes to one project, whatever the directory it starts from (WANDB_PROJECT overrides it)
PROJECT = os.environ.get('WANDB_PROJECT', 'fax26')


class WandbWriter:
    """Logging results to Weight and Biases.

    ### Args:
    `Config` cfg: full configuration of the experiment.
    `str` run_id: id of an earlier run to continue (on resuming from a checkpoint).
    """

    def __init__(self, cfg: CFG, run_name: str, run_id: Optional[str] = None) -> None:
        if run_id is None:
            self.run = wandb.init(project=PROJECT, name=run_name, config=cfg.to_dict())
            self.first_step = 0
        else:
            self.run = wandb.init(
                project=PROJECT, id=run_id, resume='must', name=run_name, config=cfg.to_dict()
            )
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

    def __init__(self, cfg: CFG, run_name: str, run_id: Optional[str] = None) -> None:
        _ = cfg, run_name, run_id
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
