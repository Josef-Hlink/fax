from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader, Dataset, RandomSampler

from fax.config import CFG, create_parser, parse_args
from fax.dataprep.frames import load_egos, load_frames, widen
from fax.processing.preprocessor import Preprocessor, convert_ndarray_to_tensordict
from fax.utils.constants import MATCHUP_TO_BUCKET, Player

FOX = 2  # character ID for Fox


def collate_tensordicts(batch: Sequence[TensorDict]) -> TensorDict:
    """Custom collate function for TensorDict because PyTorch type routing doesn't know about it yet."""
    return torch.stack(batch)  # type: ignore


class FAXDataset(Dataset):
    """
    Dataset over one split (see fax/dataprep/frames.py) that applies the preprocessing pipeline.

    Each item is a replay of the split. Getting one:
    1. Randomly picks a window of trajectory_sampling_len frames in it, as
       Preprocessor.sample_from_episode does, and reads only that window: a contiguous slice of
       the memory-mapped frames
    2. Converts it to a TensorDict
    3. Picks the ego player
    4. Applies preprocessing (normalization, feature engineering)
    5. Applies temporal offsets
    6. Returns a training-ready input/target pair
    """

    def __init__(self, cfg: CFG, matchup: str, split: str):
        if split not in ('train', 'val'):
            raise ValueError(f"Invalid split '{split}'. Must be 'train' or 'val'.")
        self.matchup = matchup
        # validation always looks through player 1, so its loss stays comparable between runs
        self.both_perspectives = cfg.training.both_perspectives and split == 'train'
        self.frames, self.offsets = load_frames(split_dir(cfg, matchup, split))
        self.names = self.frames.dtype.names or ()
        if cfg.model.inputs == 'projectiles' and 'projectile0_type' not in self.names:
            raise ValueError(f'{split_dir(cfg, matchup, split)} is compact: no projectile columns')
        self.preprocessor = Preprocessor(cfg)
        self.window = self.preprocessor.trajectory_sampling_len
        assert (np.diff(self.offsets) >= self.window).all(), 'a replay is shorter than a window'
        # FvA: which players of each replay are a Fox the set was built for
        self.egos = load_egos(split_dir(cfg, matchup, split)) if matchup == 'FvA' else None
        # the replays this dataset draws from: all, or with n_replays a subset of the train split.
        # The subset is a prefix of one fixed permutation, whatever the run's seed, so a smaller
        # subset is part of every larger one
        n_all = len(self.offsets) - 1
        self.replays = np.arange(n_all)
        if split == 'train' and cfg.training.n_replays > 0:
            n = cfg.training.n_replays
            assert n <= n_all, f'n_replays is {n}, but the train split has only {n_all} replays'
            self.replays = np.sort(np.random.default_rng(0).permutation(n_all)[:n])

    def __len__(self) -> int:
        return len(self.replays)

    def __getitem__(self, idx: int) -> TensorDict:
        idx = int(self.replays[idx])
        # read a random window of the replay
        start, end = int(self.offsets[idx]), int(self.offsets[idx + 1])
        start += random.randint(0, end - start - self.window)
        rows = self.frames[start : start + self.window]
        sample_td = convert_ndarray_to_tensordict({name: widen(rows[name]) for name in self.names})

        # determine ego player
        if self.matchup == 'FvF' or self.matchup == 'XvX':
            # arbitrary since matchup is symmetric; using both doubles the data of these two
            # matchups, which is unfair when comparing them to FvX and XvF, hence opt-in
            ego: Player = random.choice(('p1', 'p2')) if self.both_perspectives else 'p1'
        elif self.matchup == 'FvX':
            ego: Player = 'p1' if sample_td['p1_character'][0] == FOX else 'p2'
        elif self.matchup == 'FvA':
            # the qualifying Fox; when both are, either in training and player 1 in validation
            egos = int(self.egos[idx])  # type: ignore[index]
            if egos == 3:
                ego = random.choice(('p1', 'p2')) if self.both_perspectives else 'p1'
            else:
                ego = 'p1' if egos == 1 else 'p2'
        else:  # matchup == 'XvF'
            ego: Player = 'p1' if sample_td['p2_character'][0] == FOX else 'p2'

        # preprocess inputs and targets
        inputs_td = self.preprocessor.preprocess_inputs(sample_td, ego)
        targets_td = self.preprocessor.preprocess_targets(sample_td, ego)

        # apply temporal offsets
        inputs_td = self.preprocessor.offset_inputs(inputs_td)
        targets_td = self.preprocessor.offset_targets(targets_td)

        # combine into single TensorDict for training
        payload: dict[str, Any] = {
            'inputs': inputs_td,
            'targets': targets_td,
        }
        return TensorDict(payload, batch_size=())


def split_dir(cfg: CFG, matchup: str, split: str) -> Path:
    return (cfg.paths.mds / MATCHUP_TO_BUCKET[matchup]).expanduser() / split


def get_dataloaders(
    cfg: CFG, matchup: str, train: bool = True
) -> Tuple[Optional[DataLoader], DataLoader]:
    """
    Create train and validation dataloaders.

    An epoch draws n_samples (n_val_samples) replays of the split at random, each at most once.

    Args:
        cfg: Training configuration containing batch size, num workers, etc.
        matchup: Matchup string to determine which bucket to use.
        train: If False, skip the train split (it need not exist) and return None in its place.

    Returns:
        Tuple of (train_loader, val_loader)
    """
    loaders: list = [] if train else [None]
    for split, n_samples in (
        ('train', cfg.training.n_samples),
        ('val', cfg.training.n_val_samples),
    ):
        if split == 'train' and not train:
            continue
        dataset = FAXDataset(cfg, matchup, split)
        loaders.append(
            DataLoader(
                dataset,
                batch_size=cfg.training.batch_size,
                sampler=RandomSampler(dataset, num_samples=n_samples),
                collate_fn=collate_tensordicts,
                num_workers=cfg.training.n_dataworkers,
                pin_memory=True,
                persistent_workers=False,
                prefetch_factor=2,
            )
        )
    return loaders[0], loaders[1]


if __name__ == '__main__':
    exposed_args = {
        'PATHS': 'mds',
        'BASE': 'seed debug wandb n-gpus',
        'MODEL': 'n-layers n-heads seq-len emb-dim dropout gamma',
        'OPTIM': 'lr wd b1 b2',
        'TRAINING': 'batch-size matchup',
    }
    parser = create_parser(exposed_args)
    cfg = parse_args(parser.parse_args(), __file__)
    train_loader, val_loader = get_dataloaders(cfg=cfg, matchup=cfg.training.matchup)

    for i, batch in enumerate(train_loader):
        print(f'Batch #{i + 1}:')
        print(f'  batch.shape: {batch.shape}')
        print(f'  batch.keys(): {list(batch.keys())}')

        inputs = batch['inputs']
        targets = batch['targets']

        print(f'  inputs.keys(): {list(inputs.keys())}')
        print(f'  targets.keys(): {list(targets.keys())}')

        # print shapes of a few key features
        for key in ['stage', 'ego_character', 'gamestate', 'controller']:
            if key in inputs:
                print(f'  inputs[{key}].shape: {inputs[key].shape}')

        for key in ['main_stick', 'c_stick', 'buttons']:
            if key in targets:
                print(f'  targets[{key}].shape: {targets[key].shape}')

        if i >= 1:  # test just 2 batches
            break

    print('Dataloader test completed successfully!')
