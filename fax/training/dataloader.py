from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, Tuple

import numpy as np
import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader, Dataset, Sampler

from fax.config import CFG, create_parser, parse_args
from fax.dataprep.frames import load_egos, open_split, widen
from fax.processing.preprocessor import Preprocessor, convert_ndarray_to_tensordict
from fax.utils.cast import is_learner_set, set_dir, set_name
from fax.utils.constants import Player

FOX = 2  # character ID for Fox
# the sets whose egos.npy names the players to learn from


def collate_tensordicts(batch: Sequence[TensorDict]) -> TensorDict:
    """Custom collate function for TensorDict because PyTorch type routing doesn't know about it yet."""
    return torch.stack(batch)  # type: ignore


class FAXDataset(Dataset):
    """
    Dataset over one split (see fax/dataprep/frames.py) that applies the preprocessing pipeline.

    Each item is a replay of the split. Getting one:
    1. Randomly picks a window of trajectory_sampling_len frames in it, as
       Preprocessor.sample_from_episode does, and reads only that window: a contiguous slice of
       the memory-mapped frames, or of the blocks it touches in a packed split
    2. Converts it to a TensorDict
    3. Picks the ego player
    4. Applies preprocessing (normalization, feature engineering)
    5. Applies temporal offsets
    6. Returns a training-ready input/target pair
    """

    def __init__(self, cfg: CFG, matchup: str, split: str):
        if split not in ('train', 'val'):
            raise ValueError(f"Invalid split '{split}'. Must be 'train' or 'val'.")
        self.matchup = set_name(matchup)
        # validation always looks through player 1, so its loss stays comparable between runs
        self.both_perspectives = cfg.training.both_perspectives and split == 'train'
        self.frames, self.offsets = open_split(split_dir(cfg, matchup, split))
        self.names = self.frames.names
        if cfg.model.inputs == 'projectiles' and 'projectile0_type' not in self.names:
            raise ValueError(f'{split_dir(cfg, matchup, split)} is compact: no projectile columns')
        self.preprocessor = Preprocessor(cfg)
        self.window = self.preprocessor.trajectory_sampling_len
        # with frame skip k, a window is every k-th frame of `span` frames
        self.skip = cfg.model.frame_skip
        self.span = (self.window - 1) * self.skip + 1
        # XvA and <code>vA: which players of each replay the set learns from
        self.egos = load_egos(split_dir(cfg, matchup, split)) if is_learner_set(matchup) else None
        # the replays this dataset draws from: all, or with n_replays a subset of the train split.
        # The subset is a prefix of one fixed permutation, whatever the run's seed, so a smaller
        # subset is part of every larger one
        n_all = len(self.offsets) - 1
        self.replays = np.arange(n_all)
        if split == 'train' and cfg.training.n_replays > 0:
            n = cfg.training.n_replays
            assert n <= n_all, f'n_replays is {n}, but the train split has only {n_all} replays'
            self.replays = np.sort(np.random.default_rng(0).permutation(n_all)[:n])
        # replays shorter than a window can't be sampled (none are, at the usual seq_len)
        self.replays = self.replays[np.diff(self.offsets)[self.replays] >= self.span]
        assert len(self.replays), 'every replay is shorter than a window'

    def __len__(self) -> int:
        return len(self.replays)

    def window_start(self, rng: random.Random, n_frames: int) -> int:
        """Where the window starts in a replay of `n_frames` frames."""
        return rng.randint(0, n_frames - self.span)

    def __getitem__(self, item: tuple[int, int]) -> TensorDict:
        """The sample of replay `item[0]` (of this dataset's replays) whose window and player the
        seed `item[1]` picks: the same sample whichever worker draws it, and whenever."""
        idx, seed = item
        rng = random.Random(seed)
        idx = int(self.replays[idx])
        # read a random window of the replay
        start, end = int(self.offsets[idx]), int(self.offsets[idx + 1])
        start += self.window_start(rng, end - start)
        rows = self.frames.read(start, self.span)
        sample_td = convert_ndarray_to_tensordict(
            {
                name: widen(rows[name][:: self.skip], self.frames.codes.get(name))
                for name in self.names
            }
        )

        # determine ego player
        if self.matchup == 'FXvFX' or self.matchup == 'XvX':
            # arbitrary since matchup is symmetric; using both doubles the data of these two
            # matchups, which is unfair when comparing them to FXvX and XvFX, hence opt-in
            ego: Player = rng.choice(('p1', 'p2')) if self.both_perspectives else 'p1'
        elif self.matchup == 'FXvX':
            ego: Player = 'p1' if sample_td['p1_character'][0] == FOX else 'p2'
        elif is_learner_set(self.matchup):
            # the player the set learns from; when both: either in training, player 1 in validation
            egos = int(self.egos[idx])  # type: ignore[index]
            if egos == 3:
                ego = rng.choice(('p1', 'p2')) if self.both_perspectives else 'p1'
            else:
                ego = 'p1' if egos == 1 else 'p2'
        else:  # matchup == 'XvFX'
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


class EpochSampler(Sampler[tuple[int, int]]):
    """
    Draws an epoch's samples: `n_samples` replays at random, each at most once while it can, and a
    seed for each that picks its window and player (FAXDataset.__getitem__). Everything follows
    from (seed, epoch), set with set_epoch before each epoch, and nothing from any RNG's state: so
    the loader workers can live through the run, and a resumed run draws what the uninterrupted
    one would have. Without set_epoch, every epoch draws the same samples (fixed validation sets).
    """

    def __init__(self, n_replays: int, n_samples: int, seed: int) -> None:
        self.n_replays, self.n_samples, self.seed = n_replays, n_samples, seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_samples

    def __iter__(self) -> Iterator[tuple[int, int]]:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        n_perms = -(-self.n_samples // self.n_replays)
        replays = torch.cat([torch.randperm(self.n_replays, generator=g) for _ in range(n_perms)])
        seeds = torch.randint(0, 2**62, (self.n_samples,), generator=g)
        return zip(replays[: self.n_samples].tolist(), seeds.tolist())


# The validation sets: the same samples every time, in every run (whatever its seed), so their
# losses compare between epochs and between runs
VAL_SEED = 1234


def split_dir(cfg: CFG, matchup: str, split: str) -> Path:
    return (cfg.paths.mds / set_dir(matchup)).expanduser() / split


def get_dataloaders(
    cfg: CFG, matchup: str, train: bool = True
) -> Tuple[Optional[DataLoader], DataLoader]:
    """
    Create train and validation dataloaders.

    An epoch draws n_samples replays of the train split at random, each at most once (see
    EpochSampler; call `loader.sampler.set_epoch(epoch)` first). Validation draws the same
    n_val_samples samples every time.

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
        seed = cfg.base.seed if split == 'train' else VAL_SEED
        workers = cfg.training.n_dataworkers
        loaders.append(
            DataLoader(
                dataset,
                batch_size=cfg.training.batch_size,
                sampler=EpochSampler(len(dataset), n_samples, seed),
                collate_fn=collate_tensordicts,
                num_workers=workers,
                pin_memory=True,
                # the samples don't depend on the workers' RNGs (EpochSampler), so they can stay
                persistent_workers=workers > 0,
                prefetch_factor=2 if workers > 0 else None,
                # the workers' seeds, from a generator of the loader's own, not the global RNG
                generator=torch.Generator().manual_seed(seed),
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
