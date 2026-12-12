#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Feature statistics calculation, saving, and loading for the datasets (see frames.py).
Callable as script for calculating and saving stats to JSON.

Largely adapted from https://github.com/ericyuegu/hal
"""

import json
from pathlib import Path
from typing import Dict

import attr
import numpy as np
import numpy.ma as ma
from loguru import logger
from tqdm import tqdm

from fax.config import create_parser, parse_args
from fax.dataprep.frames import load_codes, load_frames, widen
from fax.utils.constants import NP_MASK_VALUE


@attr.s(auto_attribs=True, frozen=True)
class FeatureStats:
    """Contains mean, std, min, and max for a feature."""

    mean: float
    std: float
    min: float
    max: float


def load_dataset_stats(path: Path) -> Dict[str, FeatureStats]:
    """Load the dataset statistics from a JSON file.
    Args:
        path (Path): Path to a stats file, or to the directory containing the stats.json file.
    Returns:
        Dict[str, FeatureStats]: A dictionary mapping feature names to their statistics.
    """
    path = Path(path)
    with open(path if path.is_file() else path / 'stats.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    return {feature: FeatureStats(**stats) for feature, stats in data.items()}


def calculate_dataset_stats(path: Path) -> None:
    """Calculate and save statistics for each feature in a dataset split to a JSON.
    Args:
        path (Path): Path of the split directory (either train or val).
    Returns:
        None, saves stats to stats.json in the given directory (alongside frames.bin).
    """
    frames, offsets = load_frames(path)
    names = frames.dtype.names or ()
    codes = load_codes(path)
    statistics = {}
    logger.info(f'Starting statistics calculation for dataset at {path}')

    # replay by replay, as the running update below always went; a replay's rows are one read
    for start, end in tqdm(
        zip(offsets[:-1], offsets[1:]), total=len(offsets) - 1, desc='Calculating statistics'
    ):
        rows = frames[start:end]
        for field_name in names:
            field_data = np.ascontiguousarray(widen(rows[field_name], codes.get(field_name)))
            if field_name not in statistics:
                statistics[field_name] = {
                    'count': 0,
                    'mean': 0,
                    'M2': 0,
                    'min': float('inf'),
                    'max': float('-inf'),
                }

            numpy_array = ma.masked_greater_equal(field_data, NP_MASK_VALUE)

            valid_data = numpy_array.compressed()  # get only non-masked values

            feature_stats = statistics[field_name]
            feature_stats['count'] += valid_data.size
            delta = valid_data - feature_stats['mean']
            feature_stats['mean'] += np.sum(delta) / feature_stats['count']
            delta2 = valid_data - feature_stats['mean']
            feature_stats['M2'] += np.sum(delta * delta2)
            feature_stats['min'] = min(feature_stats['min'], np.min(valid_data))
            feature_stats['max'] = max(feature_stats['max'], np.max(valid_data))

    for field_name, feature_stats in statistics.items():
        if feature_stats['count'] > 0:
            feature_stats['std'] = np.sqrt(feature_stats['M2'] / feature_stats['count'])
        else:
            logger.warning(f'No valid numeric data for {field_name}')

        # we're only interested in mean, std, min, max
        del feature_stats['count']
        del feature_stats['M2']

        for key, value in feature_stats.items():
            if isinstance(value, np.number):
                feature_stats[key] = value.item()

    logger.info(f'Saving statistics to {path / "stats.json"}')
    with open(path / 'stats.json', 'w', encoding='utf-8') as f:
        json.dump(statistics, f)

    logger.info('Statistics calculation completed')


if __name__ == '__main__':
    parser = create_parser({'PATHS': 'mds', 'BASE': 'debug'})
    parser.add_argument(
        '--buckets',
        nargs='+',
        choices=['nofox', 'onefox', 'twofox'],
        default=['nofox', 'onefox', 'twofox'],
        help='Buckets to calculate stats for.',
    )
    args = parser.parse_args()
    cfg = parse_args(args, __file__)

    mds_path = cfg.paths.mds.expanduser()
    for bucket in args.buckets:
        for split in ['train', 'val']:
            calculate_dataset_stats(mds_path / bucket / split)
            dataset_stats = load_dataset_stats(mds_path / bucket / split)
            logger.debug(f'Stats for {bucket}/{split}:')
            for feature, stats in dataset_stats.items():
                logger.debug(f'Stats for feature: {feature}')
                logger.debug(
                    f'    mean: {stats.mean:.4f}, std: {stats.std:.4f}, '
                    + f'min: {stats.min:.4f}, max: {stats.max:.4f}'
                )
