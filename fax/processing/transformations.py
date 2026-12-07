# -*- coding: utf-8 -*-

"""
Transformations for preprocessing and postprocessing model inputs and outputs.

Largely copied from https://github.com/ericyuegu/hal
"""

from typing import Callable, List, Tuple

import numpy as np
import torch
from tensordict import TensorDict

from fax.dataprep.stats import FeatureStats
from fax.utils.constants import (
    INCLUDED_BUTTONS,
    NUM_PROJECTILE_TYPES,
    PROJECTILE_SLOT_FEATURES,
    SHOULDER_CENTERS,
    STICK_CENTERS,
    Player,
)
from fax.utils.schema import N_PROJECTILE_SLOTS

# for type hinting
Transformation = Callable[..., torch.Tensor]

# SIMPLE PUBLIC TRANSFORMATIONS


def cast_int32(array: torch.Tensor, stats: FeatureStats) -> torch.Tensor:
    """Identity function; cast to int32."""
    _ = stats  # unused
    return array.to(torch.int32)


def normalize(array: torch.Tensor, stats: FeatureStats) -> torch.Tensor:
    """Normalize feature [-1, 1]."""
    return (2 * (array - stats.min) / (stats.max - stats.min) - 1).to(torch.float32)


def invert_and_normalize(array: torch.Tensor, stats: FeatureStats) -> torch.Tensor:
    """Invert and normalize feature to [-1, 1]."""
    return (2 * (stats.max - array) / (stats.max - stats.min) - 1).to(torch.float32)


def standardize(array: torch.Tensor, stats: FeatureStats) -> torch.Tensor:
    """Standardize feature to mean 0 and std 1."""
    return ((array - stats.mean) / stats.std).to(torch.float32)


def standardize_clip(array: torch.Tensor, stats: FeatureStats, bound: float = 5.0) -> torch.Tensor:
    """Standardize feature to mean 0 and std 1, clipped to [-bound, bound] for heavy tails."""
    return standardize(array, stats).clamp(-bound, bound)


# Fixed scales for projectiles, from the twofox train stats (position std 57 / 31, speeds about
# 1-1.5 std): per slot, the stats would mix empty slots in, and a scale per slot means nothing.
PROJECTILE_POSITION_SCALE = (57.0, 31.0)
PROJECTILE_SPEED_SCALE = 2.0
PROJECTILE_AGE_SCALE = 60.0


def _projectile_columns(sample_T: TensorDict, field: str) -> torch.Tensor:
    """One projectile field of every slot, as (T, N_PROJECTILE_SLOTS)."""
    names = [f'projectile{slot}_{field}' for slot in range(N_PROJECTILE_SLOTS)]
    missing = [name for name in names if name not in sample_T.keys()]
    assert not missing, (
        f'inputs "projectiles" need the projectile columns, which slim datasets leave out '
        f'(missing {missing[0]}, ...)'
    )
    return torch.stack([sample_T[name] for name in names], dim=-1)


def projectile_types(sample_T: TensorDict, ego: Player) -> torch.Tensor:
    """Type of the projectile in each slot as an embedding index: 0 for an empty slot."""
    return (
        (_projectile_columns(sample_T, 'type') + 1)
        .clamp(0, NUM_PROJECTILE_TYPES - 1)
        .to(torch.int32)
    )


def encode_projectiles(sample_T: TensorDict, ego: Player) -> torch.Tensor:
    """
    The projectiles on screen, seen from `ego`, as (T, N_PROJECTILE_SLOTS * 9): per slot whether
    it holds one, whether ego or the opponent owns it, its age, its position relative to ego, and
    its speed. Empty slots are all zeros; the model pools over slots, so their order is moot.
    """
    present = (_projectile_columns(sample_T, 'type') >= 0).to(torch.float32)
    owner = _projectile_columns(sample_T, 'owner')
    ego_owner = 1 if ego == 'p1' else 2
    dx = _projectile_columns(sample_T, 'position_x') - sample_T[f'{ego}_position_x'].unsqueeze(-1)
    dy = _projectile_columns(sample_T, 'position_y') - sample_T[f'{ego}_position_y'].unsqueeze(-1)
    slots = torch.stack(
        [
            present,
            (owner == ego_owner).to(torch.float32),
            ((owner != ego_owner) & (owner != 0)).to(torch.float32),
            _projectile_columns(sample_T, 'frame') / PROJECTILE_AGE_SCALE,
            dx / PROJECTILE_POSITION_SCALE[0],
            dy / PROJECTILE_POSITION_SCALE[1],
            _projectile_columns(sample_T, 'speed_x') / PROJECTILE_SPEED_SCALE,
            _projectile_columns(sample_T, 'speed_y') / PROJECTILE_SPEED_SCALE,
            _projectile_columns(sample_T, 'subtype').clamp(0, 5) / 5,
        ],
        dim=-1,
    ).to(torch.float32)
    assert slots.shape[-1] == PROJECTILE_SLOT_FEATURES
    slots = (slots.clamp(-5.0, 5.0) * present.unsqueeze(-1)).nan_to_num(0.0)
    return slots.flatten(-2)


def union(array_1: torch.Tensor, array_2: torch.Tensor) -> torch.Tensor:
    """Perform logical OR of two features."""
    return array_1 | array_2


def _get_closest_2D_cluster(
    x: np.ndarray, y: np.ndarray, cluster_centers: np.ndarray
) -> np.ndarray:
    """
    Calculate the closest point in cluster_centers for given x and y values.

    Args:
        x (np.ndarray): (L,) X-coordinates in range [0, 1]
        y (np.ndarray): (L,) Y-coordinates in range [0, 1]
        cluster_centers (np.ndarray): (C, 2) Cluster centers

    Returns:
        np.ndarray: (L,) Indices of the closest cluster centers
    """
    point = np.stack((x, y), axis=-1)  # Shape: (L, 2)
    distances = np.sum((cluster_centers - point[:, np.newaxis, :]) ** 2, axis=-1)
    return np.argmin(distances, axis=-1)


def one_hot_from_int(arr: np.ndarray, num_values: int) -> np.ndarray:
    """
    One-hot encode array of integers.
    """
    return np.eye(num_values)[arr]


def get_closest_1D_cluster(x: np.ndarray, cluster_centers: np.ndarray) -> np.ndarray:
    """
    Calculate the closest point in cluster_centers for given x values.

    Args:
        x (np.ndarray): (L,) Input values
        cluster_centers (np.ndarray): (C,) Cluster center values

    Returns:
        np.ndarray: (L,) Indices of the closest cluster centers
    """
    x_reshaped = x.reshape(-1, 1)  # Shape: (L, 1)
    distances = (cluster_centers - x_reshaped) ** 2  # Shape: (L, C)
    return np.argmin(distances, axis=1)  # Shape: (L,)


def convert_multi_hot_to_one_hot(buttons_LD: np.ndarray) -> np.ndarray:
    """
    One-hot encode 2D array of multiple button presses per time step.

    Keeps temporally newest button press, and tie-breaks by choosing left-most button (i.e. priority is given in order of `melee.enums.Button`).

    Args:
        buttons_LD (np.ndarray): Input array of shape (L, D) where L is the sequence length
                                 and D is the embedding dimension (number of buttons + 1).

    Returns:
        np.ndarray: One-hot encoded array of the same shape (L, D).
    """
    assert buttons_LD.ndim == 2, 'Input array must be 2D'
    _, D = buttons_LD.shape
    no_button = D - 1

    # one bitmask of held buttons per time step (the last column means "no button")
    held_L = (buttons_LD[:, :no_button].astype(np.int64) << np.arange(no_button)).sum(axis=1)

    # the held buttons have to be compared with the previous time step on *every* row; only
    # doing so on rows with several buttons held makes a repeated combination (e.g. the second
    # jump -> shoulder of two wavedashes) look like nothing new was pressed
    chosen_L = np.empty(len(held_L), dtype=np.int64)
    prev, active = 0, no_button
    for i, curr in enumerate(held_L.tolist()):
        new = curr & ~prev
        if new:
            active = (new & -new).bit_length() - 1  # left-most of the newly pressed buttons
        elif curr == 0:
            active = no_button
        elif active == no_button or not (curr >> active) & 1:
            active = (curr & -curr).bit_length() - 1  # newest was released, return to a held one
        chosen_L[i] = active
        prev = curr

    return np.eye(D, dtype=buttons_LD.dtype)[chosen_L]


# PREPROCESSING


def encode_main_stick_one_hot_coarse(sample: TensorDict, player: str) -> torch.Tensor:
    main_stick_x = sample[f'{player}_main_stick_x']
    main_stick_y = sample[f'{player}_main_stick_y']
    main_stick_clusters = _get_closest_2D_cluster(main_stick_x, main_stick_y, STICK_CENTERS)
    one_hot_main_stick = one_hot_from_int(main_stick_clusters, len(STICK_CENTERS))
    return torch.tensor(one_hot_main_stick, dtype=torch.float32)


def encode_c_stick_one_hot_coarse(sample: TensorDict, player: str) -> torch.Tensor:
    c_stick_x = sample[f'{player}_c_stick_x']
    c_stick_y = sample[f'{player}_c_stick_y']
    c_stick_clusters = _get_closest_2D_cluster(c_stick_x, c_stick_y, STICK_CENTERS)
    one_hot_c_stick = one_hot_from_int(c_stick_clusters, len(STICK_CENTERS))
    return torch.tensor(one_hot_c_stick, dtype=torch.float32)


def encode_shoulder_one_hot_coarse(sample: TensorDict, player: str) -> torch.Tensor:
    shoulder_l = sample[f'{player}_l_shoulder']
    shoulder_r = sample[f'{player}_r_shoulder']
    shoulder = np.max(np.stack([shoulder_l, shoulder_r], axis=-1), axis=-1)
    shoulder_clusters = get_closest_1D_cluster(shoulder, SHOULDER_CENTERS)
    one_hot_shoulder = one_hot_from_int(shoulder_clusters, len(SHOULDER_CENTERS))
    return torch.tensor(one_hot_shoulder, dtype=torch.float32)


def encode_buttons_one_hot(sample: TensorDict, player: str) -> torch.Tensor:
    """Combine X/Y and L/R buttons, simplify overlapping button presses by taking the most recent but returning to held buttons."""
    button_a = sample[f'{player}_button_a'].bool()
    button_b = sample[f'{player}_button_b'].bool()
    button_x = sample[f'{player}_button_x'].bool()
    button_y = sample[f'{player}_button_y'].bool()
    button_z = sample[f'{player}_button_z'].bool()
    button_l = sample[f'{player}_button_l'].bool()
    button_r = sample[f'{player}_button_r'].bool()

    jump = button_x | button_y
    shoulder = button_l | button_r
    no_button = ~(button_a | button_b | jump | button_z | shoulder)

    stacked_buttons = torch.stack((button_a, button_b, jump, button_z, shoulder, no_button), dim=-1)
    one_hot_buttons = convert_multi_hot_to_one_hot(stacked_buttons.numpy())
    return torch.tensor(one_hot_buttons, dtype=torch.float32)


# POSTPROCESSING


def sample_main_stick_coarse(pred_C: TensorDict, temperature: float = 1.0) -> Tuple[float, float]:
    main_stick_probs = torch.softmax(pred_C['main_stick'] / temperature, dim=-1)
    main_stick_cluster_idx = torch.multinomial(main_stick_probs, num_samples=1)
    main_stick_x, main_stick_y = torch.split(
        torch.tensor(STICK_CENTERS[main_stick_cluster_idx]), 1, dim=-1
    )

    return main_stick_x.item(), main_stick_y.item()


def sample_c_stick_coarse(pred_C: TensorDict, temperature: float = 1.0) -> Tuple[float, float]:
    c_stick_probs = torch.softmax(pred_C['c_stick'] / temperature, dim=-1)
    c_stick_cluster_idx = torch.multinomial(c_stick_probs, num_samples=1)
    c_stick_x, c_stick_y = torch.split(torch.tensor(STICK_CENTERS[c_stick_cluster_idx]), 1, dim=-1)

    return c_stick_x.item(), c_stick_y.item()


def sample_single_button(pred_C: TensorDict, temperature: float = 1.0) -> List[str]:
    button_probs = torch.softmax(pred_C['buttons'] / temperature, dim=-1)
    button_idx = int(torch.multinomial(button_probs, num_samples=1).item())
    button = INCLUDED_BUTTONS[button_idx]
    return [button]


def sample_analog_shoulder_coarse(pred_C: TensorDict, temperature: float = 1.0) -> float:
    shoulder_probs = torch.softmax(pred_C['shoulder'] / temperature, dim=-1)
    shoulder_idx = int(torch.multinomial(shoulder_probs, num_samples=1).item())
    shoulder = SHOULDER_CENTERS[shoulder_idx]
    return shoulder
