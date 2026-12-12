# -*- coding: utf-8 -*-

"""
Schema definitions for the MDS dataset, including data types for each column.

Largely copied from https://github.com/ericyuegu/hal
"""

import numpy as np
from numpy.typing import DTypeLike

# Define a mapping of column names to NumPy data types.
NP_TYPE_BY_COLUMN: dict[str, DTypeLike] = {
    'replay_uuid': np.int32,
    'frame': np.int32,
    'stage': np.int32,
    # Player 1
    'p1_port': np.int32,
    'p1_character': np.int32,
    'p1_position_x': np.float32,
    'p1_position_y': np.float32,
    'p1_percent': np.float32,
    'p1_shield_strength': np.float32,
    'p1_stock': np.int32,
    'p1_facing': np.int32,
    'p1_action': np.int32,
    'p1_action_frame': np.int32,
    'p1_invulnerable': np.int32,
    'p1_invulnerability_left': np.int32,
    'p1_hitlag_left': np.int32,
    'p1_hitstun_left': np.int32,
    'p1_jumps_left': np.int32,
    'p1_on_ground': np.int32,
    'p1_speed_air_x_self': np.float32,
    'p1_speed_y_self': np.float32,
    'p1_speed_x_attack': np.float32,
    'p1_speed_y_attack': np.float32,
    'p1_speed_ground_x_self': np.float32,
    'p1_ecb_bottom_x': np.float32,
    'p1_ecb_bottom_y': np.float32,
    'p1_ecb_top_x': np.float32,
    'p1_ecb_top_y': np.float32,
    'p1_ecb_left_x': np.float32,
    'p1_ecb_left_y': np.float32,
    'p1_ecb_right_x': np.float32,
    'p1_ecb_right_y': np.float32,
    # Player 2
    'p2_port': np.int32,
    'p2_character': np.int32,
    'p2_position_x': np.float32,
    'p2_position_y': np.float32,
    'p2_percent': np.float32,
    'p2_shield_strength': np.float32,
    'p2_stock': np.int32,
    'p2_facing': np.int32,
    'p2_action': np.int32,
    'p2_action_frame': np.int32,
    'p2_invulnerable': np.int32,
    'p2_invulnerability_left': np.int32,
    'p2_hitlag_left': np.int32,
    'p2_hitstun_left': np.int32,
    'p2_jumps_left': np.int32,
    'p2_on_ground': np.int32,
    'p2_speed_air_x_self': np.float32,
    'p2_speed_y_self': np.float32,
    'p2_speed_x_attack': np.float32,
    'p2_speed_y_attack': np.float32,
    'p2_speed_ground_x_self': np.float32,
    'p2_ecb_bottom_x': np.float32,
    'p2_ecb_bottom_y': np.float32,
    'p2_ecb_top_x': np.float32,
    'p2_ecb_top_y': np.float32,
    'p2_ecb_left_x': np.float32,
    'p2_ecb_left_y': np.float32,
    'p2_ecb_right_x': np.float32,
    'p2_ecb_right_y': np.float32,
    # Player 1 controller
    'p1_button_a': np.int32,
    'p1_button_b': np.int32,
    'p1_button_x': np.int32,
    'p1_button_y': np.int32,
    'p1_button_z': np.int32,
    'p1_button_start': np.int32,
    'p1_button_d_up': np.int32,
    'p1_button_l': np.int32,
    'p1_button_r': np.int32,
    'p1_main_stick_x': np.float32,
    'p1_main_stick_y': np.float32,
    'p1_c_stick_x': np.float32,
    'p1_c_stick_y': np.float32,
    'p1_l_shoulder': np.float32,
    'p1_r_shoulder': np.float32,
    # Player 2 controller
    'p2_button_a': np.int32,
    'p2_button_b': np.int32,
    'p2_button_x': np.int32,
    'p2_button_y': np.int32,
    'p2_button_z': np.int32,
    'p2_button_start': np.int32,
    'p2_button_d_up': np.int32,
    'p2_button_l': np.int32,
    'p2_button_r': np.int32,
    'p2_main_stick_x': np.float32,
    'p2_main_stick_y': np.float32,
    'p2_c_stick_x': np.float32,
    'p2_c_stick_y': np.float32,
    'p2_l_shoulder': np.float32,
    'p2_r_shoulder': np.float32,
}

# The first projectiles on screen, in the order the game lists them. An empty slot has type -1.
N_PROJECTILE_SLOTS = 8
PROJECTILE_FIELDS: dict[str, DTypeLike] = {
    'type': np.int32,  # value of melee.ProjectileType, 255 for one libmelee does not know
    'subtype': np.int32,
    'owner': np.int32,  # 1 or 2 for the player it belongs to, 0 for neither
    'frame': np.int32,  # how long it has been out
    'position_x': np.float32,
    'position_y': np.float32,
    'speed_x': np.float32,
    'speed_y': np.float32,
}
for _slot in range(N_PROJECTILE_SLOTS):
    for _field, _dtype in PROJECTILE_FIELDS.items():
        NP_TYPE_BY_COLUMN[f'projectile{_slot}_{_field}'] = _dtype

# Netplay rank of each player, constant over a replay; 0 when unknown (as in evaluation games)
RANKS = ('Bronze', 'Silver', 'Gold', 'Platinum', 'Diamond', 'Master', 'Grandmaster')
RANK_INDEX = {rank: i for i, rank in enumerate(RANKS, start=1)}
NP_TYPE_BY_COLUMN['p1_rank'] = np.int32
NP_TYPE_BY_COLUMN['p2_rank'] = np.int32

# What the pools keep and the agents don't use: 42% of a replay's bytes
UNUSED_COLUMNS = frozenset(
    [
        f'projectile{slot}_{field}'
        for slot in range(N_PROJECTILE_SLOTS)
        for field in PROJECTILE_FIELDS
    ]
    + ['p1_rank', 'p2_rank']
)

# Every column in the narrowest dtype that holds every value the game gives, as the pools store
# them (pools.py) and compact splits too (build_dataset.py --compact, compact.py): 411 bytes a
# frame instead of 628. Integers shrink; floats stay float32, as float16 would round positions and
# speeds, but the sticks and shoulders become uint8 codes (COMPACT_CODES). frame, replay_uuid and
# a projectile's age keep 32 bits. A value that does not fit is refused, not cut.
_NARROW_PLAYER = {
    'port': np.uint8,
    'character': np.uint8,
    'action': np.int16,
    'action_frame': np.int16,
    'stock': np.int8,
    'facing': np.uint8,
    'invulnerable': np.uint8,
    'invulnerability_left': np.int16,
    'jumps_left': np.int8,
    'on_ground': np.uint8,
    'hitstun_left': np.int16,
    'hitlag_left': np.int16,
    'rank': np.uint8,
    'main_stick_x': np.uint8,
    'main_stick_y': np.uint8,
    'c_stick_x': np.uint8,
    'c_stick_y': np.uint8,
    'l_shoulder': np.uint8,
    'r_shoulder': np.uint8,
    **{f'button_{b}': np.uint8 for b in ('a', 'b', 'x', 'y', 'z', 'l', 'r', 'start', 'd_up')},
}
_NARROW_PROJECTILE = {'type': np.int16, 'subtype': np.int16, 'owner': np.uint8}
STORED_TYPE_BY_COLUMN: dict[str, DTypeLike] = dict(NP_TYPE_BY_COLUMN)
STORED_TYPE_BY_COLUMN['stage'] = np.uint8
for _p in ('p1', 'p2'):
    for _name, _dtype in _NARROW_PLAYER.items():
        STORED_TYPE_BY_COLUMN[f'{_p}_{_name}'] = _dtype
for _slot in range(N_PROJECTILE_SLOTS):
    for _field, _dtype in _NARROW_PROJECTILE.items():
        STORED_TYPE_BY_COLUMN[f'projectile{_slot}_{_field}'] = _dtype

# The columns the agents read without the projectile inputs, all a compact split keeps: 127 bytes
# a frame instead of 364 for a slim split, and about 17 once packed (frames.py). Left out: frame,
# replay_uuid, ports, the ECB (zeros and garbage in every replay), invulnerability_left (always
# 0), d-pad, start and rank.
_COMPACT_PLAYER = (
    'character action action_frame percent stock facing invulnerable jumps_left on_ground '
    'shield_strength position_x position_y hitstun_left hitlag_left speed_air_x_self '
    'speed_ground_x_self speed_y_self speed_x_attack speed_y_attack main_stick_x main_stick_y '
    'c_stick_x c_stick_y l_shoulder r_shoulder button_a button_b button_x button_y button_z '
    'button_l button_r'
).split()
COMPACT_TYPE_BY_COLUMN: dict[str, DTypeLike] = {
    name: STORED_TYPE_BY_COLUMN[name]
    for name in ['stage'] + [f'{p}_{name}' for p in ('p1', 'p2') for name in _COMPACT_PLAYER]
}

# Melee reads a stick as k / 80 for an integer k in -80..80 (0 inside the deadzone, |k| <= 22),
# which libmelee maps to [0, 1] as x / 2 + 0.5, and a shoulder as k / 140 for k in 0..140 (0 or
# from 43), all in float32. A compact split stores each as a uint8 code into these tables of
# every value the game can give, as they are: (k + 80) / 160 would miss 24 sticks by an ulp.
_K = np.arange(-80, 81, dtype=np.float32)
STICK_VALUES = _K / np.float32(80) / np.float32(2) + np.float32(0.5)
SHOULDER_VALUES = np.arange(141, dtype=np.float32) / np.float32(140)
COMPACT_CODES: dict[str, np.ndarray] = {
    f'{p}_{name}': values
    for p in ('p1', 'p2')
    for names, values in (
        (('main_stick_x', 'main_stick_y', 'c_stick_x', 'c_stick_y'), STICK_VALUES),
        (('l_shoulder', 'r_shoulder'), SHOULDER_VALUES),
    )
    for name in names
}

# Create a mapping of column names to human-readable dtype strings.
MDS_DTYPE_STR_BY_COLUMN = {
    name: f'ndarray:{np.dtype(dtype).name}' for name, dtype in NP_TYPE_BY_COLUMN.items()
}
