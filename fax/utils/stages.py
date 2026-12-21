"""The legal stages and how often ranked plays each, for every game an agent plays."""

import numpy as np

# The six legal stages, by libmelee's names, and how many games of the ranked archive are on
# each (data/index.db, 21 Dec 2026): `stages='mix'` draws every game's stage from these. Stadium
# is frozen, as in ranked.
STAGE_MIX = {
    'BATTLEFIELD': 278_781,
    'YOSHIS_STORY': 168_035,
    'POKEMON_STADIUM': 162_525,
    'FOUNTAIN_OF_DREAMS': 103_416,
    'DREAMLAND': 71_042,
    'FINAL_DESTINATION': 56_339,
}
STAGES = list(STAGE_MIX)


def stage_weights(stages: str) -> np.ndarray:
    """
    The chance of each of STAGES for `stages`: 'mix' (the archive's mix), one stage by name, or
    several joined by commas, played equally often.
    """
    if stages == 'mix':
        w = np.array([STAGE_MIX[s] for s in STAGES], dtype=np.float64)
    else:
        names = [s.strip().upper() for s in stages.split(',')]
        assert all(s in STAGE_MIX for s in names), f'unknown stage in {stages!r}: {STAGES}'
        w = np.array([float(s in names) for s in STAGES])
    return w / w.sum()
