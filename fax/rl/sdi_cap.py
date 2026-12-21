"""
A cap on smash DI: at most `cap` SDI inputs per hitlag window, so an agent cannot SDI on every frame
of hitlag as no human can. Master humans register a median of 0 SDIs per hit, 2 at the 99th
percentile and 5 at most; our RL agents registered a median of 4, up to 12 (21 Dec 2026, 158k
human hits against 6.6k agent ones).

The rule is the game's own, as melee-sim-light implements it (ftCo_Damage_OnEveryHitlag in
ftCo_Damage.c, the stick timers in fighter.c, UCF's f2 SDI in match.c). A frame of hitlag in a
damage state registers an SDI when the main stick's magnitude is at least 0.7 and an axis crossed
0.25 (from inside, or from the other side) on that frame or one of the 3 before, or by UCF's
check for a fast flick. A registered SDI resets the timers, so every SDI needs a fresh crossing.
Entering hitlag in a damage state resets them too.

The filter runs on the inputs an agent is about to send, from what it saw of the frame just
played: its action state and hitlag left. Once a window has had `cap` SDIs, a main stick that would
register another is replaced by the one sent the frame before, which cannot register: a held
stick crosses nothing. The window's last frame (the exit, where DI and ASDI happen) is never
touched, nor is the c-stick, so DI and ASDI stay free.
"""

import numpy as np

TILT = np.float32(0.25)  # an axis's tilt threshold (PlCo)
MAG2 = np.float32(0.7) ** 2  # the least squared stick magnitude that SDIs
WINDOW = 4  # frames a crossing stays fresh
UCF_FLICK = 62 * 62  # UCF: squared change of the raw stick over 2 frames, in 1/80ths
DAMAGE = (75, 91)  # DamageHi1 .. DamageFlyRoll: the states with the SDI callback
FULL = 254  # a timer that has not seen a crossing


def stick_axes(v: np.ndarray) -> np.ndarray:
    """The processed stick the game reads for sent values v (0..1): round(160 v - 80) / 80."""
    return (np.rint(np.asarray(v, np.float32) * 160.0 - 80.0) / 80.0).astype(np.float32)


def _axis(prev: np.ndarray, cur: np.ndarray, timer: np.ndarray) -> np.ndarray:
    """An axis's frames since it crossed TILT: 0 on a crossing, FULL inside it (fighter.c)."""
    pos, neg = cur >= TILT, cur <= -TILT
    held = (pos & (prev >= TILT)) | (neg & (prev <= -TILT))
    return np.where(held, np.minimum(timer + 1, FULL), np.where(pos | neg, 0, FULL))


class SdiCap:
    """
    The cap for `n` players at once (one row each). `filter` takes each player's next main stick
    as processed axis values (-1..1, y up) and the action state and hitlag left of the frame just
    played, and returns the rows whose stick must be the one they sent the frame before.
    """

    def __init__(self, n: int, cap: int):
        self.cap = cap
        self.prev = np.zeros((n, 2), np.float32)  # the stick sent last frame
        self.prev2 = np.zeros((n, 2), np.float32)  # and the frame before
        self.timer = np.full((n, 2), FULL, np.int64)  # per axis, as _axis
        self.count = np.full((n, 2), FULL, np.int64)  # UCF's twin counters
        self.sdis = np.zeros(n, np.int64)  # SDIs in the current window
        self.hitlag = np.zeros(n, np.float32)  # hitlag left a frame ago
        self.capped = 0  # sticks held so far, for logging
        self.open = np.zeros(n, bool)  # in a window that has not been counted yet
        self.per_window = np.zeros(64, np.int64)  # closed windows by the SDIs they registered

    def reset(self, rows: np.ndarray) -> None:
        """A new game for `rows`."""
        self.prev[rows] = 0
        self.prev2[rows] = 0
        self.timer[rows] = FULL
        self.count[rows] = FULL
        self._close(rows)
        self.sdis[rows] = 0
        self.hitlag[rows] = 0

    def _close(self, rows) -> None:
        mask = np.zeros(len(self.open), bool)
        mask[rows] = True
        mask &= self.open
        np.add.at(self.per_window, np.minimum(self.sdis[mask], 63), 1)
        self.open[mask] = False

    def _timers(self, cur: np.ndarray):
        timer = np.stack([_axis(self.prev[:, i], cur[:, i], self.timer[:, i]) for i in (0, 1)], 1)
        count = np.stack([_axis(self.prev[:, i], cur[:, i], self.count[:, i]) for i in (0, 1)], 1)
        return timer, count

    def _fires(self, cur: np.ndarray, timer: np.ndarray, count: np.ndarray) -> np.ndarray:
        strong = (cur**2).sum(1) >= MAG2
        vanilla = (timer < WINDOW).any(1)
        flick = (
            ~(count >= 2).all(1)
            & ((self.prev**2).sum(1) < MAG2)
            & ((np.rint(80 * (cur - self.prev2)) ** 2).sum(1) > UCF_FLICK)
        )
        return strong & (vanilla | flick)

    def filter(self, stick: np.ndarray, state: np.ndarray, hitlag: np.ndarray) -> np.ndarray:
        stick = np.asarray(stick, np.float32).copy()
        hitlag = np.asarray(hitlag, np.float32)
        damage = (state >= DAMAGE[0]) & (state <= DAMAGE[1])
        # a window starts as hitlag begins (or is refreshed by another hit) in a damage state
        start = damage & (hitlag > 0) & ((self.hitlag <= 0) | (hitlag > self.hitlag - 0.5))
        self._close(np.flatnonzero(start | (self.open & ~damage)))
        self.timer[start] = FULL
        self.sdis[start] = 0
        self.open |= start
        self.hitlag = hitlag.copy()
        window = damage & (hitlag > 1)  # the next frame is still in hitlag: it can SDI
        timer, count = self._timers(stick)
        fires = window & self._fires(stick, timer, count)
        hold = fires & (self.sdis >= self.cap)
        if hold.any():
            stick[hold] = self.prev[hold]
            timer[hold], count[hold] = (a[hold] for a in self._timers(stick))
            fires &= ~hold
            self.capped += int(hold.sum())
        self.sdis += fires
        timer[fires] = FULL
        self.timer, self.count = timer, count
        self.prev2, self.prev = self.prev, stick
        return hold
