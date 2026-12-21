# -*- coding: utf-8 -*-

"""
The cast: every character by its two-letter code, as sets name them, with the IDs other tools
know it by. A set is named `<learner>v<opponent>`: FXvA is every Fox's side against anyone,
MTvA every Marth's, FXvFX the Fox dittos. Two letters are a character, one a wildcard: A is any
character, X any but Fox (XvA is every side that isn't a Fox's, XvX the games without a Fox).
"""

from typing import Dict, Final, Optional

import attr


@attr.s(auto_attribs=True, frozen=True)
class Character:
    code: str  # two capitals, as in set names
    name: str
    slippi: int  # Slippi's external ID, as in replays and the index
    internal: int  # the game's internal ID, as libmelee and melee_sim number them
    melee: str  # libmelee's name
    msl: str  # melee_sim's name


CAST: Final[tuple[Character, ...]] = (
    Character('FX', 'Fox', 2, 1, 'FOX', 'FOX'),
    Character('FL', 'Falco', 20, 22, 'FALCO', 'FALCO'),
    Character('CF', 'Captain Falcon', 0, 2, 'CPTFALCON', 'FALCON'),
    Character('MT', 'Marth', 9, 18, 'MARTH', 'MARTH'),
    Character('SK', 'Sheik', 19, 7, 'SHEIK', 'SHEIK'),
    Character('PC', 'Peach', 12, 9, 'PEACH', 'PEACH'),
    Character('JP', 'Jigglypuff', 15, 15, 'JIGGLYPUFF', 'JIGGLYPUFF'),
    Character('SM', 'Samus', 16, 13, 'SAMUS', 'SAMUS'),
    Character('LG', 'Luigi', 7, 17, 'LUIGI', 'LUIGI'),
    Character('IC', 'Ice Climbers', 14, 10, 'POPO', 'ICE_CLIMBERS'),
    Character('GN', 'Ganondorf', 25, 25, 'GANONDORF', 'GANONDORF'),
    Character('DR', 'Dr. Mario', 22, 21, 'DOC', 'DRMARIO'),
    Character('PK', 'Pikachu', 13, 12, 'PIKACHU', 'PIKACHU'),
    Character('YS', 'Yoshi', 17, 14, 'YOSHI', 'YOSHI'),
    Character('DK', 'Donkey Kong', 1, 3, 'DK', 'DONKEY_KONG'),
    Character('LK', 'Link', 6, 6, 'LINK', 'LINK'),
    Character('NS', 'Ness', 11, 8, 'NESS', 'NESS'),
    Character('MR', 'Mario', 8, 0, 'MARIO', 'MARIO'),
    Character('MW', 'Mewtwo', 10, 16, 'MEWTWO', 'MEWTWO'),
    Character('GW', 'Game & Watch', 3, 24, 'GAMEANDWATCH', 'GAMEWATCH'),
    Character('RY', 'Roy', 23, 26, 'ROY', 'ROY'),
    Character('BW', 'Bowser', 5, 5, 'BOWSER', 'BOWSER'),
    Character('YL', 'Young Link', 21, 20, 'YLINK', 'YOUNG_LINK'),
    Character('ZD', 'Zelda', 18, 19, 'ZELDA', 'ZELDA'),
    Character('KB', 'Kirby', 4, 4, 'KIRBY', 'KIRBY'),
    Character('PU', 'Pichu', 24, 23, 'PICHU', 'PICHU'),
)
BY_CODE: Final[Dict[str, Character]] = {c.code: c for c in CAST}

# the sets the 32k buckets hold, by the bucket: who learns is decided per game (dataloader.py)
BUCKET_SETS: Final[Dict[str, str]] = {
    'FXvFX': 'twofox',
    'FXvX': 'onefox',
    'XvFX': 'onefox',
    'XvX': 'nofox',
}
# the names sets had before the cast had codes; runs saved then still carry them
OLD_SET_NAMES: Final[Dict[str, str]] = {
    'FvF': 'FXvFX',
    'FvX': 'FXvX',
    'XvF': 'XvFX',
    'XvX': 'XvX',
    'FvA': 'FXvA',
    'XvA': 'XvA',
    'MvA': 'MTvA',
}


def character(name: str) -> Character:
    """A character by its code (MT), or by libmelee's or melee_sim's name (MARTH), any case."""
    upper = name.upper()
    for c in CAST:
        if upper in (c.code, c.melee, c.msl):
            return c
    raise ValueError(f"no character '{name}': codes are {', '.join(BY_CODE)}")


def set_name(name: str) -> str:
    """The current name of a set, which may be one it had before the codes (FvA is FXvA)."""
    return OLD_SET_NAMES.get(name, name)


def learner(matchup: str) -> Optional[Character]:
    """The character a learner set (MTvA) learns from: None for the others."""
    matchup = set_name(matchup)
    if matchup.endswith('vA') and matchup[:-2] in BY_CODE:
        return BY_CODE[matchup[:-2]]
    return None


def is_learner_set(matchup: str) -> bool:
    """
    A set that names the players it learns from per game in egos.npy: XvA, AvA (every player) and
    every <code>vA.
    """
    return set_name(matchup) in ('XvA', 'AvA') or learner(matchup) is not None


def set_dir(matchup: str) -> str:
    """The folder a set lives in under the views: its bucket, or its name in lowercase."""
    matchup = set_name(matchup)
    if matchup in BUCKET_SETS:
        return BUCKET_SETS[matchup]
    if not is_learner_set(matchup):
        raise ValueError(f"no set '{matchup}': {', '.join(BUCKET_SETS)}, XvA or <code>vA")
    return matchup.lower()


def learns_fox(matchup: str) -> bool:
    """Whether a set's learner is a Fox: those are worth validating on the Fox dittos too."""
    return set_name(matchup) in ('FXvFX', 'FXvX', 'FXvA')
