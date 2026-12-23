#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PPO self-play as fax/rl/selfplay.py, with the games in melee-sim-light instead of Dolphin: all
of them (`n-workers`, Fox dittos on Battlefield) in one batch of the simulator, stepped by the
GPU process between frames, so no emulator process is needed and the games are only as slow as
the GPU. The rewards, game ends, seats, windows and update are selfplay's; the agents see what
they would see in Dolphin (fax/rl/sim.py). No replays are written.

Weights go to data/weights/<name>/ as in selfplay; `touch jdh/stop-rl` ends the run after the
iteration under way, saving first (Ctrl-C ends it at once, unsaved).
"""

from pathlib import Path

import attr
from loguru import logger

from fax.config import get_cfg_defaults, setup_logger, with_model_cfg
from fax.processing.preprocessor import Preprocessor
from fax.rl import fastplay
from fax.rl.selfplay import (
    opponent_runs,
    opponents,
    parse_config,
    play_and_learn,
    seat_characters,
    seat_plan,
)
from fax.rl.sim import SimEnv, SimGames, SimShards
from fax.utils.runs import weights_file


def main() -> None:
    def extra(parser) -> None:
        parser.add_argument(
            '--sim-data',
            default='data/msl',
            help="The simulator's game data, extracted from the ISO (MSL_DATA_DIR).",
        )
        parser.add_argument(
            '--shards', type=int, default=1, help='Processes that step the games (fax/rl/sim.py).'
        )
        parser.add_argument(
            '--fast',
            action='store_true',
            help='Play with fax/rl/fastplay.py: the games in two halves of --shards processes '
            'each, everything on the card in one launch a frame. Needs --sliding.',
        )

    # many games in a batch, so fewer frames of each per iteration
    rl, args = parse_config(__doc__, extra, n_workers=256, n_self=128, rollout=256)
    cfg = get_cfg_defaults()
    setup_logger(Path(cfg.paths.logs) / 'simplay.log')
    logger.info(f'RL config (simulator): {attr.asdict(rl)}')

    seats = seat_plan(rl.n_workers, rl.n_self, len(opponents(rl)))
    run_names = [rl.start, *opponent_runs(rl)]
    weights = [weights_file(cfg.paths.weights, r) for r in run_names]
    pres = [Preprocessor(with_model_cfg(cfg, w), w.with_suffix('.stats.json')) for w in weights]
    assert len({p.seq_len for p in pres}) == 1, 'the agents differ in seq_len'

    stop_file = Path('jdh/stop-rl').resolve()
    stop_file.unlink(missing_ok=True)
    if args.fast:
        # learning next to the graph replay crashed the card's driver, four times out of four
        assert not rl.overlap, '--fast plays and learns in turns: leave out --overlap'
        kw = dict(
            data_dir=args.sim_data, character=rl.character, stages=rl.stages, sdi_cap=rl.sdi_cap
        )
        try:
            fastplay.play_and_learn(rl, cfg, kw, args.shards, args.resume, stop_file)
        except KeyboardInterrupt:
            logger.info('Interrupted')
        logger.info('Self-play ended')
        return
    # each game's characters: dittos, or with opponent_character the anchors' own
    pairs = seat_characters(rl, seats)
    kw = dict(
        seed=rl.seed,
        data_dir=args.sim_data,
        character=rl.character,
        pairs=pairs,
        stages=rl.stages,
        sdi_cap=rl.sdi_cap,
    )
    sim = (
        SimShards(rl.n_workers, args.shards, **kw)
        if args.shards > 1
        else SimGames(rl.n_workers, **kw)
    )
    try:
        play_and_learn(rl, cfg, seats, args.resume, stop_file, SimEnv(sim, pres, seats))
    except KeyboardInterrupt:
        logger.info('Interrupted')
    finally:
        sim.close()
    logger.info('Self-play ended')


if __name__ == '__main__':
    main()
