#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ruff: noqa: E501

"""
Play an agent yourself, in Dolphin, at full speed.

    python fax/eval/play.py league1-anchored-384/league1-anchored-384-i1000 [--stage BATTLEFIELD]

You are on port 1 with a GameCube controller (Mayflash or official adapter, in Wii U mode); the
agent is on port 2 and plays the character it learned. It goes to the character select screen by
itself and picks its own character; you pick yours, press Start and pick a stage. Between games
only you press buttons. Ctrl-C ends it. The replays are in <replays>/human/<agent>.

It needs a Dolphin that draws, so it uses the Slippi Launcher's (--exe for another one). Dolphin
waits for the agent on every frame, so the agent never misses one; if it is slow, the game is.
"""

import argparse
import shutil
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import melee
import numpy as np
import torch
from loguru import logger
from tensordict import TensorDict

from fax.config import CFG, create_parser, parse_args, with_model_cfg
from fax.eval.run_eval import agent_character, mock_framedata_as_tensordict
from fax.model import Model
from fax.processing.preprocessor import Preprocessor
from fax.rl.sdi_cap import SdiCap, stick_axes
from fax.utils.cast import character
from fax.utils.constants import PLAYER_1_PORT, PLAYER_2_PORT
from fax.utils.emulator_helper import find_open_udp_ports, send_controller_inputs
from fax.utils.gamestate_utils import extract_eval_gamestate_as_tensordict

NETPLAY = Path('~/.config/Slippi Launcher/netplay/Slippi_Online-x86_64.AppImage').expanduser()
SCALES = {1: 2, 2: 4, 3: 6, 4: 7}  # Ishiiruka's numbers for multiples of 640x528
IN_GAME = (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH)


def _dolphin_version(path: str, original=melee.console.get_dolphin_version):
    """libmelee's, which can't read the version of the Launcher's own Ishiiruka on Linux."""
    try:
        return original(path)
    except ValueError:
        build = melee.console.DolphinBuild.NETPLAY
        return melee.console.DolphinVersion(mainline=False, version='', build=build)


melee.console.get_dolphin_version = _dolphin_version


class Agent:
    """One agent with its window of the last frames, for one game at a time."""

    def __init__(self, cfg: CFG, weights: Path, temperature: float) -> None:
        cfg = with_model_cfg(cfg, weights)
        assert cfg.model.frame_skip == 1, f'{weights}: frame skip plays in the sim only'
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.pre = Preprocessor(cfg, weights.with_suffix('.stats.json'))
        model = Model(self.pre, cfg)
        model.load_state_dict(torch.load(weights, map_location='cpu'))
        self.model = model.eval().to(self.device)
        self.temperature = temperature
        self.seq_len = self.pre.seq_len
        mock = self.pre.preprocess_inputs(
            mock_framedata_as_tensordict(self.pre.trajectory_sampling_len), 'p2'
        )[-1]
        self.window: TensorDict = torch.stack([mock] * self.seq_len).unsqueeze(0).to(self.device)  # type: ignore
        self.n = 0
        for _ in range(20):  # the first passes are slow
            self._forward(0)

    def new_game(self) -> None:
        self.n = 0

    @torch.no_grad()
    def _forward(self, at: int) -> Dict[str, Any]:
        out = self.model(self.window, temperature=self.temperature)[0, at].cpu()
        return self.pre.postprocess_preds(out, temperature=self.temperature)

    def act(self, gamestate: melee.GameState) -> Dict[str, Any]:
        frame = self.pre.preprocess_inputs(extract_eval_gamestate_as_tensordict(gamestate), 'p2')
        full = self.n >= self.seq_len
        at = min(self.n, self.seq_len - 1)
        for key, window in self.window.items():
            if full:
                window[0, :-1] = window[0, 1:].clone()
            window[0, at] = frame[-1][key].to(self.device)
        self.n += 1
        return self._forward(at)


def play(cfg: CFG, args: argparse.Namespace) -> None:
    weights = cfg.paths.weights / f'{args.agent}.pth'
    if not weights.exists():
        raise SystemExit(f'{weights} does not exist')
    learned = agent_character(weights.parent) or character(cfg.eval.character)
    agent = Agent(cfg, weights, cfg.eval.temperature)
    logger.info(f'{weights.stem} plays {learned.name} on port 2')

    replays = cfg.paths.replays / 'human' / weights.stem
    replays.mkdir(parents=True, exist_ok=True)
    home = replays.parent / 'dolphin'  # its own, and kept: a new one compiles every shader again
    # but not its settings, nor its pipes: Dolphin waits for input on every pipe it finds, also on
    # one that a run with --cpu left behind
    for old in ('Config', 'Pipes'):
        shutil.rmtree(home / old, ignore_errors=True)
    (home / 'Config').mkdir(parents=True, exist_ok=True)
    (home / 'Config' / 'GFX.ini').write_text(
        f'[Settings]\nEFBScale = {SCALES[args.scale]}\nFullAsyncShaderCompilation = True\nShowFPS = False\n'
    )
    console = melee.Console(
        path=args.exe.as_posix(),
        dolphin_home_path=home.as_posix(),
        tmp_home_directory=False,
        copy_home_directory=False,
        replay_dir=replays.as_posix(),
        blocking_input=True,
        slippi_port=find_open_udp_ports(1, min_port=51441)[0] if args.free_port else 51441,
        online_delay=0,
        setup_gecko_codes=True,
        fullscreen=args.fullscreen,
        gfx_backend=args.gfx,
        disable_audio=args.mute,
    )
    human_type = melee.ControllerType.STANDARD if args.cpu else melee.ControllerType.GCN_ADAPTER
    human = melee.Controller(console=console, port=PLAYER_1_PORT, type=human_type)
    ours = melee.Controller(console=console, port=PLAYER_2_PORT, type=melee.ControllerType.STANDARD)
    menu = melee.menuhelper.MenuHelper()
    me = melee.Character[learned.melee]
    stage = melee.Stage[args.stage] if args.stage else None

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    cap = SdiCap(1, args.sdi_cap) if args.sdi_cap >= 0 else None
    sent = (0.5, 0.5)
    took: List[float] = []
    last: Optional[int] = None
    missed = games = 0
    told = False

    def report() -> None:
        if len(took) > 60:
            fps = (len(took) - 1) / (time.perf_counter() - began)
            logger.info(
                f'Game {games}: {len(took) / 60:.0f} s at {fps:.1f} frames a second. The agent took '
                f'{np.median(took):.1f} ms a frame ({np.percentile(took, 99):.1f} at the 99th '
                f'percentile, {max(took[60:]):.0f} at most) and missed {missed}'
            )

    began = 0.0
    console.run(iso_path=cfg.paths.iso.as_posix())
    try:
        if not console.connect():
            raise SystemExit('Could not connect to Dolphin')
        if not ours.connect() or (args.cpu and not human.connect()):
            raise SystemExit('Could not connect the controllers')
        t_end = time.time() + args.seconds if args.seconds else float('inf')
        while time.time() < t_end:
            gamestate = console.step()
            if gamestate is None:
                continue
            if gamestate.menu_state in IN_GAME:
                if last is None or gamestate.frame < last:
                    agent.new_game()
                    if cap is not None:
                        cap.reset(np.arange(1))
                    sent, took, missed, began = (0.5, 0.5), [], 0, time.perf_counter()
                    games += 1
                    logger.info(f'Game {games} on {gamestate.stage.name}')
                elif last is not None:
                    missed += gamestate.frame - last - 1
                last = gamestate.frame
                if PLAYER_2_PORT not in gamestate.players or len(gamestate.players) != 2:
                    continue
                start = time.perf_counter()
                inputs = agent.act(gamestate)
                state = gamestate.players[PLAYER_2_PORT]
                main = (float(inputs['main_stick'][0]), float(inputs['main_stick'][1]))
                if cap is not None:
                    hold = cap.filter(
                        stick_axes(np.array([main])),
                        np.array([state.action.value]),
                        np.array([state.hitlag_left], np.float32),
                    )
                    if hold[0]:
                        main = sent
                        inputs['main_stick'] = main
                sent = main
                send_controller_inputs(ours, inputs)
                took.append(1000 * (time.perf_counter() - start))
                continue
            if last is not None:
                report()
                ours.release_all()
                last = None
                continue
            if gamestate.menu_state in (melee.Menu.MAIN_MENU, melee.Menu.PRESS_START):
                menu.choose_versus_mode(gamestate, ours)
            elif gamestate.menu_state == melee.Menu.CHARACTER_SELECT:
                if not told:
                    logger.info('Pick your character on port 1')
                    told = True
                menu.choose_character(me, gamestate, ours, cpu_level=0, costume=0)
            elif gamestate.menu_state == melee.Menu.STAGE_SELECT and stage is not None:
                menu.choose_stage(stage, gamestate, ours, me)
            elif gamestate.menu_state == melee.Menu.STAGE_SELECT and me is melee.Character.SHEIK:
                ours.press_button(melee.Button.BUTTON_A)  # held while loading: Sheik, not Zelda
            else:
                ours.release_all()
            if args.cpu:  # what you would do
                if gamestate.menu_state == melee.Menu.CHARACTER_SELECT:
                    ready = getattr(gamestate.players.get(PLAYER_2_PORT), 'coin_down', False)
                    menu.choose_character(
                        melee.Character.FOX, gamestate, human, costume=0, start=ready
                    )
                elif gamestate.menu_state == melee.Menu.STAGE_SELECT and stage is None:
                    menu.choose_stage(
                        melee.Stage.BATTLEFIELD, gamestate, human, melee.Character.FOX
                    )
                elif gamestate.menu_state == melee.Menu.POSTGAME_SCORES:
                    menu.skip_postgame(human)
                else:
                    human.release_all()
    except KeyboardInterrupt:
        logger.info('Stopped')
    finally:
        if last is not None:
            report()
        console.stop()
        logger.info(f'Replays: {replays}')


if __name__ == '__main__':
    parser = create_parser({'PATHS': 'iso weights replays', 'EVAL': 'temperature character'})
    parser.add_argument('agent', help='run/checkpoint, for example rl-marth-100/rl-marth-100-i1000')
    parser.add_argument('--stage', help='A stage the agent picks (BATTLEFIELD); default: you pick.')
    parser.add_argument(
        '--sdi-cap', type=int, default=2, help='SDIs per hit for the agent; -1: any.'
    )
    parser.add_argument('--exe', type=Path, default=NETPLAY)
    parser.add_argument(
        '--gfx', default='Vulkan', help="Dolphin's graphics backend: Vulkan or OGL."
    )
    parser.add_argument('--scale', type=int, default=4, choices=SCALES, help='Times 480p.')
    parser.add_argument('--fullscreen', action='store_true')
    parser.add_argument('--mute', action='store_true')
    parser.add_argument(
        '--cpu', action='store_true', help='Nobody on port 1: a standing Fox, to test.'
    )
    parser.add_argument(
        '--seconds', type=float, default=0, help='Stop after this long (with --cpu).'
    )
    parser.add_argument('--free-port', action='store_true', help='Not on the default Slippi port.')
    args = parser.parse_args()
    play(parse_args(args, __file__), args)
