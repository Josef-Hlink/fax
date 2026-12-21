import json
import os
import sys
import tomllib
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, BooleanOptionalAction, Namespace
from glob import glob
from pathlib import Path
from typing import Dict, List, Type, get_args, get_origin

import attr
from loguru import logger

from fax.utils.cast import set_dir, set_name

# project root; this is <proj>/fax/config.py
_PROJ = Path(__file__).parent.parent.resolve()
with open(_PROJ / 'defaults.toml', 'rb') as f:
    DEFAULTS = tomllib.load(f)
with open(_PROJ / 'help.toml', 'rb') as f:
    HELP = tomllib.load(f)


def _path(p: str | Path) -> Path:
    """Expand env vars (e.g. $XDG_DEVELOPER_DIR) and ~ in a path, and make it absolute."""
    return Path(os.path.expandvars(p)).expanduser().resolve()


@attr.s(auto_attribs=True, frozen=True)
class PathsCFG:
    iso: Path
    exe: Path
    zips: List[Path]
    sql: Path
    mds: Path
    logs: Path
    weights: Path
    replays: Path
    dolphin_home: Path


@attr.s(auto_attribs=True, frozen=True)
class BaseCFG:
    seed: int
    debug: bool
    wandb: bool
    n_gpus: int


@attr.s(auto_attribs=True, frozen=True)
class TrainingCFG:
    batch_size: int
    n_epochs: int
    n_samples: int
    n_val_samples: int
    n_dataworkers: int
    matchup: str
    n_finetune_epochs: int
    finetune_lr_frac: float
    both_perspectives: bool
    n_replays: int
    name: str
    precision: str
    compile: bool
    val_every: int

    def __attrs_post_init__(self):
        """Validate batch_size, n_samples, n_val_samples, and matchup."""
        # powers of 2 checks
        if self.batch_size & (self.batch_size - 1) != 0:
            raise ValueError(f'batch_size must be a power of 2, got {self.batch_size}')
        if self.n_samples & (self.n_samples - 1) != 0:
            raise ValueError(f'n_samples must be a power of 2, got {self.n_samples}')
        if self.n_val_samples & (self.n_val_samples - 1) != 0:
            raise ValueError(f'n_val_samples must be a power of 2, got {self.n_val_samples}')
        # matchup checks
        if self.val_every < 1:
            raise ValueError(f'val_every must be at least 1, got {self.val_every}')
        if self.precision not in ('bf16', 'tf32', 'fp32'):
            raise ValueError(f'precision must be bf16, tf32 or fp32, got {self.precision}')
        # a set's current name, also for a run saved under an old one (FvA is FXvA)
        if self.matchup is not None:
            object.__setattr__(self, 'matchup', set_name(self.matchup))
            set_dir(self.matchup)  # raises for a set that doesn't exist


@attr.s(auto_attribs=True, frozen=True)
class ModelCFG:
    n_layers: int
    n_heads: int
    seq_len: int
    emb_dim: int
    dropout: float
    gamma: float
    inputs: str
    heads: str
    pos: str
    frame_skip: int


# What a model field added later meant for the runs before it, when their saved config lacks it
LEGACY_MODEL_FIELDS = {'pos': 'relative', 'frame_skip': 1}


@attr.s(auto_attribs=True, frozen=True)
class OptimCFG:
    lr: float
    wd: float
    b1: float
    b2: float


@attr.s(auto_attribs=True, frozen=True)
class EvalCFG:
    p1_type: str
    p1_run: str
    p2_type: str
    p2_run: str
    n_loops: int
    n_workers: int
    ffw: bool
    character: str
    temperature: float
    stages: str
    sdi_cap: int


@attr.s(auto_attribs=True, frozen=True)
class CFG:
    paths: PathsCFG
    base: BaseCFG
    training: TrainingCFG
    model: ModelCFG
    optim: OptimCFG
    eval: EvalCFG

    def to_dict(self) -> dict:
        """Convert the CFG dataclass to a dictionary."""
        return {
            'paths': attr.asdict(self.paths),
            'base': attr.asdict(self.base),
            'training': attr.asdict(self.training),
            'model': attr.asdict(self.model),
            'optim': attr.asdict(self.optim),
            'eval': attr.asdict(self.eval),
        }


def create_parser(argnames: Dict[str, str]) -> ArgumentParser:
    """Create and add arguments to an ArgumentParser from a dictionary of argument names and help strings.

    Args:
        argnames: A dictionary where keys are sections (e.g., 'PATHS', 'BASE')
            and values are space-separated argument names (e.g., 'data-dir batch-size').
            You can also expose all args in a section like this: {'MODEL': '*'}.
    Returns: The updated ArgumentParser.
    """
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    for section, names in argnames.items():
        if names == '*':
            names = ' '.join(DEFAULTS.get(section, {}).keys())
        for name in names.split():
            arg_name = f'--{name}'
            help_msg = HELP.get(section, {}).get(name, '')
            default = DEFAULTS.get(section, {}).get(name, None)

            if section == 'PATHS':
                if isinstance(default, list):
                    parser.add_argument(
                        arg_name,
                        type=Path,
                        nargs='+',
                        default=[_path(d) for d in default],
                        help=help_msg,
                    )
                    continue
                default = _path(default)
            if isinstance(default, bool):
                # --flag / --no-flag, so a `true` in defaults.toml is respected and can be overridden
                parser.add_argument(
                    arg_name, action=BooleanOptionalAction, default=default, help=help_msg
                )
            else:
                parser.add_argument(
                    arg_name,
                    type=type(default) if default is not None else str,
                    default=default,
                    help=help_msg,
                )
    return parser


def parse_args(args: Namespace, caller: str) -> CFG:
    """Parse command-line arguments and merge them with defaults from the TOML file.
    Args:
        args: Parsed command-line arguments.
        caller: Name of the calling script (just pass __file__).
    Returns: The complete configuration as a CFG object.
    """
    cli_dict = vars(args)

    def build(section: str, cls: Type):
        values = {}
        for field in attr.fields(cls):
            toml_key = field.name.replace('_', '-')  # default mapping
            cli_key = field.name
            if cli_key in cli_dict and cli_dict[cli_key] is not None:
                val = cli_dict[cli_key]
            else:
                val = DEFAULTS.get(section, {}).get(toml_key)
            # cast to Path object
            if field.type is Path:
                val = _path(val)
            # for zips: List[Path] with globbing
            elif get_origin(field.type) is list and get_args(field.type)[0] == Path:
                # normalize: allow str or list[str|Path]
                raw_vals = val if isinstance(val, list) else [val]
                _val = []
                for v in raw_vals:
                    v_path = _path(v)  # works whether str or Path
                    _val.extend([_path(p) for p in glob(v_path.as_posix())])
                val = _val
            # int, float, bool (and possibly str but we don't use those)
            elif field.type is not None:
                val = field.type(val)
            values[field.name] = val
        return cls(**values)

    cfg = CFG(
        paths=build('PATHS', PathsCFG),
        base=build('BASE', BaseCFG),
        training=build('TRAINING', TrainingCFG),
        model=build('MODEL', ModelCFG),
        optim=build('OPTIM', OptimCFG),
        eval=build('EVAL', EvalCFG),
    )
    setup_logger(Path(f'{cfg.paths.logs / Path(caller).stem}.log'), debug=cfg.base.debug)
    for section_name, section in cfg.__dict__.items():
        for key, value in section.__dict__.items():
            logger.debug(f'Config {section_name}.{key} = {value}')
    return cfg


def cfg_from_dict(d: dict) -> CFG:
    """Rebuild a CFG from the output of CFG.to_dict(), with its paths possibly stored as strings."""

    def build(section: str, cls: Type, values: dict):
        kwargs = {}
        for field in attr.fields(cls):
            # a field added after the run started takes its default
            default = DEFAULTS.get(section, {}).get(field.name.replace('_', '-'))
            if section == 'MODEL':
                default = LEGACY_MODEL_FIELDS.get(field.name, default)
            val = values.get(field.name, default)
            if field.type is Path:
                val = Path(val)
            elif get_origin(field.type) is list and get_args(field.type)[0] == Path:
                val = [Path(v) for v in val]
            kwargs[field.name] = val
        return cls(**kwargs)

    return CFG(
        paths=build('PATHS', PathsCFG, d['paths']),
        base=build('BASE', BaseCFG, d['base']),
        training=build('TRAINING', TrainingCFG, d['training']),
        model=build('MODEL', ModelCFG, d['model']),
        optim=build('OPTIM', OptimCFG, d['optim']),
        eval=build('EVAL', EvalCFG, d['eval']),
    )


def model_cfg_path(weights_path: Path) -> Path:
    """Where training saves the model config of the weights at `weights_path`."""
    return weights_path.with_suffix('.model.json')


def with_model_cfg(cfg: CFG, weights_path: Path) -> CFG:
    """
    `cfg` with the model config that the weights at `weights_path` were trained with, so agents
    of different shapes can play each other. Fields the saved config lacks (it predates them) take
    their value from before they existed (LEGACY_MODEL_FIELDS), else `cfg.model`'s. So do weights
    saved before training wrote a config at all.
    """
    path = model_cfg_path(weights_path)
    saved = json.loads(path.read_text()) if path.exists() else {}
    fields = {f.name for f in attr.fields(ModelCFG)}
    saved = {**LEGACY_MODEL_FIELDS, **saved}
    model = attr.evolve(cfg.model, **{k: v for k, v in saved.items() if k in fields})
    return attr.evolve(cfg, model=model)


def get_cfg_defaults() -> CFG:
    """Get the default configuration as a CFG object."""
    return parse_args(Namespace(), caller=__file__)


_DEBUG_ENABLED = False


def setup_logger(path: Path, debug: bool = False, suppress_stderr: bool = False) -> None:
    """Set up the logger to log to a file and optionally to stderr.
    Args:
        path: Path to the log file.
        debug: If True, set log level to DEBUG, else INFO.
        suppress_stderr: If True, do not log to stderr.
    """
    global _DEBUG_ENABLED
    _DEBUG_ENABLED = debug
    logger.remove()  # remove default logger
    logger.add(path, level='TRACE', enqueue=True)  # always log to file
    if suppress_stderr:
        return
    logger.add(sys.stderr, level='DEBUG' if debug else 'INFO')
    logger.debug('Debug to stderr enabled')
    return


def debug_enabled() -> bool:
    return _DEBUG_ENABLED


if __name__ == '__main__':
    exposed_args = {
        'PATHS': 'iso exe zips sql mds weights logs replays dolphin-home',
        'BASE': 'seed debug wandb n-gpus',
        'MODEL': 'n-layers n-heads seq-len emb-dim dropout gamma',
        'OPTIM': 'lr wd b1 b2',
        'TRAINING': '*',  # NOTE: this exposes all exp args
        'EVAL': '*',
    }
    parser = create_parser(exposed_args)
    args = parser.parse_args()
    cfg = parse_args(args, caller=__file__)
    for section, partial_cfg in cfg.__dict__.items():
        print(f'[{section.upper()}]')
        for k, v in partial_cfg.__dict__.items():
            print(f'{k}: {v}')
