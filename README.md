# FAX

<!-- markdownlint-disable MD013 -->

The aim of this project is to investigate the age-old question that has plagued the competitive SSBM scene for ages;

_Who is cooler: the generalist or the specialist?_

To answer this question, we train four AI agents using the same approach (imitation learning with a GPT), only their training data differs.

We have three buckets of data:

1. Fox vs Fox games (FvF) aka dittos or mirror matches
2. Games where one player is Fox and the other is any other character (FvX) or (XvF)
3. Games where neither player is Fox (XvX)

Note that the second bucket can be used to train an agent to play as Fox against any other character, but also to play as any other character against Fox.
This is why we have four agents: FvF, FvX, XvF, and XvX.
More on data in the [Data](#data) section.

All agents will be evaluated at the end of their training on their performance in the ditto matchup (FvF).

## Instructions

If you want to play around with this project, please follow these instructions to set up your own dev environment.
When you get stuck, don't hesitate to create an issue!
I'll probably be working on this after my thesis is done in my free time anyway, so I'll gladly help you out.

### Repo setup

This project uses Astral's [uv](https://github.com/astral-sh/uv) with python 3.11.
I highly recommend you install it, as it will make the setup (and running) of this project much easier, as well as all your future python projects.
The very first thing you should do (after installing uv) is cloning this repo.

```sh
git clone git@github.com:Josef-Hlink/fax.git
```

#### Package: fax

Replay parsing uses [peppi-py](https://github.com/hohav/peppi-py) (0.8.6 or newer), a python wrapper around the rust package [peppi](https://github.com/hohav/peppi).
It ships prebuilt wheels on PyPI, so there is nothing to clone or compile.

To create a .venv and install the dependencies, run a simple `uv sync --extra peppi` in the top-level of this repo,
or just `uv sync` if you only want to train on existing datasets (the data prep and evaluation scripts need peppi).

If you use nix, the repo's flake provides a devShell with python 3.11, uv and the library paths the wheels need (`nix develop`, or `direnv allow`).

If you really don't want to use uv, you can also do it manually with the following commands:

```sh
python3 -m venv .venv  # make sure your python binary is 3.11 (or higher)
source .venv/bin/activate
pip install -e .[peppi]  # pulls deps from pyproject.toml in editable mode
# pip install -e .  # <-- without peppi
```

If you're not using uv, simple replace `uv run <script>` with `python3 <script>` in the rest of these instructions.

#### Configuration

In the top-level of this repo you'll find [defaults.toml](defaults.toml).
This file, together with [config.py](fax/config.py), is used to configure the project.
Any runnable script (marked by a `#!/usr/bin/env python3` shebang) will expose (a subset of) these parameters as command-line arguments, but if you modify defaults.toml you'll rarely have to pass any arguments manually.
For more info on every parameter, see [help.toml](help.toml), I highly recommend you give this a read, as it's the closest thing to an actual documentation page we have right now.
This file is also where the argparser gets its help text from.

Some parameters you'll definitely want to change are the paths to your slippi binary and your SSBM .iso file.
More on those in the next section.

### External dependencies

To install and configure the Slippi launcher please see [slippi.gg](https://slippi.gg) for instructions.
This app is not strictly required for making this project work, but its replay viewer is very useful for one-off replay inspection.

In this project I've used [@vladfi1](https://github.com/vladfi1)'s headless build, which also enables fastforward mode, which is hugely useful.
The prebuilt binary can be found [on his Ishiiruka fork](https://github.com/vladfi1/slippi-Ishiiruka/releases/download/exi-ai-0.1.0/Slippi_Online-x86_64-ExiAI.AppImage).
You can also find a mainline build [on his dolphin fork](https://github.com/vladfi1/dolphin/releases/download/slippi-nogui-v0.1.0/Slippi_Netplay_Mainline_NoGui-x86_64.AppImage).

You will need to burn your physical SSBM disk to build an .iso file for any of this to work, or you could try some other way to obtain the .iso.

### Data

The data used is gathered from three zipped archives of ranked netplay replays shared with me by, again, vladfi1 aka xpilot.
Each of these archives contains \~130k high-quality\* .slp replays, totalling \~400k replays at \~300GB zipped.

For my experiments I only needed 18.432 (16.384 training + 2.048 validation) games per bucket.
The archives are indexed in full and converted once into pools of zstd-compressed .mds files (\~0.2MB per replay), reading the replays straight out of the archives, so no unzipped .slp files are kept around.
The datasets the agents train on are then copied out of those pools, uncompressed, as one flat array of frames per split (\~3.3MB per replay with `--slim`), so that training can read the few hundred frames it samples from a game without reading the whole game.

#### Full data prep pipeline

Note that I do not mention any paths or CLI arguments to the `uv run` commands below, as you should configure these to suit your own setup in [defaults.toml](defaults.toml).

1. Find the links to the desired ranked archives from [vladfi1's dropbox](https://www.dropbox.com/scl/fo/r9qremhl811h6vl6kadfy/AJo-dt9-WC47Qm-s2eRlh9U?rlkey=jn88morgmcy1f1qvc030z5rrd&e=1&st=c6kexo8v&dl=0).
    I pulled the first three.
2. Download them with wget (or any other download manager).
    I ran three instances of wget in parallel (`wget --show-progress -O ./ranked-anonymized-{1,2,3}.zip <link to archive>`), as each download took about an hour to complete with very decent connectivity.
3. Run `uv run fax/dataprep/index_slp.py` to index every usable replay in the archives into an sqlite database: its bucket, characters, stage, ranks and where it is in its archive.
    Nothing is extracted. This takes about five minutes per archive; a rerun only looks at what is new.
4. Run `uv run fax/dataprep/slp_to_mds.py` to convert every indexed replay into pools of zstd-compressed MDS shards, one pool per bucket and archive.
    This is the slow step, at 2 to 3 seconds per replay and core: about 7 hours per archive with 16 workers.
    It goes on where it left off when interrupted, and once an archive is converted you can delete it; keep the index.
5. Run `uv run fax/dataprep/build_dataset.py` to copy `n-samples` + `n-val-samples` replays per bucket out of the pools into the datasets for training (`frames.bin` and its index per split, see [frames.py](fax/dataprep/frames.py)).
    For 32.768 + 4.096 replays that is about 25 minutes and 120 to 150GB per bucket; put the bucket you train on on your fastest disk.
    No replay is parsed here, so making another dataset later is cheap.
    The index remembers which split a replay went to, so a bigger dataset contains the smaller one.
    With `--slim` the datasets leave out the projectiles and ranks, which the agents don't use: that is 42% less to store and to read while training.
6. Run `uv run fax/dataprep/stats.py` to calculate the statistics for each of the input features in the datasets.
    These stats are needed for input normalization during training.
    This takes a few minutes per bucket.

\* _high-quality in the sense that the replays are from ranked netplay matches (diamond+, so the players are at least decent), and fox is well-represented in the dataset.
However; not all files were usable (corrupted files, unfinished games, etc.).
Luckily we have plenty of data to work with, so I could afford to be picky._

### Training

Once you have your data ready, you can start training the agents.
TODO: write more about training here.

### Evaluation

TODO: write more about evaluation here.

### Closing notes

If you have any questions or suggestions, please don't hesitate to open an issue or a PR.
The best way to reach me is probably via discord (@jorg0mel).
Due to some hardware limitation, I could not realize all the experiments I had intially planned on doing.
In the future, I would like to upgrade my PC or look into some cloud solutions, but that's for another day.

Here are the relevant specs of the setup I was able to run this project on:

- CPU: Intel i7-12700K (8P+4E/20T)
- GPU: NVIDIA GeForce RTX 3080Ti (12GB VRAM/10240 CUDA cores)
- RAM: 16GB DDR4 (3600MHz)
- Storage: 1TB gen4 NVMe SSD + 500GB gen3 NVMe SSD
- OS: Ubuntu 22.04.5 LTS
