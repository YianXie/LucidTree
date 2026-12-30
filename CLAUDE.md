# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LucidTree is a Go (board game) AI engine with a Django REST API. It combines a policy-value neural network with MCTS and minimax search to analyze board positions.

## Commands

All commands use `uv` as the package manager (install via `curl -LsSf https://astral.sh/uv/install.sh | sh`).

```bash
# Setup
uv sync --dev

# Run Django API server (port 9000)
make runserver

# Testing
make test                                                  # All tests
uv run pytest tests/test_board_rules.py -v                # Single file
uv run pytest tests/test_board_rules.py::test_function -v # Single test

# Code quality (all run in CI)
make format      # ruff import sort + ruff format
uv run ruff check .          # lint, incl. import sorting (I) and bandit rules (S)
uv run ruff format --check .
uv run ty check              # type checking (config in [tool.ty] in pyproject.toml)
uv run pip-audit

# Run all CI checks locally
make ci-local

# Migrations
uv run python -m api.manage makemigrations
uv run python -m api.manage migrate

# Download a pretrained checkpoint from huggingface.co/YianXie/LucidTree into models/
# (models/ is gitignored; default v1, `--model v2`/`v3`/`all` for the others, `--skip-existing` keeps files
# already there; the API serves v3 by default). Validates the file and exits non-zero on a bad download.
uv run python -m scripts.download_checkpoint
make setup    # uv sync --dev + download v1/v2/v3/v3-9x9 (skipping existing) + migrate; `make models` = downloads only
# Training data from huggingface.co/datasets/YianXie/LucidTree into data/ (skips what is there):
# raw (default) = pro -> data/raw/sgf + kata1 -> data/raw/kata1/sgf; pro, kata1; v1/v2/v3 = shards; all
make data DATA=raw    # = uv run python -m scripts.download_data --data raw

# v2 network: build shards from SGFs, then train (cosine LR, MPS/CUDA/CPU auto-detected)
uv run python -m lucidtree.nn.datasets.build_v2 --input data/raw/sgf/19x19 --output data/processed_v2
uv run python -m lucidtree.nn.datasets.build_v2 --input data/raw/sgf data/raw/kata1/sgf --output data/processed_v3
uv run python -m lucidtree.nn.train --arch v2 --epochs 20          # writes models/v2.pt
uv run python -m lucidtree.nn.train --arch v3 --epochs 5           # v2 net on pro + kata1, writes models/v3.pt
# RL (plan phase 2): fine-tune v3 on a self-play generation + 1% of the v3 shards (visit-distribution policy targets)
uv run python -m lucidtree.nn.train --arch v3 --init-from models/v3.pt --data data/selfplay/gen000 data/processed_v3:0.01 \
    --out models/gen001.pt --lr 2e-4 --warmup-steps 200 --epochs 2
uv run python -m lucidtree.nn.train                               # v1, as before (add --resume)
# 9x9: shards from the kata1 archives, then fine-tune a v2-architecture network (value head for komi 6.5, Chinese rules)
uv run python -m lucidtree.nn.datasets.build_v2 --board-size 9 --input data/raw/kata1/sgf --output data/processed_9x9 \
    --kata1-min-komi 4 --kata1-max-komi 10 --min-moves 10
uv run python -m lucidtree.nn.train --arch v3 --init-from models/v3.pt --data data/processed_9x9 --out models/v3-9x9.pt \
    --value-komi-range 5.5 6.5 --lr 2e-4 --warmup-steps 200 --epochs 10 --amp off

# GTP engine (stdin/stdout) and Elo match runner (see "Measuring Strength" in README)
uv run python -m lucidtree.gtp --model models/v1.pt --sims 400
uv run python -m scripts.match --engine-a "python -m lucidtree.gtp --threads 1" \
    --engine-b "gnugo --mode gtp --chinese-rules" --games 50 --parallel 4 --openings data/raw/sgf

# Self-play throughput benchmark (RL plan phase 0): sims/s, worker scaling, games/day, go/no-go
uv run python -m scripts.bench_selfplay --model v3 --out bench-selfplay.json

# RL self-play (plan phase 1): games with the unchanged MCTS -> shards with soft visit targets
uv run python -m lucidtree.selfplay --model v3 --games 2000 --workers 12 --out data/selfplay/gen000 \
    --referee "$HOME/opt/gnugo/bin/gnugo --mode gtp --chinese-rules"
# Same, with network evaluations batched across games on the GPU (plan phase 5)
uv run python -m lucidtree.selfplay --model v3 --games 2000 --device mps --workers 3 --concurrent-games 64 \
    --out data/selfplay/gen000 --referee "$HOME/opt/gnugo/bin/gnugo --mode gtp --chinese-rules"

# RL gate (plan phase 3): candidate vs best under an SPRT; exit 0 = stronger, 1 = not, 3 = undecided
uv run python -m scripts.match --engine-a "python -m lucidtree.gtp --model models/gen002.pt --sims 200 --threads 1" \
    --engine-b "python -m lucidtree.gtp --model models/gen001.pt --sims 200 --threads 1" --name-a gen002 --name-b gen001 \
    --games 400 --parallel 8 --openings data/raw/sgf --sprt --out matches/rl/gen002-vs-gen001
# RL loop (plan phase 4): self-play -> train -> gate -> promote; resumable, state in data/rl/state.json
uv run python -m scripts.rl_loop --best models/gen001.pt --generation 1 --iterations 3 \
    --referee "$HOME/opt/gnugo/bin/gnugo --mode gtp --chinese-rules"   # later runs: drop --best/--generation

# Regenerate the MCTS golden master (only when the search is meant to change)
uv run python tests/golden/generate_golden.py
```

**The MCTS search is under a behavior-preserving constraint.** `tests/test_golden.py`
pins `root.N`/`root.W`/`root.P` for 20 fixed positions at `N=2048`; `root.N` must match
*exactly*. Run it after any change under `mcts/`, `go/board.py` or `nn/features.py`. It
takes ~90s and skips when `models/v1.pt` is absent. It is platform-specific (float32
low bits differ across CPU/BLAS backends), so it is not run in CI: run it locally, on the
machine that generated `golden.npz`. Do not regenerate `golden.npz` to
make a failure go away — a failure on that machine means the search changed.

There is no local GUI (the old `cli/` package and the pygame `interactive_board.py` were
removed). Exercise the engine through the API, from Python, or over GTP (`python -m
lucidtree.gtp`, which any GTP GUI such as Sabaki can drive).

## Architecture

### Repository Layout

```
src/
  lucidtree/      # Go AI engine (Python)
    common/       # paths.py (project-root lookup), logging.py
    go/           # Board, Move, Player, Rules, Game, coordinates, exceptions
    engine/       # analysis.py (algorithm dispatch), winrate.py (per-move winrate)
    mcts/         # Monte Carlo Tree Search (search.py, node.py)
    minimax/      # Alpha-beta pruning
    gtp/          # GTP engine (engine.py, `python -m lucidtree.gtp`) and match runner (match.py)
    katago/       # External KataGo engine: engine.py (`katago analysis` subprocess), analysis.py (request mapping)
    selfplay/     # RL self-play: game.py (one game -> positions), runner.py (workers, shards), batching.py (cross-game batches)
    nn/           # Neural network model, training, inference
      model.py       # PolicyValueModel base, PolicyValueNetwork (v1), ResNetPolicyValueNetwork (v2), build_model
      agent.py       # load_model + pick_moves_{mcts,nn,minimax}, get_policy_value
      features.py    # encode_board (v1, 6 planes), value_to_winrate
      features_v2.py # encode_board_v2 (18 planes), encode_for_model, 8-symmetry helpers
      train.py       # Training loop
      evaluate.py    # Validation/test evaluation
      split.py       # Split a game into training positions
      datasets/      # SGF parsing/tools, gokifu downloader, SGF + precomputed NPZ datasets,
                     # build_v2.py (filtered, bit-packed v2 shards)
  api/            # Django REST API
    api/          # Django project settings + root URLs
    game_api/     # /api/ endpoints (views, serializers, services)
    common/       # Shared exceptions and request-parsing utilities
tests/            # pytest suite
  golden/         # MCTS golden master: generate_golden.py + golden.npz
scripts/          # ci-local.sh, download_checkpoint.py, download_data.py, match.py, bench_selfplay.py, rl_loop.py
data/             # Raw SGF files and processed .npz shards (gitignored)
models/           # Checkpoints v1.pt, v2.pt, v3.pt (gitignored; fetched by download_checkpoint.py)
figures/          # Training plots
docs/             # lucidtree.org landing page: plain HTML/CSS/JS, no build step, deployed to GitHub
                  # Pages by .github/workflows/pages.yml (domain set in repo settings). Update its version list when a new model is published
logs/             # dataset.log, training.log (gitignored)
MODEL_VERSIONS.md # what changed in each model version (v1, v2, v3, ...)
```

### Neural Network (`lucidtree.nn`)

**PolicyValueNetwork** is a 10-layer CNN trunk (128 channels, Conv → GroupNorm → ReLU) with two heads:
- **Policy head**: 1×1 conv down to a 19×19 board map plus a separate pass logit from
  global-average-pooled trunk features → 362 logits
- **Value head**: 1×1 conv → linear stack → `tanh`, i.e. a scalar in `[-1, 1]` for the side to move
  (converted to a winrate percentage by `features.value_to_winrate`)

`features.encode_board` produces the 6 input planes: black stones, white stones, empty points,
side-to-play (all-ones plane when black), last move, ko point. It encodes only the current
position — there is no move history stack.

Model versions and what changed between them are logged in `MODEL_VERSIONS.md`: add an entry
(data, architecture, training settings, results) for every new checkpoint version.

**v2** (`ResNetPolicyValueNetwork`, `--arch v2`; `--arch v3` is the same network on more data): stem + 6 residual blocks × 128 channels
(BatchNorm), KataGo-style global-pooling bias in every 3rd block and in the policy head, pooled
(not flattened) value head; ~1.3× a v1 evaluation on CPU. Its 18 planes (`features_v2.py`) are
own/opponent stones, empty, ones, own/opp groups with 1/2/3+ liberties, ko, the last 6 moves,
and a black-to-move plane. Every model has `feature_set` ("v1"/"v2") and `config()`;
`encode_for_model(model, board)` picks the encoder (MCTS `Node.expand`, `get_policy_value`), and
`build_model(checkpoint["model_config"])` rebuilds the architecture (no `model_config` = v1), so
v1 checkpoints such as the deployed `v1.pt` load unchanged. Code that accepts a network is
typed `PolicyValueModel`.

v2 data (`datasets/build_v2.py`) drops games that are not `--board-size` (default 19), have handicap/setup stones, a
komi outside 5.5–7.5 after `normalize_komi` (Chinese stone komi 3.75/3.8 = 7.5, 2.75/2.8 = 5.5;
scaled `KM[375]` = 3.75 stones), no winner or fewer than 30 moves; splits by
game; and stores one orientation per position bit-packed. Every shard also has float16
`y_search_value`, `y_score`, `weight` and `komi` per position (pro games: outcome, NaN, 1,
normalized komi), plus uint8 `selfplay` (1 = KataGo game). `--input` takes several directories; each game's source is detected from its
root comment (`startTurnIdx=` = KataGo self-play; `--source pro|kata1` forces one). KataGo kata1
self-play SGFs (one game per `.sgf`, or `.sgfs` with one per line; from
katagoarchive.org/kata1/traininggames) keep only positions with KataGo's per-move evaluation
(`<white win> <white loss> <no result> <white score> v=.. weight=..`) and weight > 0, take komi as
written within `--kata1-min-komi`..`--kata1-max-komi` (5.5–8.5), keep AB/AW start positions when
HA <= 1 (the board starts from them), keep draws (`y_value` 0), drop encore-start games and cut at
the first double pass. `PackedPolicyValueDataset(augment=True)`
applies a random one of the 8 symmetries per read (`apply_symmetry` + `POLICY_PERMUTATIONS`).
Its value target is `value_target` = outcome / search / mix (`value_mix`), and with
`value_komi_range` positions outside it get a NaN target: `evaluate.masked_value_mse` leaves them
out of the value loss (normalized by the unmasked count) while the policy trains on everything.
`train.py --value-target` defaults to mix when the shards have search values, and
`--value-komi-range` defaults to 7.0 7.5 and masks only KataGo self-play positions (shard array
`selfplay`); pro positions always train the value head unless `--mask-pro-komi` (`-inf inf` = off).

`train.py` is a CLI (`--help`): per-arch defaults (v1: constant 2.8e-4, `data/processed_v1`,
`models/v1.pt`; v2: peak 1e-3, 1000 warmup steps, cosine to 2%, `data/processed_v2`,
`models/v2.pt`; v3: v2's network and schedule on `data/processed_v3` (pro + kata1), `models/v3.pt`,
5 epochs; v1/v2 default to 10 epochs), `--device auto` (CUDA > MPS > CPU), `--amp` (fp16 on CUDA, bf16 on MPS; off by
default except CUDA). It only resumes with `--resume`, and refuses a checkpoint whose
`model_config` differs.
`PackedPolicyValueDataset.__getitems__` returns whole collated batches (vectorized unpack +
augment), so its DataLoaders use `collate_fn=identity_collate`. `train_one_epoch` logs
samples/s and the share of time spent waiting on the DataLoader every `log_every` batches.
The `--plot` figure (`plot_history`) puts cumulative training positions seen (`samples_seen` in the
checkpoint history, + one training set per completed epoch) on the x-axis, not epochs, so runs on
different dataset sizes compare; resuming a checkpoint without it estimates it from today's set size.

Training (`train.py`) is supervised on professional SGF games (`data/raw/sgf`, ~23k games,
preprocessed into ~300 `.npz` shards under `data/processed_v1/{train,val,test}`), using
cross-entropy on policy (with label smoothing) + MSE on value, with AMP autocast/GradScaler
enabled on CUDA.

**GPU training.** On Linux, `pyproject.toml` pins torch to the CPU-only PyTorch index (the
server and CI have no GPU). On a CUDA box, swap in a CUDA wheel after syncing and keep `uv run`
from syncing it back: `uv pip install --reinstall "torch==<locked version>" --index-url
https://download.pytorch.org/whl/<cuXXX>` (pick the CUDA tag for your driver from pytorch.org),
then `uv run --no-sync python -m lucidtree.nn.train`.

Train with `ShardBlockSampler` (in `datasets/precomputed_dataset.py`), not `shuffle=True`: the
shards are compressed `.npz`, so every read decompresses a whole shard, and the dataset keeps
only a few decompressed shards in memory. The sampler shuffles within blocks of shards so each
shard is decompressed about once per epoch per worker.

### 9×9

The search, GTP engine (`boardsize 9`), match runner (`scripts.match --board-size 9`), API, `build_v2 --board-size 9` and
the trainer work on 9×9; self-play and the RL loop are still 19×19. Sizes come from `board.size` (index helpers in
`go/coordinates.py` take a `board_size` argument, default 19) and from the shards' `board_size`, never from
`BOARD_SIZE`. v2-architecture networks are size-agnostic (`PolicyValueModel.supports_board_size`), v1 is not. The trainer
stores the shards' size in the checkpoint as `board_size`, loaded as `model.trained_board_size` (absent = 19). A 19×19
network plays decent 9×9 moves but its values there are wrong, hence the `/winrate/` check.

9×9 kata1 shards store `build_v2.equivalent_komi` in `komi`: KataGo's games mix scoring rules, and the fair 9×9 komi is 7
under area scoring, 6.5 with a button and 6 under territory scoring, so komi is shifted to the area scale (NaN = `taxALL`
games, never in the value loss). `--value-komi-range 5.5 6.5` then trains the value head for komi 6.5, Chinese rules.

### Search Algorithms (`lucidtree.mcts`, `lucidtree.minimax`)

- **MCTS**: PUCT-based tree search. Each `Node` stores visit counts (N), accumulated values (W), and policy priors (P). The network provides priors and leaf evaluations.
- **Minimax**: Shallow depth-limited alpha-beta pruning with heuristic evaluation. Under a
  time limit it deepens iteratively; depth 1 always completes.
- **Scoring** (`Board.calculate_score`) is a naive area/territory count with **no dead-stone
  removal**: every stone counts as alive and mixed regions count for nobody. It is exact only
  once dead stones have been captured. Changing it would change MCTS terminal values, i.e.
  the search (golden master).
- **NN-only**: Direct network inference with no search.

MCTS specifics worth knowing before touching it:

- `Node.Q` returns `0.0` for unvisited actions. This deviates from AlphaZero (which uses
  FPU reduction) and is **deliberate** — it is a property of the system under study. Do
  not "fix" it.
- `Node.select_action` is NumPy-vectorized via `Q_all()`/`U_all()`. The scalar `Q()`/`U()`
  are kept for the public API. The vectorized versions reproduce the scalar float
  promotions exactly (float64 for `W/N`, a float32 rounding of `policy_weight * c_puct`
  before it meets the float32 prior). Changing those casts changes search results.
- `Board.copy()` — not `copy.deepcopy` — is used to fork boards per simulation. It copies
  the grid, both players (capture counts included), the ko point and the history list.
- `MCTS.run` kwargs beyond the obvious: `use_nn_cache` (default `True`) is a per-search
  transposition cache keyed on the encoded input tensor; hit rates are ~20% on an empty
  board and 1-3% once stones are down. `snapshot_powers_of_two` (default `False`) records
  `root.N` at 1, 2, 4, ... into `root.snapshots`, so one run to N_max yields every smaller
  budget. `MCTS.cache_stats` holds the last run's hit counts.
  `nn_cache` (default `None`) passes a caller-owned cache instead, e.g. one per game:
  `NetworkPicker(nn_cache_size=N)` keeps it across moves (FIFO-trimmed to N entries between
  searches, cleared on `reset`), so a search reuses the evaluations of the previous move's
  subtree with identical results. Self-play defaults to 20,000 (`--nn-cache-size`), GTP to 0.
- Virtual loss, batched leaf evaluation and tree reuse are all deliberately absent: each
  changes which node gets selected, i.e. changes the algorithm.
- `fpu_reduction` (default `None`) is the one opt-in change to selection, for self-play only:
  unvisited actions score `Node.fpu_value()` = the node's mean value (its network value
  before any visit, `Node.nn_value`) minus `fpu_reduction * sqrt(prior mass of visited
  actions)`, times `value_weight`, instead of 0. With `None` the code path and results are
  unchanged (checked bit-identical against main with `compute_golden`). GTP, matches and the
  API never pass it.

`engine/analysis.py::analyze_position` dispatches on the request's `algo` (`"mcts"`, `"nn"`,
`"minimax"`), and handles `params` such as `seed` and `max_time_ms`. Every algorithm is
deterministic by default (no Dirichlet noise, best move taken), so `seed` alone changes nothing:
`params.temperature` only rescales the returned policy numbers. `params.move_temperature` (> 0)
samples `top_moves[0]` from root visits ** (1/T) (MCTS, after the search, so the golden master is
unaffected) or the policy at T (nn); the other top moves keep their order, prediction graphs stay
greedy, minimax ignores it. Draws use numpy's global RNG, so `seed` makes them reproducible. All algorithms require a
19×19 board except mcts/nn with a v2-architecture network (see "9×9" below).

### Strength measurement (`lucidtree.gtp`)

`engine.GtpEngine` is the protocol loop; move choice is a `MovePicker` (`NetworkPicker` wraps
the unmodified `MCTS`/policy head, `RandomPicker` is a network-free baseline). Sampling the first
moves (`--randomize-moves`) and resigning happen in the picker, outside the search, so the
golden master is unaffected. So is passing: the search never visits pass once a side is
winning (`Node.Q` = 0 for unvisited actions), so `NetworkPicker(pass_when_settled=True)` (GTP
default, `--no-pass-when-settled` = off) swaps a choice that fills settled territory
(`endgame.classify_points`) for the best ordinary move, a well-visited invasion, or a pass.
Weak nets also cycle through two or three kos with new moves in between (no exact repetition),
so `avoid_repetition` (positional superko, `--no-avoid-repetition`) and `max_ko_captures` (GTP
default 8, 0 = off; counts one-stone captures per point pair) swap such a move for the next best
or a pass. Without both, ~half of v3-vs-v2 games hit the 450-move cap. `match.py` imports no torch: it runs engines as subprocesses,
keeps the authoritative game record on its own `Board` (illegal move or genmove error =
forfeit, other engine failures = void; a timed-out engine is killed and restarted, since its
late reply would desync every later command), scores with an optional referee's `final_score`
(else the naive count), and reports Elo with a 95% CI. Engine default rules are `chinese`.

### RL self-play (`lucidtree.selfplay`)

`python -m lucidtree.selfplay` plays games with the unmodified `MCTS` through a GTP
`NetworkPicker` (same pass/superko/ko-capture endings as matches) and writes `build_v2`-layout
shards to `<out>/{train,val}`, plus `games.jsonl`, `summary.json` and optional `sgf/`. Self-play
only adds things outside the search: root Dirichlet noise via `NetworkPicker.search_kwargs`
(empty by default, so GTP/matches are unchanged), visit sampling for the first 30 moves at
temperature 0.8 (`NetworkPicker.sample_temperature`, default 1.0 = proportional), playout cap
randomization (25% of moves at 400 sims with noise, the rest at 80 without), and resigning from
the root value of full searches only (not before move 60: at temperature 1 with no floor, most
trial games resigned within ~30 moves) with 20% no-resign games to measure false resigns. Extra shard arrays:
`pi_idx`/`pi_prob` (top-32 visit distribution), `full_search` (only those should train the
policy), `generation`; `y_policy` is the most-visited move and `y_search_value` the root value.
`selfplay` = 2 for these games, so the trainer's kata1 komi mask (`selfplay` == 1) skips them.
Every self-play search also passes `fpu_reduction` (`--fpu-reduction`, default 0.4, `off` = the unmodified
search): with Q = 0 for unvisited moves the side that thinks it is losing prefers moves it never searched,
so a value head leaning to one colour reinforces itself (gen001 self-play: Black won 15%, median -38.5 points;
26% with every move at 400 sims).
Games ending in passes or at the 450-move cap are scored by `--referee` (GnuGo `final_score`),
else by the naive count (`scored_by` says which, including "naive (referee failed)" with the
reason in `referee_error`). `RefereeScorer.check()` starts the referee and plays a move before any game, so a
broken `--referee` command fails at once. Homebrew's arm64 GnuGo asserts during scoring: use a source
build (`CFLAGS="-O0 -g -fno-strict-aliasing"`).

`--concurrent-games N` (plan phase 5, `selfplay/batching.py`) batches network evaluations across
games without touching the search: each worker runs N games in threads, each with the unmodified
`MCTS.run` and a `BatchedModel` whose forward pass blocks in a `BatchEvaluator`. When every
registered game thread is waiting, the last one runs the whole batch on `--device`; only one game
thread runs at a time (woken one by one), so there is no evaluator thread and no GIL fight. Referee
scoring runs inside `evaluator.paused()`. Batched (and MPS) outputs differ from batch-1 CPU ones in
the low bits, so games are not bit-identical to a `--concurrent-games 1` run. Python work is serial
per process (use 2-4 workers); `summary.json` reports `mean_batch_size`. Workers also raise the GC
threshold (`runner.GC_THRESHOLD`): ~1.5x on the Python side of a simulation.

Training on it (plan phase 2): `train.py --data` takes several directories, read as one dataset,
each optionally `DIR:FRACTION` of its shards (each must have `train/` shards, else it exits; a missing
`val/`/`test/`, e.g. self-play's `test/`, adds nothing; no test shards at all skips the test evaluation;
the log lists train positions per directory). `--soft-policy auto` (default)
turns on `PackedPolicyValueDataset(soft_policy=True)` when any training shard has `pi_idx`: policy
targets become dense `(B, 362)` distributions (visits where stored, one-hot of `y_policy` elsewhere),
augmented with the planes, and fast-search positions get an all-zero row unless
`--policy-all-searches`. `evaluate.policy_loss` takes index or dense targets, leaves zero rows out and
matches `F.cross_entropy` (label smoothing included) on one-hot rows; accuracy uses the target's argmax.
`--init-from CHECKPOINT` starts from its weights and architecture with a fresh optimizer/schedule and
stores `init_from` in the checkpoint (kept across `--resume`, which it can't be combined with).

The gate and the loop (plan phases 3-4). `MatchConfig.sprt` (`scripts.match --sprt`, `--sprt-elo0/-elo1/-alpha/-beta`,
default H0 0 vs H1 +35 Elo at 5%/5%) makes `--games` a maximum: `match.sprt_status` is Wald's test on wins/losses under
the logistic Elo model (a draw = half of each), and once it decides no new game starts (games under way still count in the score,
but the first verdict stands even if they pull the LLR back inside the bounds).
`scripts.match --out` also writes `summary.json`, and with `--sprt` the exit code is the verdict (0 H1, 1 H0, 3 undecided).
`scripts/rl_loop.py` runs one iteration per generation g: `best` plays `data/selfplay/gen<g>` with `--seed g` (a fixed seed replays the same games while `best` and the resign threshold are unchanged); `models/gen<g+1>.pt` trains
from `best` (`--init-from`) on the last `--window` (4) generations plus `--replay` (`data/processed_v3:0.01`) with
`--shard-cache 16` and `--value-komi-range 0 100` (the loop's `--value-komi-range`; the trainer's 7.0-7.5 default keeps only kata1
games that KataGo's White wins more often, which gave v3 a White value bias: -0.14 mean value with Black to move vs +0.02
actual, and searches then play Black much worse, 25% Black wins in gen001 self-matches vs ~50% on the raw policy); the gate plays candidate vs `best`, and only an H1 verdict promotes (H0 or undecided keeps `best`, whose
next games still join the window). The resign threshold then follows that generation's no-resign games
(`next_resign_threshold`: halved above `--max-false-resign` 5%, x1.25 under half of it, clamped to 0.002-0.05, untouched
under 20 checked games). Each step is a subprocess, skipped when its output is complete (`summary.json` for self-play and the
gate, `current.trained` + the file for the candidate), so rerunning the same command resumes; half-written self-play/gate
directories are renamed `<name>.partial-N`, never deleted. `--selfplay-args/--train-args/--gate-args` pass extra flags
through. `train.py --shard-cache N` (default 4) sets how many shards each loader worker keeps and shuffles together: with
4, batches come from 4 shards at a time, so a mix of small sources arrives in long single-source stretches.

### REST API (`src/api/`)

Routes are mounted under `/api/` (`src/api/game_api/urls.py`):

- `GET /api/health/` — health check: `{"status": "ok", "service": "lucidtree-api", "model": "ok"}`,
  or HTTP 503 with `"status": "degraded", "model": "unavailable"` when `models/v3.pt`
  (the default model) is missing or does not load. `load_model` caches loaded models (keyed by file path, mtime,
  size and device), so neither this nor the analysis endpoints reload the checkpoint per request.
- `POST /api/analyze/` — request: `moves` (list of `[color, point]`), `to_play` (`"B"`/`"W"`),
  `algo`, `params`, `output`, optional `komi` (serializer default **6.5**, unlike
  `constants.KOMI = 7.5`), `rules` (`"japanese"`/`"chinese"`) and `board_size` (9 or 19 = `constants.SUPPORTED_BOARD_SIZES`,
  default 19; also on `/winrate/`). On 9×9 `analysis.require_board_size` answers v1 and minimax with a 400, and `/winrate/` also any model whose `trained_board_size` is not 9.
  Response: `top_moves`, `algorithm`, `stats`. `komi`/`rules` only affect
  `Board.calculate_score` (MCTS terminal nodes, minimax leaves); the network has no komi input.
  The serializer type/range-checks params and output against `settings.LUCIDTREE_LIMITS`,
  a finished game (two passes) is a 400, and `params.model` must be a bare checkpoint name
  (`models/<name>.pt`, default `v3` = `agent.DEFAULT_MODEL_NAME`, `v3-9x9` on 9×9 = `agent.DEFAULT_MODEL_NAMES`; a name that is not on the server is a 400).
- `GET /api/models/` — `{"models": ["v1", "v2", "v3", "v3-9x9"], "default": "v3", "defaults": {"19": "v3", "9": "v3-9x9"}, "board_sizes": {"v3": 19, "v3-9x9": 9, ...}, "katago": {"available": true, "network": "..."}}`:
  the `models/*.pt` checkpoints on this server, i.e. what `params.model` accepts, plus whether KataGo can run
  (`{"available": false, "reason": ...}` otherwise). LucidGo's engine picker reads it.

### KataGo (`lucidtree.katago`)

`params.model == "katago"` (on `/analyze/` and `/winrate/`) routes the request to a locally installed KataGo
instead of a checkpoint (`services.analyze`/`winrate` branch before the LucidTree code; the board is still built
first to validate the moves). `engine.get_engine()` starts one shared `katago analysis` process on first use
(restarted if it died or `KATAGO_PATH`/`KATAGO_MODEL`/`KATAGO_CONFIG` changed) and matches JSON responses to
queries by id; non-JSON stdout lines are skipped (some builds print notices there). KataGo missing →
`KataGoUnavailableError` (a `BadRequestError`, so a 400 with the reason); a rejected query (e.g. illegal move) → 400;
crash/timeout → `KataGoError` (500). `analysis.py` maps `algo` "mcts" → KataGo search (`max_visits`, falling back to
`num_simulations`; `wide_root_noise`; `maxTime` = min(max_time_ms, request budget)) and "nn" → one-visit raw network
ranked by policy; minimax is a 400 and seed is ignored. KataGo's policy/ownership are indexed top-down (y = 0 is GTP
row 19) and are reordered to LucidTree's bottom-up `row * board_size + col` (pass = `board_size ** 2`, so 81 on 9×9). Values are Black's view because
`default_analysis.cfg` sets `reportAnalysisWinratesAs = BLACK`. Extras in the response: `score_lead` (per move and in
stats), `stats.ownership` (with `output.include_ownership`), `stats.network`. `tests/test_katago.py` uses a fake
engine; its real-engine tests need `KATAGO_PATH` + `KATAGO_MODEL`.
- `POST /api/winrate/` — request: `moves`, optional `board_size` and `params` (`device`, `temperature`, `model`).
  Response: `winrate`, a per-move list of `{"black": …, "white": …}` percentages.

There is no hosted deployment: the API runs on the user's own machine, so nothing is rate-limited.
There is no `/admin/`. All three views are unauthenticated (`authentication_classes`/`permission_classes` empty).
Flow: `views.py` → `services.analyze()` / `services.winrate()` → builds a `Board` from the move
list → runs the selected algorithm → serializes results. `BadRequestError` maps to HTTP 400;
anything else is logged and returns HTTP 500.

Django settings use SQLite unconditionally (`src/api/api/settings.py`); there is no Postgres
driver or `DATABASE_URL` handling. ALLOWED_HOSTS is localhost plus the comma-separated
`ALLOWED_HOSTS` env var; CORS allows localhost:8000 and :5173.

### Board Coordinate System

- **GTP notation** (external): `A1`–`T19` (column letter + row number from bottom, no `I`)
- **Internal**: `(row, col)` tuples, 0-indexed from the **bottom-left**: row 0 is GTP row 1,
  so `A1` is `(0, 0)` and `T19` is `(18, 18)`. This matches sgfmill's convention.
- **Pass move**: `(-1, -1)` (`PASS_MOVE_POSITION`); pass index for the policy vector is `361` (`PASS_INDEX`) on 19×19, `coordinates.pass_index(size)` in general

Conversions live in `src/lucidtree/go/coordinates.py` (`gtp_to_row_col`, `row_col_to_gtp`,
`gtp_to_index`, `index_to_gtp`, `row_col_to_index`, `index_to_row_col`).

Key constants (in `src/lucidtree/constants.py`): `BOARD_SIZE=19`, `KOMI=7.5`, `RULES="japanese"`,
`CHANNEL_SIZE=6`, `SHARD_SIZE=50_000`, plus colors `BLACK_COLOR=1` / `WHITE_COLOR=-1` / `EMPTY_COLOR=0`.

### Environment Variables

All optional (`src/api/.env.example` lists them). `ENVIRONMENT` defaults to `development`
(`DEBUG` on, insecure fallback `SECRET_KEY`); `production` requires `SECRET_KEY` and turns on HTTPS
hardening.
