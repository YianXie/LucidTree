# LucidTree

An implementation of Go AI with Neural Network and Monte Carlo Tree Search, similar to AlphaZero.

There is no hosted version: LucidTree runs on your own machine. To use it through the [LucidGo](https://github.com/YianXie/LucidGo) web app, follow LucidGo's quickstart, which sets up both. To run only this API:

```bash
git clone https://github.com/YianXie/LucidTree && cd LucidTree
make setup       # install dependencies (uv), download the v1/v2/v3/v3-9x9 checkpoints
make runserver   # API at http://localhost:9000/api/
```

The [lucidtree.org](https://lucidtree.org) landing page is the static site in [`docs/`](docs), deployed to GitHub Pages by [`pages.yml`](.github/workflows/pages.yml).

## Contents

- [Data and Model Download](#data-and-model-download)
- [Development](#development)
- [REST API](#rest-api)
- [Training the v2 / v3 Network](#training-the-v2--v3-network)
- [Measuring Strength](#measuring-strength)
- [Tests](#tests)
- [CI/CD](#cicd)

## Data and Model Download

- Raw SGFs and processed shards: [YianXie/LucidTree](https://huggingface.co/datasets/YianXie/LucidTree) on Hugging Face
- `.pt` checkpoints (v1, v2, v3, v3-9x9) and model card: [YianXie/LucidTree](https://huggingface.co/YianXie/LucidTree) on Hugging Face

A checkpoint can also be fetched from the command line. It lands in `models/<name>.pt` and is checked before it replaces anything:

```bash
uv run python -m scripts.download_checkpoint               # models/v1.pt, needed by the golden-master tests
uv run python -m scripts.download_checkpoint --model v2    # models/v2.pt
uv run python -m scripts.download_checkpoint --model v3    # models/v3.pt
uv run python -m scripts.download_checkpoint --model v3-9x9    # models/v3-9x9.pt, for 9×9 boards
uv run python -m scripts.download_checkpoint --model all --skip-existing   # whichever are missing (= make models)
```

The data comes down the same way, into `data/` (anything already there is skipped):

```bash
make data            # raw game records: pro games -> data/raw/sgf, kata1 -> data/raw/kata1/sgf (~1.2 GB, 14 GB unpacked)
make data DATA=pro   # just the pro games (6 MB); DATA=kata1 for just the kata1 games
make data DATA=v3    # prebuilt v3 shards -> data/processed_v3 (7.4 GB); also v1 (1.8 GB), v2 (845 MB)
make data DATA=all   # everything
```

`data/`, `models/` and `logs/` are gitignored. See [MODEL_VERSIONS.md](MODEL_VERSIONS.md) for what changed in each model version.

## Development

### Prerequisites

- [uv](https://docs.astral.sh/uv/), which also installs the Python version pinned in `.python-version` (3.14):

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh                          # macOS / Linux
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"  # Windows
  ```

- Optional: [GnuGo](https://www.gnu.org/software/gnugo/) (`brew install gnu-go`) as a referee and sparring partner for [Measuring Strength](#measuring-strength).

### Setup

```bash
git clone https://github.com/YianXie/LucidTree
cd LucidTree
make setup        # uv sync --dev, download models/v1.pt, v2.pt, v3.pt, v3-9x9.pt, migrate
```

No `.env` is needed for local use. `models/v3.pt` is the API's default model, and `models/v1.pt` is needed by some tests.

On Linux, `uv sync` installs the CPU-only PyTorch build. To train on an NVIDIA GPU, see the GPU note in [CLAUDE.md](CLAUDE.md).

### Environment variables

All are optional. The API reads them from the environment or from a `.env` file (`src/api/.env` is the usual place). [`src/api/.env.example`](src/api/.env.example) lists every one with its default:

| Variable                                            | Default             | Purpose                                                                           |
| --------------------------------------------------- | ------------------- | --------------------------------------------------------------------------------- |
| `ENVIRONMENT`                                       | `development`       | `development` turns on `DEBUG`; `production` requires `SECRET_KEY` and HTTPS      |
| `SECRET_KEY`                                        | none                | Django secret key; required when `ENVIRONMENT=production`                         |
| `ALLOWED_HOSTS`                                     | empty               | Extra host names to serve, comma-separated (localhost always works)               |
| `LUCIDTREE_MAX_NUM_SIMULATIONS`                     | `20000`             | Cap on MCTS `num_simulations`                                                     |
| `LUCIDTREE_MAX_MINIMAX_DEPTH`                       | `3`                 | Cap on minimax `depth`                                                            |
| `LUCIDTREE_MAX_TOP_MOVES`                           | `20`                | Cap on `include_top_moves`                                                        |
| `LUCIDTREE_MAX_MOVES`                               | `1000`              | Cap on the length of the move list                                                |
| `LUCIDTREE_REQUEST_TIME_BUDGET_MS`                  | `100000`            | Wall-clock budget per `/analyze/` request (keep it under LucidGo's `API_TIMEOUT`) |
| `SECURE_SSL_REDIRECT` / `SECURE_HSTS_SECONDS`       | `true` / `31536000` | HTTPS hardening, production only                                                  |
| `KATAGO_PATH` / `KATAGO_MODEL` / `KATAGO_CONFIG`    | see [KataGo](#katago) | Where the optional KataGo engine is                                             |

### Everyday commands

```bash
make runserver     # API at http://localhost:9000/api/
make models        # download any missing checkpoints (v1, v2, v3, v3-9x9)
make data          # download the training data (DATA=raw|pro|kata1|v1|v2|v3|all)
make test          # pytest
make format        # ruff import sort + ruff format
make ci-local      # everything CI runs: ruff, ruff format --check, ty, pip-audit, pytest

uv run ruff check .           # lint (includes import sorting and bandit security rules)
uv run ty check               # type check
uv run python -m api.manage migrate   # Django management commands go through api.manage
```

Check the server is up:

```bash
curl http://localhost:9000/api/health/
# {"status": "ok", "service": "lucidtree-api", "model": "ok"}
```

### Project layout

- `src/lucidtree/` is the engine: `go/` (board and rules), `nn/` (networks, features, training, datasets), `mcts/`, `minimax/`, `engine/` (what the API calls) and `gtp/` (GTP engine and match runner).
- `src/api/` is the Django REST API; endpoints live in `game_api/`.
- `scripts/` holds the checkpoint download, the match runner CLI and `ci-local.sh`; `tests/` is the pytest suite.

[CLAUDE.md](CLAUDE.md) describes the architecture in more depth.

### Notes before changing the search

- `tests/test_golden.py` pins MCTS output for 20 positions. Run it after any change under `mcts/`, `go/board.py` or `nn/features.py`. It needs `models/v1.pt`, takes about 90 s, and only reproduces on the machine that generated `tests/golden/golden.npz`, so CI skips it. Don't regenerate the golden file to make a failure go away.
- Scoring counts every stone as alive (no dead-stone removal), and unvisited moves have Q = 0. Both are deliberate.

If something doesn't work, please [open an issue](https://github.com/YianXie/LucidTree/issues).

## REST API

The Django REST Framework API lives in `src/api/`. Start it with `make runserver` (port 9000). All endpoints are unauthenticated.

| Method | Path            | Purpose                                                           |
| ------ | --------------- | ----------------------------------------------------------------- |
| GET    | `/api/health/`  | Health check; 503 when the checkpoint is missing or doesn't load  |
| GET    | `/api/models/`  | Checkpoints on the server (the values `params.model` accepts), the board size each was trained on, the default per size, and whether KataGo is available |
| POST   | `/api/analyze/` | Top moves, winrates and policy for a position                     |
| POST   | `/api/winrate/` | Winrate after every move of a game                                |

Notes on `/analyze/`:

- `board_size` is 19 (default) or 9, on `/analyze/` and `/winrate/`. On 9×9, `params.model` defaults to `v3-9x9`, whose winrates assume komi 6.5 and Chinese rules. It can also be `"katago"` or another LucidTree network with the v2 architecture. A network trained only on 19×19 gives usable moves there but wrong winrates, so `/winrate/` answers it with a 400. v1 and minimax are 19×19 only.
- `algo` is `mcts`, `nn` (network only, no search) or `minimax`. `params.model` picks a checkpoint by name (default `v3`).
- `komi` (default 6.5) and `rules` (`japanese` or `chinese`) only affect end-of-game scoring (terminal nodes in MCTS, every leaf in minimax). The network has no komi input, so `nn` results and most of an MCTS search ignore komi.
- `params.seed` makes a request reproducible without affecting other requests.
- `params.move_temperature` (default 0 = always the best move) samples the first top move, the one to play: from the MCTS visit counts or the network policy, raised to 1/T (1 = proportional, lower = greedier). Without it every request for a position returns the same move; `params.temperature` only rescales the returned policy. Combine it with `params.seed` for a reproducible draw. Minimax and KataGo ignore it.
- Limits are listed under [Environment variables](#environment-variables). There is no rate limiting: the API is meant to run on your own machine.
- Winrates are percentages for both colours: `{"black": …, "white": …}`.
- `params.model: "katago"` analyzes with [KataGo](#katago) instead of a LucidTree checkpoint.

<details>
<summary>Sample Request</summary>

```json
{
  "rules": "japanese",
  "komi": 6.5,
  "to_play": "B",
  "moves": [
    ["B", "D4"],
    ["W", "D16"]
  ],
  "algo": "mcts",
  "params": {
    "num_simulations": 500,
    "c_puct": 1.25,
    "max_time_ms": 1000,
    "temperature": 0.0,
    "seed": 0,
    "select_by": "visit_count"
  },
  "output": {
    "include_top_moves": 5,
    "include_policy": true,
    "include_winrate": true,
    "include_visits": true
  }
}
```

</details>

<details>
<summary>Sample Response</summary>

```jsonc
{
  "top_moves": [
    {
      "move": "Q3",
      "policy": 0.3518323600292206,
      "winrate": { "black": 96.73, "white": 3.27 },
      "visits": 56
    },
    {
      "move": "Q17",
      "policy": 0.15180940926074982,
      "winrate": { "black": 97.29, "white": 2.71 },
      "visits": 25
    },
    {
      "move": "R4",
      "policy": 0.13219143450260162,
      "winrate": { "black": 98.06, "white": 1.94 },
      "visits": 21
    },
    {
      "move": "R16",
      "policy": 0.12820260226726532,
      "winrate": { "black": 98.04, "white": 1.96 },
      "visits": 21
    },
    {
      "move": "Q4",
      "policy": 0.10890644043684006,
      "winrate": { "black": 96.93, "white": 3.07 },
      "visits": 16
    }
  ],
  "algorithm": "mcts",
  "stats": {
    "model": "v1",
    "num_simulations": 500,
    "c_puct": 1.25,
    "dirichlet_alpha": 0.0,
    "dirichlet_epsilon": 0.0,
    "value_weight": 1.0,
    "policy_weight": 1.0,
    "select_by": "visit_count",
    "include_visits": true,
    "simulations_run": 152,
    "max_time_ms": 1000,
    "policy": [8.48e-5, 1.19e-4, 9.97e-5, ...],  // 362 values: 361 points + pass
    "winrate": { "black": 98.33, "white": 1.67 },
    "elapsed_ms": 1066.44
  }
}
```

</details>

## KataGo

LucidTree can also analyze with [KataGo](https://github.com/lightvector/KataGo), a much stronger open-source engine, so LucidGo can compare it with v1/v2/v3. KataGo is not bundled: install it yourself, and LucidTree runs it (`katago analysis`) as a background process the first time a request asks for it.

**Install.** On macOS, `brew install katago` is all you need: it installs the binary and networks, and LucidTree finds both. Elsewhere, get a binary from [KataGo's releases](https://github.com/lightvector/KataGo/releases) and a network from [katagotraining.org](https://katagotraining.org/networks/), then either put the network in `models/katago/` and the binary on `PATH`, or set:

| Variable        | Default                                                                                      |
| --------------- | -------------------------------------------------------------------------------------------- |
| `KATAGO_PATH`   | `katago` on `PATH`                                                                           |
| `KATAGO_MODEL`  | the first network (`.bin.gz`) in `models/katago/`, then Homebrew's `share/katago/`; kata1 nets first |
| `KATAGO_CONFIG` | [`src/lucidtree/katago/default_analysis.cfg`](src/lucidtree/katago/default_analysis.cfg) (keep `reportAnalysisWinratesAs = BLACK` in a custom one) |

`GET /api/models/` reports `"katago": {"available": true, "network": "<name>"}`, or `{"available": false, "reason": "..."}` with what is missing. Restart the server after installing.

**Requests.** Send `params.model: "katago"` to `/analyze/` or `/winrate/`:

- `algo: "mcts"` runs KataGo's search: `params.max_visits` (falls back to `num_simulations`, default 500), `params.wide_root_noise`, and `params.max_time_ms`, capped by the request budget.
- `algo: "nn"` reads KataGo's raw network (one visit per position), ranking moves by policy; per-move winrates and prediction graphs come from extra one-visit evaluations.
- `board_size: 9` analyzes a 9×9 game, e.g. `{"board_size": 9, "rules": "chinese", "komi": 7, ...}`. `stats.policy` then has 82 values (81 points + pass).
- `minimax` is a 400. `params.seed` is ignored (KataGo's search is multithreaded). `komi` must be a whole or half number.
- The response has LucidTree's usual shape, plus `score_lead` (positive = Black ahead) on each top move and in `stats`, `stats.ownership` (one value per point, 361 on 19×19 and 81 on 9×9, from -1 = White to 1 = Black, in LucidTree's index order `row * board_size + col`, row 0 at the bottom) when `output.include_ownership` is true, and `stats.network`. Prediction graphs are KataGo's principal variations.
- On `/winrate/`, `params.komi` and `params.rules` set the scoring (default 6.5, japanese), `params.max_visits` (default 1 = raw network) the search, and each entry also has `score_lead`.

Tests: `tests/test_katago.py` (the real-engine tests run when `KATAGO_PATH` and `KATAGO_MODEL` are set; KataGo's small test net `cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz` is enough).

## Training the v2 / v3 Network

v2 is a residual network with global pooling, trained on 18 input planes (stones, liberties, the last 6 moves, ko, side to move) with all 8 board symmetries applied on the fly. It trains on CUDA, Apple-silicon GPUs (MPS) or CPU.

The raw SGFs (pro games and KataGo kata1 games) and the prebuilt v1–v3 shards are in [YianXie/LucidTree](https://huggingface.co/datasets/YianXie/LucidTree); `make data` downloads and unpacks the raw games into `data/raw`, and `make data DATA=v3` (or v1/v2) fetches the prebuilt shards.

```bash
# 1. Build filtered, compact v2 shards from the raw SGFs (uses most CPU cores)
uv run python -m lucidtree.nn.datasets.build_v2 --input data/raw/sgf/19x19 --output data/processed_v2

# 2. Train (writes the best checkpoint to models/v2.pt; --help lists every option)
uv run python -m lucidtree.nn.train --arch v2 --epochs 20

# Quick trial on 5% of the data first, to check speed:
uv run python -m lucidtree.nn.train --arch v2 --epochs 1 --data-fraction 0.05 --out models/v2-trial.pt

# 3. Compare against the current model (see "Measuring Strength")
uv run python -m scripts.match \
    --engine-a "python -m lucidtree.gtp --model models/v2.pt --sims 200 --threads 1" \
    --engine-b "python -m lucidtree.gtp --model models/v1.pt --sims 200 --threads 1" \
    --name-a v2 --name-b v1 --games 100 --parallel 8 --openings data/raw/sgf
```

**The v2 run.** 20 epochs on the 3.9M pro-game training positions (about 78M positions seen, batch 256, ~22 h on an Apple-silicon GPU) reached 50.5% top-1 and 83.3% top-5 move accuracy on the test set. Validation loss levels off after about 50M positions while training loss keeps falling, so more data should help more than more epochs.

The full training log is in [logs/v2-training.log](logs/v2-training.log): per-epoch losses and accuracies, plus throughput every 200 batches.

![v2 training curves: loss and validation accuracy against training positions seen](figures/v2-training.png)

**v3: adding KataGo self-play data.** v3 is the v2 network trained on the pro games plus KataGo's kata1 self-play games from [katagoarchive.org](https://katagoarchive.org/kata1/traininggames/) (download and extract the daily `YYYY-MM-DDsgfs.tar.bz2` files into `data/raw/kata1/sgf`; the 22 days used for v3 are also in the [dataset repo](https://huggingface.co/datasets/YianXie/LucidTree)). `--input` takes several directories, so both go into one shard set:

```bash
uv run python -m lucidtree.nn.datasets.build_v2 --input data/raw/sgf data/raw/kata1/sgf --output data/processed_v3
uv run python -m lucidtree.nn.train --arch v3 --epochs 5    # reads data/processed_v3, writes models/v3.pt
```

`--arch v3` uses the v2 architecture and schedule, with defaults of `data/processed_v3`, `models/v3.pt` and 5 epochs (the data is about 7× larger). See [MODEL_VERSIONS.md](MODEL_VERSIONS.md) for what changed in each version.

**Fine-tuning for 9×9.** The v2 architecture has no fixed board size, so v3 can be fine-tuned on the 9×9 games in the same kata1 archives. This trains the value head for komi 6.5 under Chinese rules; games under other rules count at the equivalent komi:

```bash
uv run python -m lucidtree.nn.datasets.build_v2 --board-size 9 --input data/raw/kata1/sgf --output data/processed_9x9 \
    --kata1-min-komi 4 --kata1-max-komi 10 --min-moves 10
uv run python -m lucidtree.nn.train --arch v3 --init-from models/v3.pt --data data/processed_9x9 --out models/v3-9x9.pt \
    --value-komi-range 5.5 6.5 --lr 2e-4 --warmup-steps 200 --epochs 10 --amp off
```

**The v3-9x9 run.** 10 epochs took 17 minutes on a MacBook Pro. Over 200 games (200 simulations each, komi 6.5, 6-move openings from KataGo games, GnuGo referee) it won 148 and lost 52 against v3: **+182 Elo (95% CI +130 to +242)**. Black won 96 of the 200. See [MODEL_VERSIONS.md](MODEL_VERSIONS.md).

**The v3 run.** 5 epochs on the 28.9M training positions (pro + kata1; about 145M positions seen, batch 256, ~41 h on an Apple-silicon GPU) reached 46.5% top-1 and 79.2% top-5 move accuracy on the test set (test loss 2.527). Validation loss was still falling at the end (2.524, down from 2.543 after epoch 4), unlike v2's, which levelled off. The validation and test sets mix pro and kata1 positions, so these accuracies are not comparable with v2's pro-only numbers.

**v3 vs v2.** In a 100-game `scripts.match` (200 simulations each, paired 8-move pro openings, GnuGo referee) v3 won 86 and lost 14: **+315 Elo over v2 (95% CI +232 to +444)**. 96 games ended by resignation and 4 by two passes. In those 4, the Homebrew GnuGo referee crashed and the naive score (no dead-stone removal) was used; v3 won 2 of them, and it would still be 84–16 if all 4 went to v2. v3 won 49 of 50 games as White and 37 of 50 as Black. So the extra KataGo data made v3 much stronger, even though its move-prediction accuracy is lower.

The full training log is in [logs/v3-training.log](logs/v3-training.log): per-epoch losses and accuracies, plus throughput and the value-masked share every 200 batches.

![v3 training curves: loss and validation accuracy against training positions seen](figures/v3-training.png)

kata1 games keep only the positions KataGo trains on and record its search evaluation for each. The value head then learns `--value-target mix` (half game result, half search value; also `outcome` or `search`), and, for KataGo games, only on positions with komi in `--value-komi-range` (default 7.0–7.5, since the network has no komi input). Pro games always train the value head (`--mask-pro-komi` masks them too). The policy learns from every position. The log reports the share of value-masked positions.

Dataset build logs how many games were skipped and why (handicap, komi out of range, no result, ...). If many games are dropped for komi, widen `--min-komi`/`--max-komi`. `--amp on` enables bf16 mixed precision on MPS, which is faster but less tested; the default is full float32. v1 checkpoints keep working everywhere: the checkpoint records its architecture.

**Speed.** On a GPU (including Apple's MPS) the GPU does the training and the CPU only unpacks and augments batches, so low CPU and RAM use is normal: the whole packed dataset is under 1 GB and does not need to sit in RAM. Every 200 batches the log prints `samples/s` and `waiting for data N%`. If the waiting share stays near 0%, the GPU is the bottleneck, and more loader workers or RAM won't help. To go faster, try `--amp on` (bf16) and a larger batch (`--batch-size 512 --lr 2e-3`), and compare `samples/s` over a short `--data-fraction 0.05` run. If the waiting share is high, raise `--workers`.

## Measuring Strength

LucidTree speaks GTP (Go Text Protocol), so it can play against itself, other checkpoints, or any GTP engine such as GnuGo (`brew install gnu-go`) or KataGo.

```bash
# Run LucidTree as a GTP engine (also works in Sabaki, GoGui, ...)
uv run python -m lucidtree.gtp --model models/v1.pt --sims 400 --device cpu

# Play a match and estimate the Elo difference
uv run python -m scripts.match \
    --engine-a "python -m lucidtree.gtp --model models/v2.pt --sims 200 --threads 1" \
    --engine-b "python -m lucidtree.gtp --model models/v1.pt --sims 200 --threads 1" \
    --name-a v2 --name-b v1 --games 100 --parallel 4 \
    --openings data/raw/sgf --opening-moves 8 \
    --referee "gnugo --mode gtp --chinese-rules" --out matches/v2-vs-v1
```

- Games come in pairs that share an opening (the first `--opening-moves` moves of a random SGF game) with colours swapped. Without `--openings`, two deterministic engines replay the same two games; the summary warns about duplicates. The engine's `--randomize-moves N` adds variety as well.
- A game ends on resignation, two passes, or `--max-moves`. It is scored by the `--referee` engine (GnuGo removes dead stones); without one, the board's naive count is used, which treats every stone as alive.
- An illegal move or a failed `genmove` forfeits the game. A game an engine breaks in any other way is void and left out of the Elo.
- The Elo is A minus B with a 95% confidence interval. Expect roughly ±70 Elo after 100 games near an even score, so small changes need a few hundred games.
- LucidTree engines pass once their best move would only fill settled territory (`lucidtree/gtp/endgame.py`), so games end with two passes and a believable score; `--no-pass-when-settled` turns this off.
- They also avoid capture cycles, which otherwise run games to `--max-moves`: they never recreate an earlier board position (`--no-avoid-repetition` = off) and stop retaking a ko after it has seen `--max-ko-captures` captures (default 8, 0 = no limit). The summary counts how games ended and warns about any that hit the move cap.
- An engine that times out (`--timeout`) forfeits that game and is restarted, so its late answer cannot shift later games.
- `--resign-threshold 0.05` on LucidTree engines shortens lost games a lot. Use `--threads 1` when running several games in parallel.

## Tests

```bash
make test                                         # all tests (same as uv run pytest)
uv run pytest tests/test_board_rules.py -v        # one file
uv run pytest tests/test_board_rules.py::test_function -v  # one test
```

Tests that need `models/v1.pt` (the golden master among them) skip when it is missing, as they do in CI. New test files go in `tests/` and are named `test_*.py` or `*_test.py`.

## CI/CD

This project uses GitHub Actions for continuous integration. The `ci.yml` workflow runs on every push and pull request, performing code quality checks including Ruff linting (with import sorting and flake8-bandit security rules), Ruff format checking, ty type checking, and pip-audit dependency scanning. The `tests.yml` workflow runs pytest tests on pushes to the main branch and all pull requests targeting main, ensuring that all tests pass before code is merged.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
