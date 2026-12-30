# Model versions

What changed between LucidTree's network versions, newest first. Every checkpoint records its
architecture (`model_config`), so older checkpoints keep loading everywhere
(`build_model`). Strength is measured with `scripts.match` (see "Measuring Strength" in the
README); add each new checkpoint's result here.

| Version | Checkpoint | Network | Input planes | Training data | Train command |
|---|---|---|---|---|---|
| v3-9x9 | `models/v3-9x9.pt` | same as v2 | same as v2 (18) | KataGo kata1 9×9 self-play, from v3's weights | see below |
| v3 | `models/v3.pt` | same as v2 | same as v2 (18) | pro games + KataGo kata1 self-play | `train --arch v3 --epochs 5` |
| v2 | `models/v2.pt` | ResNet 6×128 + global pooling | 18 | pro games (filtered) | `train --arch v2 --epochs 20` |
| v1 | `models/v1.pt` | plain 10-layer CNN, 128 ch | 6 | pro games | `train` |

## v3-9x9: v3 fine-tuned for 9×9 (December 2026)

The default model on 9×9 boards. 19×19 still uses v3.

- **Why.** v3's network runs on any board size and its moves are usable on 9×9, but its winrates
  there are wrong: it scored nearly every early position as lost for White.
- **Data.** The 9×9 games in the same 22 days of kata1 archives as v3: 355k train, 46k val and 44k
  test positions. The policy learns from all of them.
- **Komi.** The network has no komi input. The value head trains only on games equivalent to komi
  6.5 under Chinese rules (`--value-komi-range 5.5 6.5`), about a quarter of the positions.
  Its winrates are for that komi, where Black is slightly ahead with perfect play.
- **Training.** From v3's weights, 10 epochs at peak LR 2e-4 and batch 256: 17 minutes on an
  Apple-silicon laptop. Commands: "Fine-tuning for 9×9" in the README. The best checkpoint is epoch 9
  of 10 (val loss 1.921), and validation loss was flat over the last three epochs.
- **Results.** Test top-1 53.7%, top-5 91.3%, test loss 1.910. On 12,000 held-out 9×9
  positions, 2,881 of them at the trained komi:

  | | v3 | v3-9x9 |
  |---|---|---|
  | Top-1 move accuracy | 47.7% | 53.8% |
  | Predicts the right winner | 65% | 77% |
  | Value MSE against the result (always 0 scores about 1) | 1.04 | 0.60 |

- **Strength: +182 Elo over v3 on 9×9** (95% CI +130..+242): 148 wins, 0 draws, 52 losses in 200
  games (200 simulations each, komi 6.5, paired 6-move openings from kata1 games, GnuGo referee).
  All games ended by two passes, and Black won 96 of 200.
- **Limits.** Winrates are overconfident on an empty board (97% for Black).

PRs: [#62](https://github.com/YianXie/LucidTree/pull/62) (9×9 support),
[#63](https://github.com/YianXie/LucidTree/pull/63) (match openings).

## v3: KataGo self-play data (December 2026)

**What changed from v2: only the data and the value target.** The network, the input planes
and the LR schedule are v2's, so a v3 checkpoint's `model_config` says `"arch": "v2"`.

- **Data.** Pro games plus 22 days of KataGo's public kata1 self-play training games
  (2026-11-12 to 2026-12-03, [katagoarchive.org](https://katagoarchive.org/kata1/traininggames/)):
  1.14M raw games, of which 305,032 kata1 games pass the filters, plus 22,783 pro games.
  That makes 36.2M positions (train 28.9M, val 3.6M, test 3.6M), about 7.4× v2's data. Shards:
  `data/processed_v3`, built with
  `build_v2 --input data/raw/sgf data/raw/kata1/sgf --output data/processed_v3` (7.5 GB, ~20 min).
- **Which kata1 positions.** Only 19×19 games with komi 5.5–8.5 and no real handicap
  (start positions with setup stones are kept). Within a game, only the moves KataGo searched
  fully (`weight > 0`), which are the positions KataGo trains on itself, about 100 per game.
- **Value target.** It is half the game result and half KataGo's own search evaluation of the
  position (`--value-target mix`). The game result alone is noisy.
- **Komi mask.** The network has no komi input, and KataGo's games are often decided by under
  2 points, so kata1 positions train the value head only at komi 7.0–7.5
  (`--value-komi-range`). That's about 8M of the 25M kata1 train positions. The policy learns
  from every position. Pro positions always train the value head.
- **Epochs.** 5 by default instead of 20, because each epoch is about 7× larger.
- **Training.** 5 epochs at batch 256, about 145M positions seen, 40.7 h on an Apple-silicon
  GPU (MPS) at ~1,040 positions/s. 58.9% of positions had their value target masked.
- **Results (5 epochs):** test top-1 46.5%, top-5 79.2%, test loss 2.527 (best val loss 2.524,
  at the last epoch). The val/test sets include kata1 positions, so these numbers are not
  comparable with v2's pro-only 50.5% / 83.3%. Validation loss was still falling, so more epochs
  may help. Pro-only accuracy not measured yet.
- **Strength: +315 Elo over v2** (95% CI +232..+444): 86 wins, 0 draws, 14 losses in 100 games
  (200 simulations each, paired 8-move pro openings, GnuGo referee). 96 games ended by
  resignation, 4 by two passes; in those 4 the Homebrew GnuGo referee crashed and the naive
  score (no dead-stone removal) decided them (v3 won 2). Even if all 4 went to v2, v3 leads 84–16.
  v3 won 49/50 as White and 37/50 as Black.
  Curves: [figures/v3-training.png](figures/v3-training.png),
  log: [logs/v3-training.log](logs/v3-training.log).

PR: [#30](https://github.com/YianXie/LucidTree/pull/30) (kata1 converter and value-target options).

## v2: residual network and better pro data (December 2026)

- **Network.** A residual network replaces the plain conv stack: a stem plus 6 residual blocks
  × 128 channels with BatchNorm, KataGo-style global-pooling bias in every third block and in
  the policy head, and a pooled value head. It costs about 1.3× a v1 evaluation on CPU.
- **Input planes.** 18 instead of 6: own and opponent stones, empty, ones, own and opponent
  groups with 1, 2 and 3+ liberties, ko, the last 6 moves, and black to move.
- **Data.** The same pro SGFs, but filtered and cleaned. Dropped: handicap and setup-stone
  games, games not 19×19, games without a result, games under 30 moves, and games with komi
  outside 5.5–7.5. Chinese stone komi (`KM[3.75]`, `KM[3.8]`) is converted to points first,
  which recovered 8,857 games. That leaves 22,783 games and 4.9M positions, split by game.
- **Augmentation.** All 8 board symmetries, applied on the fly. v1 stored 2 random transforms
  per game.
- **Training.** Peak LR 1e-3 with 1,000 warmup steps, then cosine decay to 2%. Runs on MPS,
  CUDA or CPU, with optional bf16 (`--amp on`).
- **Results (20 epochs):** val top-1 ≈ 51%, top-5 ≈ 83% (v1: ≈ 47% / 84%). Elo not measured yet.

PRs: [#24](https://github.com/YianXie/LucidTree/pull/24) (network, planes, data, training),
[#25](https://github.com/YianXie/LucidTree/pull/25) (stone-komi fix),
[#27](https://github.com/YianXie/LucidTree/pull/27) (faster data loading).

## v1: original network

- **Network.** A 10-layer CNN (Conv → GroupNorm → ReLU, 128 channels). The policy head gives
  362 logits; the value head is a scalar through `tanh`.
- **Input planes.** 6: black stones, white stones, empty, side to play, last move, ko point.
- **Data.** About 23k professional SGF games, with no filtering for handicap or komi. Value
  target = game result. 2 random transforms per game.
- **Training.** Constant LR 2.8e-4 (AdamW), batch 256, cross-entropy on the policy with label
  smoothing, plus MSE on the value.
- **Results:** val top-1 ≈ 47%, top-5 ≈ 84%. With 200 simulations it scores +0 Elo
  (95% CI −90..+90) against GnuGo level 10 and +108 against GnuGo level 1. It was the deployed
  model until v3 replaced it (2026-12-10); the MCTS golden master (`tests/test_golden.py`) is pinned to it.
