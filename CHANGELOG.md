# Changelog

## v0.3 — Multi-mode release

- **Added** `data/seq/`: seed-level label dump (405 dev prompts × 19 arms × seeds 100–103), availability mask, prompt groups, and 32 fixed replay permutations. Enables T2V-Feedback and T2V-Budget.
- **Added** `data/i2v/`: VBench-I2V panel (6,744 clips, 5 arms, 355 prompts) and earlier 405-prompt synthetic-first-frame panel (8,100 clips, diagnostic).
- **Added** `harness/protocol.py`: `SeqPolicy` interface and `SingleShotAdapter`.
- **Added** `harness/methods/hg_ei.py`, `cascade.py`, `reseed_stop.py`: closed-loop baselines including HG-EI (hierarchical Gaussian posterior + reservation-value rule).
- **Added** `configs/target-novr.json`: target refit without any VideoReward dimension (Target-noVR control).
- **Added** `docs/TRACKS.md`: five-track leaderboard protocol and submission schema.
- **Changed** `data/gen/labels.csv`: now counts 100,275 unique clips across 19 arms (three draft arms included).
- **Changed** README: repositioned from "static routing + OPMU + weak-model sampling" to the five-track multi-mode framing; OPMU remains as a cold-start appendix method.
- **Retired** SeqBench name from all user-facing docs; sequential protocols are now the feedback/budget tracks.

## v0.2 — Multi-seed preview

Multi-seed sample data, independent-seed protocol, routing over (arm, k), runnable examples.

## v0.1 — Preview

Data, frozen evaluator, baselines, exact reproduction of arXiv v1 numbers.
