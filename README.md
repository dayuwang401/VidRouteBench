# VidRouteBench

**VidRouteBench** is a public benchmark for budgeted video-generation routing. A video service with a fixed budget must decide (1) which configuration to call, (2) how many clips to draw, and (3) whether a judge score after the first clip justifies changing the plan. VidRouteBench makes all three decisions measurable on the same panel.

> **v0.3** — multi-mode release. Adds the full five-track leaderboard (single-shot, multi-draw, feedback, budget, I2V), the feedback evaluator with 32 common random permutations, the SeqPolicy interface, the HG-EI baseline, and the I2V panel. See [CHANGELOG.md](CHANGELOG.md).

---

## Five leaderboard tracks

| Track | What the policy may observe | What it decides | Metric |
|---|---|---|---|
| **T2V-Single** | prompt features | which arm (one draw) | gain over B0 |
| **T2V-Multi** | prompt features | arm + draw count (a, k), open-loop | gain over B0 |
| **T2V-Feedback** | prompt features + judge scores after each draw | stop / resample / switch | gain over B0 |
| **T2V-Budget** | prompt features + judge scores, hard per-prompt budget | stop / resample / switch under budget | Q(B) curve |
| **I2V-Reference** | prompt features + reference image + judge scores | stop / resample / switch, 5 I2V arms | gain over B0 |

Tracks are ranked separately; no aggregate score is defined. Oracles and non-deployable references are reported but not ranked.

---

## Data assets

| File | Contents |
|---|---|
| `data/gen/prompts.csv` | 2,029 prompts: `prompt_id, split (train 1,220 / dev 405 / test 404), text, source, group` |
| `data/gen/arms.csv` | 19 arms: `arm, family, config, usd_per_clip, heldout` |
| `data/gen/labels.csv` | 100,275 clips: `prompt_id, arm, seed, target, vr_overall, dim_*` (12 dimensions) |
| `data/gen/features/emb_qwen3.npy` | Qwen3-Embedding-0.6B prompt embeddings (rows = prompts.csv) |
| `data/gen/features/emb_siglip2.npy` | SigLIP2 text embeddings |
| `data/seq/labels_seq.csv.gz` | Seed-level scores for T2V-Feedback / Budget replay (seeds 100–103, 405 dev prompts × 19 arms) |
| `data/seq/avail_mask.csv` | Arm–seed availability mask (missing cells never imputed) |
| `data/seq/groups.csv` | Prompt group assignments for bootstrap resampling |
| `data/seq/permutations.json` | 32 fixed random permutations for fair replay comparison |
| `data/i2v/vbench_i2v_labels.csv` | 6,744 clips, 5 I2V arms, 355 VBench-I2V prompts, 4 seeds |
| `data/i2v/old_panel_labels.csv` | 8,100 clips, 405 prompts, synthetic first frames (diagnostic) |
| `data/test/test.csv.enc` | 404 test prompts (encrypted; labels withheld) |
| `configs/target.json` | Frozen quality target v1-20261111 (SHA-256 locked) |
| `configs/cost.json` | GPU cost per arm per clip (A800-80GB proxy) |

---

## Interface

A submission implements `SeqPolicy` from `harness/protocol.py`:

```python
class SeqPolicy:
    def plan(self, obs: Observation) -> Action:
        """
        obs: prompt features, judge scores so far, draw history, remaining budget
        returns: Action(arm, draw=True) or Action(stop=True)
        """
```

Single-shot methods use the `SingleShotAdapter` wrapper. Each submission declares:
- `track`: one of the five track IDs
- `target_version`: must be `target-v1-20261111`
- `judge`: which judge the policy observes (VideoReward Overall or DOVER fused)
- `cost_version`: `cost-v1`
- `seed_coverage`: which seeds are present in the eval replay
- `mean_draws`, `mean_rounds`, `budget_utilisation`
- `uses_oracle`: boolean

---

## Baselines

| Method | T2V-Single | T2V-Multi | T2V-Feedback | T2V-Budget |
|---|---|---|---|---|
| B0 (mixture) | 0.000 | 0.000 | 0.000 | — |
| B1 (prompt-agnostic multi-draw) | — | 0.046 | — | — |
| R1 (ridge) | 0.180 | 0.178 | — | — |
| R2 (ridge + per-arm increment) | — | 0.213 | 0.213 | — |
| CARROT | 0.174 | — | — | — |
| Cascade L3 | — | — | 0.256 | — |
| Reseed-stop | — | — | 0.227 | — |
| **HG-EI** | — | — | **0.341** | — |
| Oracle (dev labels) | 0.753 | 0.882 | — | — |

Gains are averaged over 8 budgets on 405 dev prompts, 19 arms, seeds 100–103, 32 replay permutations.

---

## Key findings

- **Seed noise rivals prompt specialisation.** Interaction variance (0.585) is only 1.7× seed-noise variance (0.337). A single draw can sit far from the arm mean.
- **Extra draws pay by noise, not by mean.** Best-of-4 gain correlates *r* = 0.94 with within-arm seed SD and *r* = 0.03 with arm mean.
- **Feedback depends on judge–target alignment.** With VideoReward as judge: I2V HG-EI 0.062. With a target-aligned DOVER judge: 0.146.
- **High budgets are capped by the seed pool.** At high per-prompt budgets the fixed four-seed cap limits multi-draw gain; a fixed batch can outperform adaptive sampling.
- **Cross-arm transfer, not seed transfer.** A source-arm judge residual reduces held-out target MSE by 15.7% (5.7% without VideoReward). A seed selected by a cheap model does not improve a larger arm.

---

## Citation

```bibtex
@inproceedings{wang2027vidroutebench,
  title     = {Generate to Route, Route to Generate: Adaptive Video Generation Routing},
  author    = {Wang, Dayu},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2027}
}
```

---

## Licence

Code: Apache-2.0. Data: see `data/SOURCES.md`. Model weights are used under their published licences (Apache-2.0 for CogVideoX and Wan; LTX-Video, Kandinsky-5 and Tencent Hunyuan community licences). Prompts from VBench and VBench-2.0 under their respective research licences.

## Roadmap

- [ ] Hosted leaderboard (submission server)
- [ ] Generated clips on Hugging Face Hub
- [ ] Generation and scoring pipeline (diffusers + VideoReward + SigLIP2)
- [ ] Reference-video-to-video (R2V) track
- [ ] Human-preference track for delivered clips
