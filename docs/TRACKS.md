# Track protocols and leaderboard rules

VidRouteBench reports five separately ranked tracks. There is no combined score across tracks; collapsing them would hide the trade-offs the benchmark is meant to expose. A submission may appear in several tracks.

## Evaluation core (all tracks)

- **Gain over B0.** For a policy $\pi$, the evaluator sweeps 161 price values $\lambda$ (zero plus a log grid from $10^{-3}$ to $10^2$, rescaled by the cost range), computes each $\pi_\lambda$'s realised (cost, delivered-quality) point, takes the upper convex hull with the single-arm points, and reports the average of $H_\pi(b) - H_0(b)$ over eight budgets evenly spaced strictly inside the attainable cost range. $H_0$ is the hull of single-arm points alone (best budget-feasible arm mixture without reading the prompt).
- **Bootstrap intervals.** 1,000 prompt-bootstrap resamples of the 405 dev prompts; reported as 95% percentile intervals.
- **Independent seeds.** Dev evaluation uses seeds 100–103, which differ from the training seeds. The shared-noise panel (seeds 0/2/3/4) fails the release check G2 and is excluded.
- **No imputation.** Missing arm–seed cells in the replay pool are never imputed; coverage is reported per submission.

## Track definitions

### T2V-Single
Policy observes prompt features only; one draw, no judge call. Judge cost and judge time are zero. Ranked by gain over B0.

### T2V-Multi
Policy observes prompt features only; commits to an action $(a,k)$ with $k \le 4$ before generation. Judge selects the delivered clip among the $k$ draws. Ranked by gain over B0.

### T2V-Feedback
Policy implements `SeqPolicy.plan(obs)`. After each draw it observes that clip's judge score (VideoReward Overall), then chooses stop / resample / switch. Judge cost is charged per scored clip. Ranked by gain over B0.

### T2V-Budget
Same observation model as T2V-Feedback under a hard per-prompt budget $b$: no overspend and no undelivered prompt are enforced. Reported as the curve $Q(b)$ over $b/N$ with utilisation and p95 latency; **no single winner**.

### I2V-Reference
Five I2V arms, 355 VBench-I2V prompts, reference frame included in policy input. No training split; 5-fold prompt-grouped cross-fitting is used. Ranked by gain over B0 under the declared judge.

## Submission schema

Each submission declares: `track`, `method_name`, `target_version`, `judge`, `cost_version`, `seed_coverage`, `primary_metric` (with 95% interval), `mean_draws`, `mean_rounds`, `budget_utilisation`, `uses_oracle`. Decisions or code are supplied for the hidden test split; the evaluator replays them under the 32 fixed public random permutations. Oracles and non-deployable references are listed separately and not ranked.

## Reproduction checks (A1–A7)

1. Exact and replay scores agree within 0.008.
2. Dev-truth randomisation / NaN injection leaves fitted parameters and decisions unchanged.
3. Hard-budget runs: zero overspend, zero undelivered prompts.
4. Decisions file replays deterministically.
5. Bootstrap seed fixed; intervals reproducible.
6. Shared-noise panel excluded (G2).
7. Target hash locked; evaluator refuses to run on mismatch.

## Known gaps

No R2V track; no human-preference leaderboard for delivered clips; no hosted submission server; the I2V track has no training split; high-budget results are bounded by the four-independent-seed cap.
