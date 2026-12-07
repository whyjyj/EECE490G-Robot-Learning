# Results

Status: 2026-12-08 00:19 KST. All 12 training seeds of the final recipe are in this file. The final checkpoint is training seed 4.

## Conditions

- Script: the official `evaluate_multitask.py`, with `replan_every` 20 and no gripper snap.
- One seed set has 4 seeds × 10 tasks × 50 episodes = 2,000 episodes. Each number is the count of successes.
  - Selection set: seeds 42, 101, 202, 303.
  - Set B: seeds 8101, 8202, 8303, 8404.
  - Set C: seeds 8505, 8606, 8707, 8808.
- The 3-set sum is the sum over the three sets (6,000 episodes).
- Seed 9001 is held out. We used it one time, on the final checkpoint.
- Perturbation tests A to F change the camera images only (`datagen/eval_perturbed.py`), seed 42, 500 episodes each:
  A colour, B light, C blur and noise, D a combined hard case, E image shift and scale, F strong colour and brightness ×0.5.

## Final recipe

- Model class: `act_plus_d256_cos_rob2` (30.03M parameters, about 120 MB).
- Data: view `near_rec5_rec6all_n9d` (3,289 generated episodes; the TA demonstrations are not in it).
- Training: 27 epochs, batch 32, learning rate 1e-4 with cosine decay, `ACT_SCHED_STEPS` 524000.

| Training seed | Selection | Set B | Set C | 3-set sum | Tests A to F (of 3,000), or F only |
|---|---|---|---|---|---|
| **4** | 1,998 | 1,996 | 1,997 | **5,991** | 2,995 (499 / 500 / 500 / 499 / 499 / 498) |
| 8 | 1,998 | 1,994 | 1,995 | 5,987 | 2,997 (499 / 500 / 500 / 499 / 500 / 499) |
| 2 | 1,995 | 1,992 | 1,998 | 5,985 | 2,984 (497 / 498 / 498 / 497 / 497 / 497) |
| 1 | 1,995 | 1,990 | 1,994 | 5,979 | 2,995 (499 / 499 / 500 / 499 / 500 / 498) |
| 6 | 1,993 | 1,989 | 1,996 | 5,978 | F 493 |
| 11 | 1,991 | B + C: 3,987 | | 5,978 | F 495 |
| 9 | 1,994 | 1,989 | 1,993 | 5,976 | F 498 |
| 10 | 1,990 | B + C: 3,985 | | 5,975 | F 498 |
| 5 | 1,996 | 1,982 | 1,994 | 5,972 | F 497 |
| 0 | 1,986 | 1,980 | 1,992 | 5,958 | F 494 |
| 7 | 1,985 | not run | not run | – | – |
| 3 | 1,974 | not run | not run | – | – |

- Seed 4 is the final checkpoint: 99.85 % on 6,000 episodes.
- Held-out seed 9001, one run with the submission folder in an empty offline directory: 500 of 500 (all tasks 50 of 50).
- The mean of the selection set over the 12 seeds is 1,991.3 (99.6 %). The spread between seeds is larger than the spread between the recipes below.
- We run sets B and C only for seeds with 1,990 or more on the selection set.

### The candidate on other tests

| Test | Seed 4 | Seed 8 | Seed 2 | Seed 1 |
|---|---|---|---|---|
| A teammate's robustness test bench, 23 conditions, 4,600 episodes | 4,522 (98.3 %) | 4,509 (98.0 %) | 4,499 (97.8 %) | 4,480 (97.4 %) |
| – 3 unknown objects on the table | 91.5 % | 90.5 % | 84.0 % | 88.0 % |
| – front camera moved by 5 cm | 84.5 % | 85.5 % | 89.5 % | 83.5 % |
| – arm servo gain ×0.7 | 96.0 % | 93.5 % | 94.5 % | 91.0 % |
| Official script on seeds 1001, 2002, 5005, 6006 (2,000 episodes) | not run | not run | 1,995 (99.75 %) | not run |

- The test bench is `robustness_toolkit/tools/robust_eval.py` in the team dataset (seed 1234, 20 episodes per task and condition).
  It changes the simulator: light, camera pose, floor and object colour, distractors, sensor noise, action delay, physics.
- All other conditions of the test bench are at 96.5 % or more for seed 4.
- The three weak conditions are the same for all four seeds. They belong to the recipe, not to one seed.
- Seed 2002 is one of our generation seeds for task 0. Without it, seed 2 has 1,496 of 1,500.

## Cross-evaluation with team model S11

S11 is the other final model of the team (branch `team06-final-s11` of the team fork). Our numbers are for training seed 4.

| Test | This line (seed 4) | S11 |
|---|---|---|
| Official script, the 7 evaluation seeds of S11 (3,500 episodes) | 3,495 | 3,494 |
| Scene list of S11: far positions (953 scenes) | 953 | 952 |
| Scene list of S11: medium difficulty (480 scenes) | 479 | 480 |
| Scene list of S11: random (2,400 scenes) | 2,396 | 2,399 |
| Time per control step on one RTX 3090, mean / maximum | 1.2 ms / 19.1 ms | 18.9 ms / 29.1 ms |
| Official script, seed 42 and our sets B and C (4,500 episodes) | 4,493 | 4,492 |
| Perturbation tests A to F (3,000 episodes) | 2,995 | in work |
| The 23-condition test bench (4,600 episodes) | 4,522 | in work |
| The 59-condition test bench of S11 | in work | in work |

- The S11 numbers of the first four rows are from the files of its authors. We measured the other numbers.
- The two models are equal on the tests that are complete: the differences are 1 to 3 episodes.
- On sets B and C the two models have the same sums (1,996 and 1,997). S11 fails in tasks 4, 7, 9 and 5. Our model fails one or two times in tasks 2, 3, 4, 5, 6 and 9.
- All our failures on the 7 seeds of S11 are in task 4.
- Our model predicts one time per 20 control steps, and S11 predicts at each step. One prediction takes about the same time in the two models.
- The CPU of the server was busy during the time measurement, so the two times are upper limits.

## Recipes that we compared

The numbers are 3-set sums of single training seeds, 27 epochs.

| Recipe | 3-set sums | Test F (of 500) |
|---|---|---|
| `rob2`, view with near-block scenes (final recipe) | 5,991 / 5,987 / 5,985 / 5,979 / 5,978 / 5,978 / 5,976 / 5,975 / 5,972 / 5,958 | 493 to 499 |
| `rob2`, view without the 300 near-block scenes | 5,977 / 5,966 / 5,964 / 5,963 / 5,959 / 5,958 | 494 to 499 |
| `rob`, view without the 300 near-block scenes | 5,992 / 5,991 / 5,983 / 5,983 / 5,981 / 5,970 / 5,970 / 5,952 | 421 to 474 |
| `rob`, view with near-block scenes | 5,985 (one seed; five more seeds have 1,984 to 1,993 on the selection set) | 444 to 466 |
| `rob15`, view without the 300 near-block scenes | 5,978 / 5,976 / 5,963 | 491 to 497 |
| no augmentation (`act_plus_d256_cos`) | selection set 1,987 to 1,996 | 0 |

- Without augmentation the policy fails when the camera image changes: tests A to F give 0 / 0 / 495 / 0 / 182 / 0 of 500.
- `rob` has the highest sim scores, but it drops on test F. `rob2` keeps test F at 493 or more.
- For this reason the final recipe is `rob2`: the top teams go to a real-robot stage, where the camera image differs from the simulator.
- With `rob2`, the 300 near-block scenes raise the mean of the 3-set sum (5,978 against 5,965).

## What raised the score

| Step | Selection set |
|---|---|
| Data from our scripted expert, 200 episodes per task, constant learning rate | 1,955 (a second seed: 1,917) |
| + recovery segments of round 5 (`rec5A`) | 1,973 |
| + cosine decay of the learning rate | 1,990 |
| + recovery segments of round 6, near-block scenes, augmentation `rob2` | 1,998 (seed 4) |

## Tried, with no gain

- ImageNet weights for the encoders: lower sim score (1,974 to 1,989) with no gain on the perturbation tests against `rob2`.
- 40 epochs in place of 27: no difference (1,986 to 1,992 against 1,991 to 1,993).
- Wider network, FiLM conditioning, a 15×20 token grid: inside the seed spread.
- Gripper snap at inference: no gain at replan 20.
- DINOv2 encoder: not stable across training seeds (1,953 and 1,824).
- pi0.5 as a teacher for distillation: the teacher reached 59.6 % only.
- A mix with the 1,500 standard demonstrations of a teammate: 1,990 and 1,987 against 1,991 to 1,993 without them.

## In work

- The rows of the cross-evaluation table that say "in work".
- `rob3` and `rob3g`: 4 training seeds each. They add pasted distractor shapes, and `rob3g` adds a projective warp of the front image.
  The goal is a higher rate on the two weak conditions of the test bench with no loss on the three seed sets.
- Six runs on `serverF` with 500 domain-randomized episodes of a teammate in the view: `rob2` and `rob3`, 3 training seeds each.
- The 2-page report for the submission folder.

`data_recipes/README.md` describes the views and the source batches.
