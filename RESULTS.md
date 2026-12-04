# Results

Status: 2026-12-04.

## Conditions

- Script: the official `evaluate_multitask.py`, with `replan_every` 20 and no gripper snap.
- Each number is the count of successes in 2,000 episodes (4 seeds, 10 tasks, 50 episodes).
- Selection seeds: 42, 101, 202, 303. Second check (set B): 8101, 8202, 8303, 8404. Seed 9001 is held out.
- Model: `act_plus_d256_cos`. It is ACT with two ResNet18 encoders (30.03M parameters) and a cosine decay of the learning rate. Training: 27 epochs.

## Leading recipe

| View | Training seed | Selection seeds | Set B | Task 9 of 200 (selection) |
|---|---|---|---|---|
| `near_rec5_rec6t9` | 0 | 1,987 | 1,982 | 199 |
| `near_rec5_rec6t9` | 1 | 1,992 | 1,983 | 199 |
| `near_rec5_rec6t9` | 2 | 1,992 | 1,987 | 200 |
| `near_rec5_rec6all` | 3 | 1,992 | 1,984 | 200 |
| `near_rec5_rec6all` | 4 | 1,991 | 1,990 | 200 |

All five runs pass the goal of 1,980 (99 %) on the two seed sets.

## Other results

| Model and view | Result on the selection seeds |
|---|---|
| cosine decay, `rec5A`, 27 epochs, training seeds 0, 7, 4, 1, 5, 3, 6 | 1,990 / 1,978 / 1,979 / 1,976 / 1,976 / 1,972 / 1,967 |
| cosine decay, `rec5A`, 40 epochs, training seeds 0, 2, 3 | 1,986 / 1,983 / 1,971 |
| constant rate, `near_rec5_rec6t9`, seed 0 | 1,979 |
| constant rate, 15x20 token grid (`act_plus_d256_g15`), `near_rec5_rec6t9`, seed 0 | 1,989 |
| constant rate, `rec5A`, seeds 0, 1 | 1,973 / 1,961 |
| constant rate, `base_R0`, seeds 0, 1 | 1,955 / 1,917 |
| DINOv2 encoder, constant rate, `base_R0`, seeds 0, 1 | 1,953 / 1,824 |

## What the results show

- The recovery segments for task 9 (the rec6 data) remove the failures of task 9. Without them, task 9 changes much with the training seed.
- 40 epochs give no gain against 27 epochs on `rec5A`.
- On the selection seeds, the remaining failures of the leading runs are in scenes where the two blocks are less than 10 cm apart.
- On set B, about half of the failures are in four scenes. We examine these scenes now.
- The DINOv2 model is not stable across training seeds at a constant rate.

`data_recipes/README.md` describes the views and the source batches.
