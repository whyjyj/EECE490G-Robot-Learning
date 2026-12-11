# datagen — scripted expert, data generation, training launchers, and evaluation

This directory holds a re-implementation of the scripted IK expert for the Piper pick-and-place project.
The released project does not include the expert script.
The directory also holds the tools that generate data, build training views, start trainings, and evaluate policies.
We did not change the files in `RL_project/`, except `model.py`.

The results are in `../RESULTS.md`. This file describes the tools.

## Files

### Expert and generation

| File | Purpose |
|---|---|
| `expert.py` | `ScriptedExpert`, `IKSolver`, `run_episode`. Options: `yaw_rule`, `stack_turn`. |
| `recovery.py` | `RecoveryExpert`: the expert takes over from an arbitrary simulator state. Option: `move_open`. |
| `gen_data.py` | Data generation in the released npz format, with a sidecar file. `--max-block-dist` keeps near scenes only. `--env-set` changes layout constants of `env.py` (wide layout). `--dr LEVEL` gives each episode a random scene variation of `ta_noise.py`. |
| `ta_noise.py` | Scene variations like the TA notice of 2026-12-10: extra objects, light, camera pose, floor shade. It holds the training levels (`ta_train`, `ta_train2`) and the test levels of `tools/ta_like.py`. The 4 body shapes of the test levels `distract_new` and `ta_new` are in no training level. |
| `gen_dr.sh` | The commands of the randomized-scene batches `v6_dr` and `v7_dr` (2,000 episodes). |
| `gen_recovery.py` | Recovery data: a policy rolls out, the expert takes over, and the file holds the expert part only. |
| `gen_rec_v4.sh`, `gen_rec_v5.sh`, `gen_rec_v6.sh` | The commands of recovery batches 4, 5, and 6. |
| `trim_recovery.py` | Trimmed copy of a recovery batch (batches 1 to 4 only). |
| `rec6_stats.py` | Statistics of a t9 recovery batch. |
| `eval_expert.py` | Success rate of the expert without rendering: `seed0` mode and `new` mode. |
| `report_seed0.py`, `report_new.py` | Summaries of the result files of `eval_expert.py`. |
| `compare_v1_v2.py` | Action difference between expert v1 and expert v2 on the same scenes. |

### Views and caches

| File | Purpose |
|---|---|
| `make_view.py` | General view builder for `train.py`. It makes links and writes `view_mapping.jsonl`. |
| `make_multi_view.py`, `make_rec_view.py`, `make_t4_view.py`, `make_t9only_view.py` | Older view builders. The existing views record which builder made them. |
| `build_near_rec5_view.sh` | The command of the view `v2_train_200t4pose_t9rule300_near_rec5`. |
| `build_view_cache.py` | Image cache of one view before a training (CPU only, cache code of the unmodified `train.py`). |
| `select_near.py` | Selection of near-scene episodes under the disk floor of `/path/to/data_disk`. |
| `relocate_raw.sh` | Moves one raw-data folder from `/path/to/data_disk` to `/path/to/data_disk2` and leaves a link. |

### Training

| File | Purpose |
|---|---|
| `run_train_eval4.sh` | **The launcher for each new training.** It calls `run_train_eval3.sh`, then `eval_sel.sh`, then writes the report. |
| `run_train_eval3.sh` | Training with the unmodified `train.py`, then the official evaluation with snap on seeds 42 and 101. |
| `preflight_model.py` | Parameter count, peak GPU memory at batch 32, and it/s of a model variant. |
| `bench_batch.py` | Training throughput of one model at several batch sizes. |
| `check_submission.py` | Check of a checkpoint folder against the submission limits. |

### Evaluation and reports

| File | Purpose |
|---|---|
| `eval_sel.sh` | Selection evaluation of one run: official script, no snap, four seeds, replan 10 and replan 20, plus failure classes. |
| `eval_nosnap_official.sh` | Official `evaluate_multitask.py` at replan 10 without the snap. |
| `eval_replan_official.sh` | Official `evaluate_multitask.py` without the snap at replan K. |
| `eval_heldout.sh` | Official evaluation on the held-out seed 9001. Use it only when the coordinator requests it. |
| `diagnose_policy.py` | Failure classes of a policy. The episode loop equals the official loop. |
| `eval4.sh`, `sweep_replan4.sh`, `diag_seeds.sh` | `diagnose_policy.py` on the four selection seeds, on several replan values, or on a given seed list. |
| `eval_sel_table.py`, `eval4_table.py`, `replan_official_table.py` | Tables from the logs of the scripts above. |
| `near_report.py` | Successes in near scenes for tasks 0-4 and for task 9. |
| `t9_by_dist.py` | t9 successes by the initial distance between the red block and the yellow block. `REPLAN=20` selects the replan 20 results. |
| `reach_analysis.py` | Reach failures of tasks 0-4 against the scene distribution of the training data. |

### Records of single experiments and obsolete scripts

Do not use the scripts below for new work. They stay as a record of what ran. In this repository they are in `archive/`.

- `queue_*.sh`, `wait_*.sh`, `r0_epoch_guard.sh`: one-time tmux waiters. Each one names the request of the coordinator in its first lines.
- `run_t9screen.sh`, `run_eq100.sh`, `run_replan_confirm.sh`, `run_snap_test.sh`, `run_d_r20.sh`: single experiments.
- `run_train_eval.sh`, `run_train_eval2.sh`: launchers of rounds 1 and 2. `run_train_eval4.sh` replaces them.
- `eval_columns.sh`, `eval_columns2.sh`, `sweep_replan.sh`: evaluations on seeds 42 and 101 only. `eval_sel.sh` replaces them.
- `probe_*.py`, `fit_*.py`, `smoke.py`, `time_ik.py`: analysis of the released demos. They are not necessary for data generation.

### Folders

- `results/`: result files (JSON) of `eval_expert.py` and `diagnose_policy.py`.
- `logs/`: train logs, evaluation logs, and the reports `report_RUN.txt`, `report_r20_RUN.txt`, `report_replan_RUN.txt`.

## The expert

We measured the items below from the released action arrays. They are the same in v1 and v2.

- One pick has eight segments: 40, 25, 12, 25, 35, 20, 10, and 20 steps (187 in total). Task 4 has two picks.
- The segments are: hover, descend, close, lift, carry, lower, open, retreat.
- A motion segment moves the grasp site on a straight line from the measured pose to the target pose.
  The interpolation is `3s^2 - 2s^3` with `s = (k + 1) / N`.
- The pick hover point is 0.12 m above the block center. The grasp point is the block center.
- The release point is 0.03 m above the center of a block that rests at the destination.
  This gives z = 0.063 m for the basket, 0.061 m for the plate, and 0.105 m for the stack.
- The destination hover point is 0.09 m above the release point.
- The gripper points straight down. Its yaw is the block yaw modulo 90 degrees.
  The expert uses the equivalent yaw that is nearest to the current gripper yaw.
- The gripper command follows `g += f((k + 1) / N) * (target - g)` in the close segment and in the open segment.
- Each step solves the IK from the previous command and clips the result to the joint range.

The expert reads the block pose at the start of each pick.
It reads the destination position at the start of the carry segment.

## Differences between the released expert, v1, and v2

The IK solver of the released expert is unknown.
The released solver and our solver agree to 1-3 mrad when the target pose is reachable.
They differ in two places:

- the first 20 steps, where the wrist is near a singularity at the home pose;
- the hover poses, where joint 5 stops at its limit (1.22 rad).

**v1** uses damped least squares with damping 1e-2, a maximum of 100 iterations for each step, and `rot_weight = 1.0`.
The mean absolute action error against the released demos is 0.025 rad on seed-0 scenes.
The success rate on new seeds is 89 %. The failures are scenes with a source block more than 0.455 m from the base.

**v2** changes one parameter: `rot_weight = 0.03`.
The solver multiplies the rotation error and the rotation Jacobian by this weight. The damping stays at 1e-2.
This change has two effects:

- The site position has priority. If joint 5 stops at its limit, the site stays on the target and the tilt takes the error.
- The orientation follows its target with low gain. It lags by some steps when the target orientation changes quickly.

Measured results for v2:

- At the grasp and at the release, the command of v2 equals the command of v1 on near scenes (0.00 mm, 0.00 degrees).
- At the end of the hover segment, the position error is 1-2 mm (v1: 27-58 mm). The tilt is 6-16 degrees (v1: 8-24 degrees).
- For a block beyond 0.47 m, the grasp has a position error of 0.4 mm (v1: 12-16 mm). The tilt is 3-4 degrees (v1: 4-6 degrees).
- The largest command change in one step has a median of 0.08 rad. The value for v1 is 0.21 rad. The value for the released demos is 0.26 rad.
- The mean absolute action difference between v2 and v1 is 0.022 rad on scenes below 0.44 m.
  The largest difference is in joint 4 or joint 6 near step 5.
- The mean absolute action error against the released demos is 0.033 rad on seed-0 scenes.
- The success rate is 6,000 of 6,000 on seeds 404, 505, and 606, and 738 of 738 on seed-0 scenes.

`IKSolver` also has `method="bounded"`. No generated batch uses it.

## Rules that we added after v2

All batches after v2 use `rot_weight = 0.03`. The rules below are options of `ScriptedExpert`. The default values give expert v2.

### t4 pose rule: `yaw_rule="pose"`

Task 4 has two picks. With the released rule, the second grasp yaw is the equivalent yaw nearest to the first grasp yaw.
The second grasp yaw then depends on the history of the episode. A policy that sees one frame cannot know this history.

With `yaw_rule="pose"`, each grasp yaw is the equivalent yaw nearest to the home yaw. It is always inside [-45, 45] degrees.
The two rules differ only at the second pick of task 4.
The batches `v3_t4`, `v3_t4_b`, `v3_near_t4`, and each t4 recovery batch from `rec_v3_t4` on use this rule.

### t9 stack-turn rule: `stack_turn=True`

In task 9 the red block goes onto the yellow block.
Without the rule, the frame "lift near the yellow block" and the frame "release on the yellow block" can look the same.

With `stack_turn=True`, each grasp yaw and each lift yaw is within 45 degrees of the home yaw.
During the carry, the gripper turns to +90 or -90 degrees from the home yaw.
The expert takes the sign that gives the smaller joint-6 angle at the destination hover point.
The arm state and both cameras then show which phase the episode is in.

The batches `v3_t9rule` and `v3_t9rule_b` use this rule. The t9 parts of recovery batch 6 use it too.

Result on the t9 screen (t9 successes of 200 on the four selection seeds):

- without the rule: 148;
- with 200 rule episodes: 172;
- with 300 rule episodes: 192.

### Near-scene generation: `--max-block-dist`

In a near scene, the red block is close to the yellow block. Policies failed more often in these scenes.
`gen_data.py --max-block-dist D` keeps only scenes with a block distance below `D` metres.
Each skipped scene has a line in the sidecar file with `"skipped": "block_dist"`.

- `v3_near`: tasks 0-3, `D = 0.11`, 102 episodes for each task.
- `v3_near_t4`: task 4 with the pose rule, `D = 0.11`, 102 episodes.
- `v3_near9dir`, `v3_near9dir_t4`: tasks 0-3 and task 4 (pose rule), `D = 0.09` and `--other-dir-min 30`, 60 episodes for each task.
  `--other-dir-min A` keeps only scenes in which the other block is `A` degrees or more from the grasp x axis of the first source block.
- `v3_t9near`: task 9 without the stack-turn rule, `D = 0.17`, 300 episodes. No current view uses it.

### Recovery generation

`gen_recovery.py` rolls out a policy checkpoint. At a takeover step, `RecoveryExpert` continues from the current state and completes the task.
A saved file holds the expert steps only, from the takeover step to the end.
The generator does not save a segment shorter than 60 steps, because the chunk size of `train.py` is 50.

`RecoveryExpert` uses the same segments, targets, yaw rule, gripper ramp, and IK as `ScriptedExpert`. It adds these items:

- It opens the gripper before a pick, if the gripper is not open and does not hold the block of the next pick.
- It raises the grasp site before a pick or a carry, if the site is too low.
- It does not grasp again, if the block of the next pick is already between the fingers.
- It skips a pick, if the block is already at its destination.

The takeover modes are:

- stall (`--p-stall`): the takeover occurs when the policy does not move for `--stall-window` steps;
- missed grasp (`--p-missed`): the takeover occurs after a failed grasp;
- random step: the remaining share. Batches 4, 5, and 6 do not use it.

Batches 1 to 4 start most segments with 10 frames in which the arm holds its pose and the gripper opens.
Models that we trained with these frames stopped in front of the block with an open gripper.
`trim_recovery.py` removes these frames. With `move_open` (batches 5 and 6), the gripper opens while the arm moves, and no trim is necessary.

The batches in current views are:

| Batch | Tasks | Rollout policy | Rollout setting | Expert options |
|---|---|---|---|---|
| `rec_v5` | 0-3, 5-9 | `act_plus_d256_200` | replan 10, no snap | `move_open` |
| `rec_v5_t4` | 4 | `act_plus_d256_200` | replan 10, no snap | `move_open`, pose rule |
| `rec_v6_t9_pilot`, `rec_v6_t9` | 9 | `act_plus_d256_200_t4pose_t9rule300_ep27_s1` | replan 20, no snap | `move_open`, `stack_turn` |
| `rec_v6_t9_r0` | 9 | `act_plus_d256_200_t4pose_t9rule300_ep27` | replan 20, no snap | `move_open`, `stack_turn` |
| `rec_v6` | 1, 3 | `act_plus_d256_200_t4pose_t9rule300_rec5_ep27` | replan 20, no snap | `move_open` |
| `rec_v6_t4` | 4 | `act_plus_d256_200_t4pose_t9rule300_rec5_ep27` | replan 20, no snap | `move_open`, pose rule |

## Views

A view is a folder of links in the layout that `train.py` reads. Each view has `view_mapping.jsonl`, which gives the source of each episode.
The views are in `/path/to/data/piper_gen`. The raw batches are in `/path/to/data2/piper_gen`.

| View | Content | Episodes |
|---|---|---|
| `v2_train_200t4pose_t9rule300` (R0) | 200 for each task of v2; task 4 = 200 pose-rule episodes; task 9 = 300 stack-turn episodes | 2,100 |
| `v2_train_200t4pose_t9rule300_rec5A` | R0 + 209 segments of `rec_v5` and `rec_v5_t4` | 2,309 |
| `v2_train_200t4pose_t9rule300_near` | R0 + 270 near-scene episodes | 2,370 |
| `v2_train_200t4pose_t9rule300_near_rec5` | the near view + the 209 segments | 2,579 |
| `v2_train_200t4pose_t9rule300_near_rec5_rec6t9` | the view above + the t9 segments of batch 6 | 2,825 |
| `v2_train_200t4pose_t9rule300_near_rec5_rec6all` | the view above + `rec_v6` and `rec_v6_t4` | 2,989 |

No view contains an episode from a selection seed, from set B, or from the held-out seed.

## Seeds

- Seed 0 is the seed of the released data. Do not use it for validation.
- The selection seeds are 42, 101, 202, and 303. We compare all runs on these seeds.
- The second check set (set B) is 8101, 8202, 8303, and 8404. The coordinator uses it for the final candidates.
- The held-out seed is 9001. It stays unused until the coordinator chooses the final recipe.
- Seeds 404, 505, and 606 validated the expert.
- No generated data uses the seeds above. `gen_data.py` refuses seeds 0, 42, 101, 202, 303, 404, 505, 606, and 9001 by default.
  The list in `gen_data.py` does not contain the seeds of set B. Do not use them for generation.
- Never use a generation seed for evaluation.

Generation seeds:

| Seeds | Batch |
|---|---|
| 1001-1006 | v1 (all tasks; the episode files were deleted) |
| 3001-3003 | v2, episodes 0-149 of each task |
| `2000 + 100 * task + i`, i = 0, 1, 2 | v2, episodes 150-299 of each task |
| 5001-5008, 5011-5020 | recovery batches 1 to 4 |
| 5021-5030 | `rec_v5`, `rec_v5_t4` |
| 5031-5060 | recovery batch 6 |
| 6001-6003 | `v3_t4` |
| 7001-7006 | `v3_t9near` |
| 7011-7016 | a superseded t9 batch |
| 7021-7026, 7031-7036 | `v3_t9rule`, `v3_t9rule_b` |
| 7041-7046 | `v3_t4_b` |
| 7051-7056 | `v3_near`, `v3_near_t4` |
| 7061-7066 | `v3_near9dir`, `v3_near9dir_t4` |
| 7201-7206 | `v5_wide` (wide layout, 600 episodes) |
| 7301-7308 | `v6_dr` (randomized scenes, level `ta_train`, 800 episodes) |
| 7401-7412 | `v7_dr` (randomized scenes, level `ta_train2`, 1,200 episodes) |

For one seed, tasks 0-4 have the same scene sequence. Tasks 5 and 6 share a sequence. Tasks 7 and 8 share a sequence.

## Commands

Set `MUJOCO_GL=egl` for all commands. Use the Python of `~/EECE490G-Robot-Learning/.venv`.

### Expert

Compare the expert with the released demos on seed-0 scenes:

```bash
python eval_expert.py seed0 results/seed0.json --expert-kwargs '{"rot_weight": 0.03}'
python report_seed0.py results/seed0.json
```

Measure the success rate on new seeds:

```bash
python eval_expert.py new results/new.json --seeds 404 505 606 --episodes 200 --expert-kwargs '{"rot_weight": 0.03}'
python report_new.py results/new.json
```

### Generation

Generate the v2 batch:

```bash
python gen_data.py --out /path/to/data/piper_gen/v2 --seeds 3001 3002 3003 --seed-base 2000 --n-seeds 3 \
    --per-seed 50 --procs 20 --gpus 0 1 2 3 --tag v2 --expert-kwargs '{"rot_weight": 0.03}'
```

Generate t9 episodes with the stack-turn rule:

```bash
python gen_data.py --out /path/to/data2/piper_gen/v3_t9rule --seeds 7021 7022 7023 7024 7025 7026 --tasks 9 \
    --per-seed 50 --tag v3_t9rule --expert-kwargs '{"rot_weight": 0.03, "stack_turn": true}'
```

Generate near-scene episodes of task 4 with the pose rule:

```bash
python gen_data.py --out /path/to/data2/piper_gen/v3_near_t4 --seeds 7051 7052 7053 7054 7055 7056 --tasks 4 \
    --per-seed 17 --max-block-dist 0.11 --tag v3_near_t4 --expert-kwargs '{"rot_weight": 0.03, "yaw_rule": "pose"}'
```

For recovery data, see the commands in `gen_rec_v6.sh`.

### Training and evaluation

Start a training with the launcher. `EPISODES_PER_TASK` 1000 selects all episodes of the view.

```bash
bash run_train_eval4.sh MODEL GPU RUN_NAME DATA EPISODES_PER_TASK "42 101" EPOCHS TRAIN_SEED
```

The launcher does these steps:

1. It trains with the unmodified `train.py`. The checkpoint goes to `/path/to/data/checkpoints/RUN_NAME`.
2. It runs the official evaluation with the in-model snap on seeds 42 and 101.
3. It runs `eval_sel.sh`: the official script without the snap on the four selection seeds, at replan 10 and at replan 20.
4. It runs `diagnose_policy.py` for the failure classes at both replan values.
5. It writes `logs/report_RUN_NAME.txt` (replan 10) and `logs/report_r20_RUN_NAME.txt` (replan 20).

Evaluate a finished run again, or on other seeds:

```bash
bash eval_sel.sh RUN GPU                               # full selection evaluation
bash eval_replan_official.sh RUN GPU 20 "8101 8202"    # official script, no snap, replan 20, given seeds
bash diag_seeds.sh RUN GPU "8101 8202" 20              # failure classes on the same seeds
python replan_official_table.py RUN                    # table of the official totals
REPLAN=20 python t9_by_dist.py RUN                     # t9 successes by block distance
python check_submission.py /path/to/data/checkpoints/RUN
```

The scripts do not change a fixed file.
`eval_replan_official.sh` makes the folder `RUN_nosnap_rK` with links to the weights and its own `config.json` (`grip_snap` false, `replan_every` K).

The selection rule is the sum of the four selection seeds from the official script at replan 20 without the snap.
Each report keeps the replan 10 column.

## Output of `gen_data.py`

- `taskXX/episode_NNNN.npz` has the released keys, dtypes, and shapes.
- `attempts/taskXX_seedSSSS.jsonl` has one line for each attempt. A failed attempt also has a line.
  Each line has the seed, the reset index, the success flag, the source block radius, the scene layout, and the episode path.
- `meta.json` has the arguments. `code/` has a copy of `expert.py` and `gen_data.py`.

The generator saves an episode only if `env.task_success` holds for 5 consecutive steps with an open gripper.
Reset index `k` of seed `s` is the k-th scene of `evaluate_multitask.py --seed s`.
