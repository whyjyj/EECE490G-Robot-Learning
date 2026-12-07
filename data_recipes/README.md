# `piper_gen_team/`: generated demonstrations and recovery segments

This folder holds 3,289 generated episodes (38.5 GiB) for the 10 tasks of the Piper pick-and-place project.
A scripted IK expert made all episodes in the project simulator.
The file format is the format of the TA data, so the fixed `train.py` reads this folder without a change.

**The 50 episodes per task from the TA are NOT in this folder.** No recipe below uses them.

Status: 2026-12-07. On 2026-12-07 we added 300 near-scene episodes (batches `v3_near9dir`, `v3_near9dir_t4`) and the list `near_rec5_rec6all_n9d`.
The results of 2026-12-07 are in the section "Update 2026-12-07: results with cosine LR".

## Quick start

1. Log in to Hugging Face with an account that is a member of the organisation.

   ```bash
   hf auth login
   ```

2. Download this folder only. `DATA_ROOT` is a folder on a local disk.

   ```bash
   hf download RL-Actuators-Team6/piper-data-extra --repo-type dataset \
       --include "piper_gen_team/*" --local-dir DATA_ROOT
   ```

3. Build the folder for one recipe. The example uses the best evaluated recipe.

   ```bash
   cd DATA_ROOT/piper_gen_team
   python make_view.py views/rec5A.txt DATA_ROOT/view_rec5A
   ```

4. Train on that folder.

   ```bash
   python train.py --model MODEL --data DATA_ROOT/view_rec5A --out checkpoint/NAME
   ```

To train on all 3,289 episodes, skip step 3 and use `--data DATA_ROOT/piper_gen_team`.
The list `views/near_rec5_rec6all_n9d.txt` holds the same 3,289 episodes in the order of our training runs.

## Disk space

**Caution: make sure that the disk has room for the image cache before you start `train.py`.**
On its first run, `train.py` writes uncompressed images to `<data>_cache/`, next to the data folder.
This cache is much larger than the raw files:

| Folder for `--data` | Raw files | Cache (about) |
|---|---|---|
| view of `base_R0` | 25 GiB | 185 GiB |
| view of `rec5A` | 27 GiB | 205 GiB |
| view of `near_rec5_rec6all` | 35 GiB | 267 GiB |
| full folder (`near_rec5_rec6all_n9d`) | 38.5 GiB | 295 GiB |

Each folder that you give to `--data` gets its own cache. Two recipes on one disk thus need two caches.

## Layout

```
task00/ ... task09/     episode_NNNN.npz, numbered from 0000 without a gap in each task
views/                  one list per recipe (members of this folder)
make_view.py            builds a folder for one list (standard library only)
view_mapping.jsonl      one line per episode: source batch, generation seed, reset index
README.md               this file
```

Each file has the keys of SPEC.md section 5:

- `front` (T, 240, 320, 3) uint8
- `wrist` (T, 240, 320, 3) uint8
- `state` (T, 7) float32
- `action` (T, 7) float32
- `instruction` str
- `task_id` int. This key is metadata only. A model must not use it as an input.

### File numbers in each task

The files of each task are in a fixed order: full demonstrations first, then near-scene demonstrations, then recovery segments.
The 300 episodes of 2026-12-07 come last, after the recovery segments (column "Added 2026-12-07").
The batch names are the names of the section "Source batches".

| Task | Full demonstrations | Near-scene demonstrations | Recovery segments | Added 2026-12-07 |
|---|---|---|---|---|
| 00 | 0000–0199 `v2` | 0200–0259 `v3_near` | 0260–0289 `rec_v5` | 0290–0349 `v3_near9dir` |
| 01 | 0000–0199 `v2` | 0200–0259 `v3_near` | 0260–0289 `rec_v5`, 0290–0332 `rec_v6` | 0333–0392 `v3_near9dir` |
| 02 | 0000–0199 `v2` | 0200–0259 `v3_near` | 0260–0289 `rec_v5` | 0290–0349 `v3_near9dir` |
| 03 | 0000–0199 `v2` | 0200–0259 `v3_near` | 0260–0289 `rec_v5`, 0290–0332 `rec_v6` | 0333–0392 `v3_near9dir` |
| 04 | 0000–0199 `v3_t4` | 0200–0229 `v3_near_t4` | 0230–0269 `rec_v5_t4`, 0270–0347 `rec_v6_t4` | 0348–0407 `v3_near9dir_t4` |
| 05 | 0000–0199 `v2` | none | 0200–0203 `rec_v5` | none |
| 06 | 0000–0199 `v2` | none | 0200–0208 `rec_v5` | none |
| 07 | 0000–0199 `v2` | none | 0200–0229 `rec_v5` | none |
| 08 | 0000–0199 `v2` | none | 0200–0205 `rec_v5` | none |
| 09 | 0000–0299 `v3_t9rule` | none | 0300–0346 `rec_v6_t9_pilot`, 0347–0478 `rec_v6_t9`, 0479–0545 `rec_v6_t9_r0` | none |

Episodes per task (tasks 0 to 9): 350, 393, 350, 393, 408, 204, 209, 230, 206, 546.

`train.py --episodes-per-task N` takes the first N files of each task.
On the full folder, `--episodes-per-task 200` thus gives full demonstrations only (for task 9: the first 200 of 300).

## Recipes and results

A recipe is a list in `views/`. `make_view.py` builds a folder from one list:

```bash
python make_view.py views/base_R0.txt OUT_DIR            # symbolic links (default)
python make_view.py views/base_R0.txt OUT_DIR --copy     # real copies
```

`make_view.py` numbers the files of each task from 0000 in the order of the list.
This order is the order of our training runs.
`OUT_DIR/view_members.txt` records the source file of each new file.

The conditions of the results are:

- Script: the official `evaluate_multitask.py`, with `replan_every` 20 and no gripper snap.
- Seeds: 42, 101, 202 and 303, with 50 episodes per task and seed. The number is the count of successes in 2,000 episodes.
- Model: our ACT variant with a ResNet encoder (30.0M parameters), 27 epochs, training seed 0.

| List | Episodes | Content | Successes of 2,000 |
|---|---|---|---|
| `base_R0` | 2,100 | 200 per task for tasks 0 to 8, 300 for task 9 | 1,955 |
| `rec5A` | 2,309 | `base_R0` + 209 recovery segments of batch 5 | **1,973** |
| `near` | 2,370 | `base_R0` + 270 near-scene episodes (tasks 0 to 4) | 1,955 |
| `near_rec5` | 2,579 | `near` + the 209 recovery segments of batch 5 | 1,963 |
| `near_rec5_rec6t9` | 2,825 | `near_rec5` + 246 recovery segments for task 9 | 1,979 |
| `near_rec5_rec6all` | 2,989 | `near_rec5_rec6t9` + 164 recovery segments for tasks 1, 3 and 4 | not evaluated |
| `near_rec5_rec6all_n9d` | 3,289 | `near_rec5_rec6all` + 300 near-scene episodes of 2026-12-07 (tasks 0 to 4) | not evaluated |

Limits of these results:

- Each result comes from one training seed. A second training seed of `base_R0` gave 1,917.
  A difference of 20 between two recipes is thus not reliable.
- We used the four seeds above to compare recipes. The numbers are thus not held-out results.
- The near-scene episodes alone gave no gain.
- With this model, we did not evaluate the last two recipes. The next section gives their results with cosine LR.

## Update 2026-12-07: results with cosine LR

These results use a later version of the model: the same ACT variant (30.0M parameters, 27 epochs) with a cosine LR decay (1e-4 to 5e-6).
The script, the replan setting and the four seeds are the same as above. Each number is the count of successes in 2,000 episodes.

| List | Model | Training seeds | Successes of 2,000 |
|---|---|---|---|
| `rec5A` | cosine LR | 8 seeds | 1,967 to 1,990, mean 1,977 |
| `near_rec5_rec6t9` | cosine LR | 3 seeds | 1,987, 1,992, 1,992 |
| `near_rec5_rec6all` | cosine LR | 5 seeds | 1,991 to 1,993 |
| `near_rec5_rec6all_n9d` | cosine LR + color jitter | 4 seeds | 1,974, 1,986, 1,995, 1,995 |

- The color jitter is a train-time image augmentation (hue, saturation, per-channel gain, brightness, contrast, blur, noise, random erasing).
  It keeps the success rate when the camera image changes. Its purpose is robustness, not a higher score in the simulator.
- The training seed changes the result by about 20. Compare recipes over several training seeds.
- These four seeds selected the recipes. The numbers are thus not held-out results.

## Source batches

`view_mapping.jsonl` gives the batch of each file. "Used" is the number of episodes in this folder.

### Full demonstrations (the scripted expert starts from the home pose)

| Batch | Tasks | Used | Expert | Generation seeds |
|---|---|---|---|---|
| `v2` | 0–3, 5–8 | 1,600 (200 per task) | base expert | 3001–3003 and 2000 + 100·task + i, i = 0, 1, 2 |
| `v3_t4` | 4 | 200 | base expert + pose rule | 6001–6003 |
| `v3_t9rule` | 9 | 300 | base expert + stack-turn rule | 7021–7026 |
| `v3_near` | 0–3 | 240 (60 per task) | base expert | 7051–7056 |
| `v3_near_t4` | 4 | 30 | base expert + pose rule | 7051–7056 |
| `v3_near9dir` | 0–3 | 240 (60 per task) | base expert | 7061–7066 |
| `v3_near9dir_t4` | 4 | 60 | base expert + pose rule | 7061–7066 |

- The scene sampler is the sampler of `evaluate_multitask.py` for the given seed.
  `reset_idx` in the mapping is the index of the scene in the sequence of that seed.
- A batch holds only successful episodes.
- `v3_near` and `v3_near_t4` hold only scenes where the distance between the two blocks is less than 11 cm.
  The policy failed most in these scenes.
- `v3_near9dir` and `v3_near9dir_t4` hold only scenes where the distance between the two blocks is less than 9 cm
  and the other block is 30° or more to the side of the grasp direction.
  A failure analysis showed 7.0 % failures in these scenes and 0.3 % in the other scenes.

### Recovery segments (a policy rolls out, then the expert takes over)

A trained policy controls the arm from the home pose.
At a takeover step, the scripted expert gets control and completes the task.

**A file holds only the expert steps, from the takeover step to the end.**
The first state of such a file is thus not the home pose.
A batch holds only segments that end in success and have 60 steps or more.

The mapping gives the takeover mode of each segment in `takeover_mode` and `takeover_reason`:

- `missed_grasp` (70 % of the attempts): the gripper closed and held no block. The takeover comes 3 to 30 steps later.
- `stall` (30 % of the attempts): the arm did not move for 20 steps.
- `policy_step_limit`: the policy did not complete the task in its step limit. The expert then starts from the last state.

If the policy completed the task without help, the attempt gave no file.

| Batch | Tasks | Used | Policy that rolled out | Expert at takeover | Generation seeds |
|---|---|---|---|---|---|
| `rec_v5` | 0–3, 5–8 | 169 (30, 30, 30, 30, 4, 9, 30, 6) | ResNet ACT, 200 per task of `v2`; replan 10 | base expert | 5021–5030 |
| `rec_v5_t4` | 4 | 40 | the same policy | pose rule | 5021–5030 |
| `rec_v6_t9_pilot` | 9 | 47 | `base_R0` model, training seed 1; replan 20 | stack-turn rule | 5031–5034 |
| `rec_v6_t9` | 9 | 132 | `base_R0` model, training seed 1; replan 20 | stack-turn rule | 5035–5044 |
| `rec_v6_t9_r0` | 9 | 67 | `base_R0` model, training seed 0; replan 20 | stack-turn rule | 5045–5050 |
| `rec_v6` | 1, 3 | 86 (43, 43) | `rec5A` model, training seed 0; replan 20 | base expert | 5051–5060 |
| `rec_v6_t4` | 4 | 78 | `rec5A` model, training seed 0; replan 20 | pose rule | 5051–5060 |

All policies ran without the gripper snap.
In the recovery batches, the gripper opens while the arm moves to the next target.
The expert does not hold the arm for the first "open".

## Expert rule changes for task 4 and task 9

**Task 4, pose rule.**
A block has several equivalent grasp yaws. The base expert takes the yaw nearest to the current gripper yaw.
The pose rule takes the yaw nearest to the home yaw, always in [-45°, 45°].
The two rules differ only at the second pick of task 4, where the gripper comes from the yaw of the first grasp.
With the pose rule, the grasp yaw depends only on the block pose.

**Task 9, stack-turn rule.**
Each grasp and lift yaw stays within 45° of the home yaw.
During the carry to the yellow block, the gripper turns to +90° or −90° from the home yaw.
The sign is the sign with the smaller joint-6 angle.
A policy that sees one frame can then tell "lift near the yellow block" from "release on the yellow block".
All task-9 episodes of this folder use this rule.

## Seeds

**Caution: do not use a generation seed for evaluation.** The scenes of these seeds are in the training data.
The list holds all seeds of the source batches:

- 2000–2002, 2100–2102, 2200–2202, 2300–2302, 2500–2502, 2600–2602, 2700–2702, 2800–2802
- 3001–3003
- 5021–5060
- 6001–6003
- 7021–7026
- 7051–7056
- 7061–7066

No episode of this folder comes from the seeds 0, 42, 101, 202, 303, 404, 505, 606 or 9001.
We used 42, 101, 202 and 303 to select recipes, and we kept 9001 as a held-out seed.
