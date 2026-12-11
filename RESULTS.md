# Results

Status: 2026-12-11 11:53 KST. The final model changed on 2026-12-11: it is the stage-1 checkpoint (training seed 4) after a short fine-tuning on randomized-scene data. The next section has its results. The sections after it describe stage 1 and the earlier comparisons.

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

## Final model: fine-tuning on randomized scenes (2026-12-11)

On 2026-12-10 the TA announced an evaluation environment with added noise: extra objects on the table, brighter or darker scenes, blocks close together, and possibly other changes. The tasks, the objects and the success criteria stay the same.

### What we did

1. We wrote a test that changes the simulator scene in the same way (`tools/ta_like.py`, levels in `datagen/ta_noise.py`).
2. The test showed the largest weakness of all our earlier models: 3D objects next to a block (80 to 91 % success, level `distract_touch`).
3. The scripted expert made 2,000 demonstrations in randomized scenes (`datagen/gen_dr.sh`).
4. We continued the training of the stage-1 checkpoint for 4 epochs on the larger view (3,289 + 600 wide-layout + 2,000 randomized-scene episodes).

Final model = `ftd_s4_d2e4_lr5`:

- Stage 1: class `act_plus_d256_cos_rob2`, 27 epochs from scratch, learning rate 1e-4, training seed 4 (the section "Stage 1 recipe").
- Stage 2: class `act_plus_d256_cos_rob3g`, 4 epochs from the stage-1 weights, learning rate 5e-5 with cosine decay, training seed 4.
- The network, the parameter count (30.03M) and the inference setting are the same as in stage 1.

### The TA-like test

- The loop is the official evaluation loop. After each reset, a randomizer changes the scene.
- One level has 10 tasks × 20 episodes = 200 episodes. The seeds are 5151, 6262 and 7373.
- We compared the models with seed 5151. Seeds 6262 and 7373 came later and confirm the order.

| Level | Change |
|---|---|
| `clean` | none (control) |
| `camera` | front camera moved up to 4 cm, target point up to 3 cm, field of view ±3°; wrist camera 2 mm and 1.5° |
| `light` | all lights ×0.6 to ×1.35, main light tilted up to 30°, colour tint up to 10 % |
| `distract` | 2 or 3 extra objects, drawn only (no collision), half of them next to a block |
| `distract_free` | the same with free bodies that the gripper can push |
| `distract_touch` | 2 or 3 free extra objects, all next to a block |
| `distract_new` | as `distract_touch`, with 4 body shapes that are in no training batch and a second colour list |
| `ta` | 0 to 3 free objects + light + camera in one episode |
| `ta_new` | as `ta`, 1 to 3 objects with the held-out shapes and the second colour list |
| `ta_hard` | 2 to 4 objects, light ×0.45 to ×1.5, tilt 45°, tint 25 %, camera 7 cm, floor shade |

Successes of 600 (3 seeds × 200):

| Level | Stage-1 model (seed 4) | **Final model** |
|---|---|---|
| `clean` | 598 | 600 |
| `camera` | 591 | 598 |
| `light` | 562 | 594 |
| `distract` | 523 | 588 |
| `distract_free` | 506 | 593 |
| `distract_touch` | 491 | 592 |
| `distract_new` | 527 | 595 |
| `ta` | 444 | **593** |
| `ta_new` | 458 | 596 |
| `ta_hard` | 329 | 583 |

- The gain holds for the held-out shapes (`distract_new`, `ta_new`). The model did not only learn the six training shapes.
- The colours of these two levels are not strictly held out, because batch `v7_dr` gives most extra objects a random colour.
- Team model S11 on seed 5151 (of 200): `clean` 200, `camera` 153, `light` 154, `distract` 144, `distract_free` 139, `distract_touch` 136, `distract_new` 167, `ta` 100, `ta_new` 89, `ta_hard` 44.

### All tests of the candidates

| Model | Stages | Official, 20 seeds (of 10,000) | 23-condition test bench (of 4,600) | Tests A to F (of 3,000) | `ta`, 3 seeds (of 600) | `ta_hard`, 3 seeds (of 600) |
|---|---|---|---|---|---|---|
| Stage-1 model (seed 4) | 1 | 9,980 | 4,517 | 2,995 | 444 | 329 |
| + 600 wide-layout episodes, 4 epochs (`ftw_r3g_e4`) | 2 | 9,986 | 4,563 | 2,993 | 492 | 379 |
| + 2,600 episodes, 4 epochs, lr 2e-5 (`ftd_s4_d2e4`) | 2 | 9,986 | 4,586 | 2,995 | 586 | 574 |
| **+ 2,600 episodes, 4 epochs, lr 5e-5 (`ftd_s4_d2e4_lr5`, final)** | 2 | **9,989** | 4,581 | **2,998** | 593 | 583 |
| `ftw_r3g_e4` + 2,000 randomized episodes, 4 epochs, lr 5e-5 | 3 | 9,987 | 4,587 | 2,996 | 597 | 582 |
| Another base (`rob3`, training seed 3) + 2,600 episodes, lr 2e-5 | 2 | 9,986 | not run | not run | 588 | 574 |
| As `ftd_s4_d2e4`, with joint-state augmentation | 2 | 9,950 | 4,578 | 2,996 | 590 | 566 |

- The 20 seeds are the selection set, set B, set C and set D (seeds 1, 7, 20, 123, 1234, 2025, 2026, 12345).
- The two-stage model with learning rate 5e-5 and the three-stage model are equal inside the noise of the tests. We took the model with two stages.
- The same recipe with another training seed in stage 2 (seed 5, lr 2e-5): selection set 1,997, `ta` 196 of 200, `ta_hard` 187. The gain is not from one seed.
- Six epochs in place of four (lr 3e-5): selection set 1,997, `ta` 195, `ta_hard` 188. No gain.
- One training from scratch on the stage-2 view (15 epochs, class `rob3g`): selection set 1,980 of 2,000. The two stages are better.

Scene-layout test (`tools/scene_ood.py`, seed 4242, 10 conditions × 200 episodes): the basket and the blocks are outside the official reset range, the blocks are smaller or larger, or a block moves a little after the reset.

- The stage-1 model has 1,932 of 2,000. Its lowest condition is the basket position with 10 cm jitter (161 of 200).
- The models with the wide-layout episodes have 1,980 or more. The final model has 1,983, and its lowest condition has 196 of 200.

### Other noise types (test bench of S11, 200 episodes per condition)

| Condition | Stage-1 model | **Final model** | With joint-state augmentation |
|---|---|---|---|
| Joint offset ±0.02 rad | 81 | 60 | 194 |
| Joint noise 0.03 | 152 | 129 | 195 |
| Action noise 0.03 | not run | 167 | 177 |
| Action delay 12 steps | not run | 103 | 122 |
| Front image shifted by 24 pixels | 92 | 192 | 160 |
| Front image rotated by 10° | 165 | 185 | 153 |

- The final model is weak when the joint readings have an offset. The stage-1 model has the same weakness.
- Joint-state augmentation removes this weakness. But the official score falls to 9,950 of 10,000, and objects next to a block are a little weaker (183 of 200 against 194). We did not take it.

### Fine-tuning rehearsal for the real-robot stage

- Domain R2 and R3: a large camera change and a fixed offset on each joint reading, in the simulator.
- The fixed `train.py` continues from the submission checkpoint (`ACT_INIT_FROM`) with 10 demonstrations per task, 20 epochs, learning rate 1e-5.

| Model | R2 without fine-tuning | R2 after fine-tuning (of 200) | Official scene after the fine-tuning (of 100) |
|---|---|---|---|
| Stage-1 model (seed 4) | 3 of 100 | 175 to 180 (4 runs) | 70 to 81 |
| Final model | 63 of 200 | 161, 167 | 52, 53 |
| `ftd_s4_d2e4` (same recipe, lr 2e-5) | 70 of 200 | 152, 177, 178 | 48 to 52 |

- Without fine-tuning the final model is much better in the changed domain.
- After the short fine-tuning it is about 10 points lower than the stage-1 model, and the runs differ more.

### Submission folder

- `submission/model.py`: the course file with our classes below the marker line. The part above the marker is byte-identical to the course file.
- Checks of the folder: outputs equal to the full `model.py` (difference 0), `datagen/check_submission.py` passes (120.2 MB), official evaluation with seed 42 in an empty folder: 500 of 500.

## Stage 1 recipe (the final model until 2026-12-10)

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

- Seed 4 is the stage-1 checkpoint of the final model: 99.85 % on 6,000 episodes.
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
| Official script on seeds 1001, 2002, 5005, 6006 (2,000 episodes) | 1,996 (99.8 %) | not run | 1,995 (99.75 %) | not run |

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
| Perturbation tests A to F: A / B / C / D / E / F (500 each) | 2,995: 499 / 500 / 500 / 499 / 499 / 498 | 2,817: 498 / 499 / 500 / 473 / 373 / 474 |
| The 23-condition test bench (4,600 episodes) | 4,522 (98.3 %) | 4,323 (94.0 %) |
| – light from the side | 96.5 % | 62.5 % |
| – camera field of view changed | 100.0 % | 39.0 % |
| – front camera moved by 5 cm | 84.5 % | 68.0 % |
| – 3 unknown objects on the table | 91.5 % | 95.5 % |
| – arm servo gain ×0.7 | 96.0 % | 100.0 % |
| The 59-condition test bench of S11 (11,800 episodes) | 10,690 (90.6 %) | 11,507 (97.5 %) |
| – its 34 camera and calibration conditions, mean | 96.2 % | 97.6 % |

- The S11 numbers of the first four rows are from the files of its authors. We measured the other numbers.
- The two models are equal on the official script and on the scene lists: the differences are 1 to 3 episodes.
- The two test benches give opposite results. On the 23-condition test bench this line is higher (98.3 % against 94.0 %). On the 59-condition test bench S11 is higher (97.5 % against 90.6 %).
- The 23-condition test bench changes the simulator scene (light, camera pose, objects). S11 is weak there for side light and for camera changes.
- The 59-condition test bench changes images, joint readings and timing. This line is weak there for errors in the joint readings. The next section gives the conditions.
- On tests D and F, S11 fails most in tasks 4 and 9. On test E (image shift and scale) S11 has 373 of 500, with failures in all tasks but task 7.
- On sets B and C the two models have the same sums (1,996 and 1,997). S11 fails in tasks 4, 7, 9 and 5. Our model fails one or two times in tasks 2, 3, 4, 5, 6 and 9.
- All our failures on the 7 seeds of S11 are in task 4.
- Our model predicts one time per 20 control steps, and S11 predicts at each step. One prediction takes about the same time in the two models.
- The CPU of the server was busy during the time measurement, so the two times are upper limits.

### The 59-condition test bench of S11

Tool: `tools/eval_robust.py` of the S11 branch, seed 20261203, 10 tasks × 20 episodes for each condition (200 episodes).
The table shows the conditions where the two models differ by 5 episodes or more.

| Condition | This line (seed 4) | S11 |
|---|---|---|
| Constant offset of the joint readings, ±0.02 rad | 82 | 200 |
| Constant offset of the joint readings, ±0.05 rad | 10 | 199 |
| Constant offset of the joint readings, ±0.10 rad | 0 | 178 |
| Noise on the joint readings, 0.01 rad | 194 | 200 |
| Noise on the joint readings, 0.03 rad | 146 | 200 |
| Front image moved by 24 pixels | 91 | 149 |
| Front image turned by 10° | 166 | 193 |
| Action delay of 8 / 10 / 12 steps, no compensation | 163 / 139 / 123 | 180 / 180 / 180 |
| Action noise 0.03 | 159 | 196 |
| Brightness, levels 2 and 3 | 197 / 190 | 190 / 185 |
| Blur, level 5 | 183 | 174 |
| Occlusion, two levels | 199 / 183 | 191 / 177 |
| Action delay of 5 steps, no compensation | 196 | 185 |

- **The main weakness of this line is an error in the joint readings.** An offset of 0.02 rad (about 1°) is sufficient for a failure. The probable cause: the policy takes the arm pose from the joint state and not from the images.
- S11 trains with noise and with an offset on the joint state (`state_noise` 0.02, `state_bias` 0.03). This line did not.
- The test adds the offset to the observation only. On a real arm an encoder offset changes the reading and the command together. Thus the number is not a direct prediction for the real robot.
- With a compensated action delay, the two models are equal (197 to 200).
- **Action from this result (2026-12-08 01:04):** the new class `act_plus_d256_cos_rob2s` adds the same joint-state augmentation to `rob2`. Five runs are in training (3 on the final view, 2 on the view without the near-block scenes). No result yet.

## Cross-evaluation with team model g_tr9

g_tr9 is a third model of the team: class `act_g3`, two ResNet18 with ImageNet weights, `d_model` 384, 45.16M parameters, 173 MB, 8,449 training episodes.
It executes 25 steps of each chunk with temporal ensembling. Our numbers are for training seed 4.

| Test | This line (seed 4) | g_tr9 |
|---|---|---|
| Official script, the 4 evaluation seeds of g_tr9: 1001, 2002, 5005, 6006 (2,000 episodes) | 1,996 (499 / 498 / 500 / 499) | 1,967 (494 / 494 / 487 / 492) |
| Image-perturbation probe of g_tr9, 9 conditions, seed 7 (1,800 episodes) | 1,796 | 1,752 |
| Official script, our three seed sets (6,000 episodes): selection / B / C | 5,991 (1,998 / 1,996 / 1,997) | 5,882 (1,963 / 1,956 / 1,963) |
| Perturbation tests A to F: A / B / C / D / E / F (500 each) | 2,995: 499 / 500 / 500 / 499 / 499 / 498 | 2,949: 494 / 493 / 494 / 491 / 494 / 483 |
| The 23-condition test bench (4,600 episodes) | 4,522 (98.3 %) | 4,430 (96.3 %) |
| – 3 unknown objects on the table | 91.5 % | 87.0 % |
| – front camera moved by 5 cm | 84.5 % | 95.5 % |
| – light from the side | 96.5 % | 94.5 % |
| – camera field of view changed | 100.0 % | 96.5 % |

- The g_tr9 numbers of the first two rows are from the README of its authors. We measured our numbers with their code tree and their probe.
- We measured g_tr9 on our seed sets with its own code tree and its public checkpoint: 98.0 % on 6,000 episodes.
- g_tr9 fails most in task 4: 558 of 600. Each other task has 583 or more of 600.
- On tests A to F, g_tr9 loses about 6 episodes in each test, also in the mild tests A to C. No test shows a collapse. S11 has 2,817 on the same tests.
- On the 23-condition test bench, g_tr9 has 94 % to 99 % in all conditions but the unknown objects (87.0 %). Its result for the moved front camera (95.5 %) is the best of the three models.
- On the 59-condition test bench of S11, g_tr9 has 10,728 of 11,800 (90.9 %). The section "Three models on the 59-condition test bench" gives the groups.

Probe conditions, successes of 200:

| Model | none | dark | bright | warm | desat | noise | blur | shift | combo |
|---|---|---|---|---|---|---|---|---|---|
| This line (seed 4) | 199 | 200 | 200 | 199 | 199 | 199 | 200 | 200 | 200 |
| g_tr9 | 198 | 197 | 197 | 192 | 196 | 193 | 194 | 190 | 195 |

- The data generators of g_tr9 and the official script use different random streams, so no training scene of g_tr9 is an evaluation scene.

### Three models on the 59-condition test bench

Tool and conditions as in the S11 section: seed 20261203, 200 episodes for each condition.

| Group (conditions) | This line (seed 4) | S11 | g_tr9 |
|---|---|---|---|
| All (59), episodes of 11,800 | 10,690 (90.6 %) | 11,507 (97.5 %) | 10,728 (90.9 %) |
| No change (1) | 100 % | 100 % | 96.0 % |
| Camera image (28) | 98.2 % | 98.2 % | 93.8 % |
| Camera calibration (6) | 86.8 % | 94.9 % | 92.4 % |
| Timing (17) | 92.8 % | 96.9 % | 89.5 % |
| Joint readings (5) | 43.2 % | 97.7 % | 75.3 % |
| Actuation (2) | 89.5 % | 99.0 % | 94.2 % |

| Condition, successes of 200 | This line (seed 4) | S11 | g_tr9 |
|---|---|---|---|
| Offset of the joint readings, ±0.02 rad | 82 | 200 | 168 |
| Offset of the joint readings, ±0.05 rad | 10 | 199 | 131 |
| Noise on the joint readings, 0.03 rad | 146 | 200 | 192 |
| Front image moved by 24 pixels | 91 | 149 | 173 |
| Front image turned by 10° | 166 | 193 | 180 |
| Action delay of 12 steps, no compensation | 123 | 180 | 105 |

- S11 is the best model on this test bench. This line and g_tr9 have the same total.
- This line is equal to S11 on the 28 camera-image conditions. It is the weakest of the three on the joint readings.
- g_tr9 is the best of the three for a large shift of the front image.

### Summary of the three models

| Test | This line (seed 4) | S11 | g_tr9 |
|---|---|---|---|
| Official script, our seed sets | 5,991 of 6,000 | 4,492 of 4,500 (this line: 4,493) | 5,882 of 6,000 |
| Perturbation tests A to F (3,000) | 2,995 | 2,817 | 2,949 |
| 23-condition test bench (4,600) | 4,522 | 4,323 | 4,430 |
| 59-condition test bench (11,800) | 10,690 | 11,507 | 10,728 |

### Review of the public dataset of g_tr9

The authors of g_tr9 published their 7,949 generated episodes (91 GiB). We examined all files on 2026-12-08.

| Part | Episodes | Steps per episode (single-block tasks) | Mean joint step | Mean gap between command and next state |
|---|---|---|---|---|
| Our full demonstrations | 2,100 | 187 (fixed) | 0.017 to 0.020 rad | 0.058 to 0.064 rad |
| `g1` clean | 1,496 | 163 to 386, mean 204 | 0.022 to 0.027 rad | 0.137 to 0.151 rad |
| `g2`, `g3` with DART noise | 2,991 | 170 to 500, mean 207 | 0.024 to 0.031 rad | 0.137 to 0.154 rad |
| `g5` with render randomization | 1,000 | 179 to 453, mean 205 | 0.024 to 0.029 rad | 0.138 to 0.153 rad |
| `dag1` to `dag3`, takeover segments | 2,462 | 65 to 474, mean 157 | 0.013 to 0.018 rad | 0.087 to 0.112 rad |

- All 7,949 files have the correct format, the same instruction text as ours and the correct task number.
- The expert of g_tr9 moves faster than ours, and its command is 2.3 times farther ahead of the arm than ours.
- The 500 TA demonstrations have 187 steps (374 for task 4). Their mean joint step is 0.019 to 0.024 rad and their gap is 0.061 to 0.070 rad. Our expert is close to the TA expert in all three values.
- For this reason we do not mix these episodes into the final recipe: the model would get two different action styles for the same scene. The authors of g_tr9 found the same effect for a mix of expert speeds. Our earlier mix with 1,500 demonstrations of another teammate gave no gain.
- `g5` is the only part with content that our data does not have (light, floor colour, small camera changes at render time). We keep it as a candidate. The decision waits for the six runs with randomized data of another teammate.

## Recipes that we compared

The numbers are 3-set sums of single training seeds, 27 epochs.

| Recipe | 3-set sums | Test F (of 500) |
|---|---|---|
| `rob2`, view with near-block scenes (final recipe) | 5,991 / 5,987 / 5,985 / 5,979 / 5,978 / 5,978 / 5,976 / 5,975 / 5,972 / 5,958 | 493 to 499 |
| `rob2`, view without the 300 near-block scenes | 5,977 / 5,967 / 5,966 / 5,964 / 5,963 / 5,959 / 5,958 | 494 to 499 |
| `rob`, view without the 300 near-block scenes | 5,992 / 5,991 / 5,983 / 5,983 / 5,981 / 5,975 / 5,970 / 5,970 / 5,952 | 421 to 474 |
| `rob`, view with near-block scenes | 5,985 (one seed; five more seeds have 1,984 to 1,993 on the selection set) | 444 to 466 |
| `rob15`, view without the 300 near-block scenes | 5,978 / 5,977 / 5,976 / 5,970 / 5,963 | 491 to 497 |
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

- Checks of the final model with seeds and conditions that we did not use for the selection.
- The 2-page report for the submission folder.

`data_recipes/README.md` describes the views and the source batches.
