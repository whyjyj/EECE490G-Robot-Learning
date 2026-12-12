# Piper pick-and-place, Team 6: ACT with cosine decay, robustness augmentation and randomized-scene data

This repository holds the code, the data recipes and the results of one of the model lines of Team 6 for the Robot Learning final project.
The task is language-conditioned pick-and-place with a simulated Agilex Piper arm in MuJoCo (10 tasks).

Status: 2026-12-12 21:32 KST. The numbers of all runs are in [`RESULTS.md`](RESULTS.md).

## Checkpoint of the final model

**Download: [`piper_gen_team/checkpoints/ftd_s4_d2e4_lr5/`](https://huggingface.co/datasets/RL-Actuators-Team6/piper-data-extra/tree/main/piper_gen_team/checkpoints/ftd_s4_d2e4_lr5)** (Hugging Face, private team dataset; log in with an account of the team organisation).

The folder is the full submission folder: `model.py`, `checkpoint/` (weights, config, normalization, vocabulary), `manifest.json` and `requirements-extra.txt`.

```bash
hf download RL-Actuators-Team6/piper-data-extra --repo-type dataset \
  --include "piper_gen_team/checkpoints/ftd_s4_d2e4_lr5/*" --local-dir dl
mv dl/piper_gen_team/checkpoints/ftd_s4_d2e4_lr5 team06
```

## 요약 (팀원용)

**2026-12-11 변경: 최종 모델을 바꿨습니다.** 조교 공지(평가 환경에 노이즈 추가: 테이블 위 추가 물체, 조명 변화 등)에 맞춘 것입니다.

- **최종 모델**: 이전 최종(학습 시드 4, `act_plus_d256_cos_rob2`)의 가중치에서 시작해, 장면을 무작위로 바꾼 시연 2,000개와 넓은 배치 시연 600개를 더한 데이터로 4 에폭 더 학습한 모델입니다 (클래스 `act_plus_d256_cos_rob3g`, 학습률 5e-5). 네트워크와 추론은 그대로입니다. 30.03M 파라미터, 체크포인트 약 120 MB.
- **공식 점수**: 공식 평가 스크립트로 20개 시드(10,000회) 중 9,989회 성공 (99.89 %). 이전 최종은 같은 20개 시드에서 9,980회.
- **공지 환경을 흉내 낸 시험** (`tools/ta_like.py`; 추가 물체, 조명, 카메라 변화를 한 에피소드에 섞음, 시드 3개 × 200회): 600회 중 593회 성공. 이전 최종은 444회, S11은 시드 1개에서 200회 중 100회.
- **가장 큰 약점이던 "블록 바로 옆 추가 물체"**: 600회 중 592회 (이전 최종 491회). 학습에 쓰지 않은 모양의 물체에서도 595회.
- **팀원 강건성 도구(23개 조건)**: 4,600회 중 4,581회 (99.6 %). 이전 최종 4,517회.
- **남은 약점**: 관절 값 오차(±0.02 rad에서 200회 중 60회)와 긴 지연. 이전 최종과 같은 약점입니다. 관절 노이즈 증강을 같이 쓰면 이 약점은 없어지지만 공식 점수가 0.4 %p 낮아져서 쓰지 않았습니다.
- **실물 단계 리허설** (가상 실물 환경에서 시연 10개로 미세조정): 미세조정 없이 63 / 200 (이전 최종 3 %), 미세조정 뒤 161~167 / 200 (이전 최종 175~180).
- **S11, g_tr9와의 교차 평가**: 이전 최종 기준의 표가 `RESULTS.md`에 있습니다.
- **fine-tuning 수정 패치 (g_tr9, S11)**: `finetune_fix/README.md`.
- **체크포인트**: 최종 모델의 제출 폴더를 팀 비공개 Hugging Face 데이터셋에 올렸습니다: [`piper_gen_team/checkpoints/ftd_s4_d2e4_lr5/`](https://huggingface.co/datasets/RL-Actuators-Team6/piper-data-extra/tree/main/piper_gen_team/checkpoints/ftd_s4_d2e4_lr5) (팀 조직 계정으로 로그인 필요).
- **어디를 보면 되나**: 결과는 `RESULTS.md` 맨 위 장, 재현 방법은 아래 3장, 제출용 `model.py`는 `submission/model.py`.

## 1. At a glance

| Item | Value |
|---|---|
| Official evaluation, 20 seeds × 10 tasks × 50 episodes | **9,989 of 10,000 (99.89 %)** |
| TA-like test, mixed level (extra objects + light + camera), 3 seeds × 200 episodes | **593 of 600** (the model before the change: 444) |
| TA-like test, extra objects next to a block, 3 seeds × 200 episodes | 592 of 600 (before: 491) |
| Camera-image perturbation tests A to F, 500 episodes each | 2,998 of 3,000 |
| A teammate's robustness test bench, 23 simulator conditions | 4,581 of 4,600 (99.6 %) |
| Parameters | 30.03M (limit 50M) |
| Checkpoint | about 120 MB (limit 250 MB), safetensors + JSON |
| Inference | one forward pass per 20 control steps (`replan_every` 20); mean 1.2 ms per control step, maximum 19 ms (RTX 3090) |
| Training | stage 1: 27 epochs from scratch; stage 2: 4 epochs from the stage-1 weights; 1 GPU, batch 32; about 24 GPU hours in total |
| Pretrained weights, external data | none |

Conditions of all numbers: the unmodified `evaluate_multitask.py` and the default `ModelPolicy`, `replan_every` 20, no gripper snap.

### The other model lines of the team

| | This line, stage 1 (seed 4) | Team model S11 (branch `team06-final-s11` of the team fork) |
|---|---|---|
| Encoders | 2 ResNet18 from scratch | 2 ResNet18 with ImageNet weights, FiLM |
| Parameters / checkpoint | 30.03M / about 120 MB | 32.71M / 130.9 MB |
| Training data | 3,289 generated episodes | 7,104 and 7,163 episodes (3 training stages) |
| Action execution | 20 of 50 predicted steps, then a new chunk | a new chunk at each step, temporal ensembling |
| Official evaluation by its own authors | 5,991 of 6,000 on 12 seeds | 3,494 of 3,500 on 7 seeds |

- The two lines used different evaluation seeds, so the two scores in this table are not a comparison.
- Cross-evaluation: on the 7 seeds of S11, this line has 3,495 of 3,500 and S11 has 3,494. On the 59-condition test bench of S11, this line has 90.6 % and S11 has 97.5 %. `RESULTS.md` has the tables. Some rows are in work.
- A third model of the team is g_tr9 (ImageNet ResNet18, 45.16M parameters). `RESULTS.md` has the cross-evaluation with it.

## 2. Repository layout

| Path | Content |
|---|---|
| `RL_project/` | Course code. Only `model.py` is ours. The other files are the fixed TA files. |
| `PROTECTED.sha256` | Hashes of the fixed files. Check: `cd RL_project && sha256sum -c ../PROTECTED.sha256`. |
| `datagen/` | Scripts for data generation, training and evaluation. Read `datagen/README.md` first. |
| `datagen/archive/` | Records of single experiments and old launchers. They are not necessary for new work. |
| `data_recipes/` | The recipe lists (`views/`), `make_view.py` and the description of the generated data. |
| `tools/` | `make_submission.py`: builds the submission folder from one checkpoint. `ta_like.py`: the TA-like test. `scene_ood.py`: the scene-layout test. `slim/make_v5.py`: builds the short `model.py` of the submission from the full `model.py`. |
| `submission/` | `model.py` and `manifest.json` of the submission folder (no checkpoint). |
| `reports/` | Result reports of the runs, one folder per training server. |
| `RESULTS.md` | The summary of the results. |

Not in this repository:

- Checkpoints, training data and image caches. They are too large for git.
- The generated training data of stage 1 is in the private Hugging Face dataset of the team: `RL-Actuators-Team6/piper-data-extra`, folder `piper_gen_team/` (3,289 episodes, 38.5 GiB).
- The 2,600 episodes of stage 2 are not in the dataset. `datagen/gen_dr.sh` makes 2,000 randomized-scene episodes with the same levels and seeds.
- **The checkpoint of the final model** (the submission folder: `model.py`, `checkpoint/`, `manifest.json`) is in the same private dataset: [`piper_gen_team/checkpoints/ftd_s4_d2e4_lr5/`](https://huggingface.co/datasets/RL-Actuators-Team6/piper-data-extra/tree/main/piper_gen_team/checkpoints/ftd_s4_d2e4_lr5). The README of that folder gives the download and evaluation commands. The dataset is private: log in with an account of the team organisation.

Names and paths:

- The training servers have the neutral names `serverA` to `serverF`. A run name that ends in `_serverB`, `_serverC` or `_serverF` is a run on that server.
- The scripts in `datagen/` are copies of the scripts that we use. Their paths are placeholders that start with `/path/to/`. Replace them with your own paths before you start a script.
- The scripts in `datagen/archive/` call other scripts by their old location in `datagen/`. Move a script back before you start it.

## 3. How to reproduce the final model

The final model has two training stages. Steps 1 to 5 are stage 1. Step 6 is stage 2.

1. Download `piper_gen_team/` from the Hugging Face dataset. `data_recipes/README.md` gives the command and the disk space.

   **Caution: the image cache of this view needs about 290 GiB on a local disk.** `train.py` writes it on its first run.

2. Build the view:

   ```bash
   python make_view.py views/near_rec5_rec6all_n9d.txt OUT_DIR
   ```

3. Train with the fixed `train.py`:

   ```bash
   ACT_SCHED_STEPS=524000 python train.py --model act_plus_d256_cos_rob2 --data OUT_DIR \
       --out checkpoint/NAME --epochs 27 --seed SEED
   ```

   `ACT_SCHED_STEPS` is the number of optimizer steps of the full training (27 epochs of about 19,400 steps for this view).
   The cosine schedule needs this number. If it is wrong, the learning rate ends too high or too low.
   `datagen/run_train_eval4.sh` shows the full command line that we use, with the evaluations.

4. Set `replan_every` to 20 and `grip_snap` to false in `config.json` of the checkpoint.
   `tools/make_submission.py` sets the two values when it builds the submission folder.

5. Evaluate with the official script:

   ```bash
   MUJOCO_GL=egl python evaluate_multitask.py --ckpt-dir checkpoint/NAME --seed 42
   ```

6. Stage 2: continue from the stage-1 checkpoint on the larger view.

   - Make the 600 wide-layout episodes (batch `v5_wide`: `gen_data.py` with `--env-set '{"BASKET_JITTER": 0.10, "OPEN_Y_RANGE": [-0.31, 0.31]}'`, seeds 7201 to 7206, 10 episodes per seed and task).
   - Make the 2,000 randomized-scene episodes: `cd datagen && bash gen_dr.sh OUT_ROOT`.
   - Add the episode files of the 18 batch folders to a copy of the stage-1 view (`OUT_DIR2`).
   - Use `submission/model.py` as `model.py`. It reads the environment variable `ACT_INIT_FROM` and loads the stage-1 weights before the training starts. The fixed `train.py` has no option for this.

   ```bash
   ACT_INIT_FROM=checkpoint/STAGE1 ACT_SCHED_STEPS=137732 python train.py --model act_plus_d256_cos_rob3g \
       --data OUT_DIR2 --out checkpoint/NAME --epochs 4 --lr 5e-5 --seed 4
   ```

   `ACT_SCHED_STEPS` is 4 epochs of 34,433 steps for this view. Then do steps 4 and 5 again for the new checkpoint.

**Caution: the image cache of the stage-2 view needs about 525 GiB.**

**Caution: one training seed is not a result.** The same recipe gives 1,974 to 1,998 of 2,000 on the selection seeds for 12 training seeds.
Train several seeds and compare the sum over the three seed sets of `RESULTS.md`.

### Evaluation scripts

| Purpose | Script |
|---|---|
| Official score without the gripper snap, four seeds, replan 10 and 20, failure classes | `datagen/eval_sel.sh` |
| Official script at one replan value | `datagen/eval_replan_official.sh` |
| Camera-image perturbation tests A to F | `datagen/eval_perturbed.py`, `datagen/eval_perturbed_run.sh` |
| TA-like test: extra objects, light, camera pose in the simulator (levels in `datagen/ta_noise.py`) | `tools/ta_like.py` |
| Scene-layout test: basket and block positions outside the training range, block size | `tools/scene_ood.py` |
| Failure classes of a policy | `datagen/diagnose_policy.py` |
| Check of a checkpoint folder against the submission limits | `datagen/check_submission.py` |

Do not use a generation seed for evaluation. `data_recipes/README.md` lists the generation seeds.
Seed 9001 is the held-out seed. We used it one time only, on the stage-1 checkpoint (500 of 500). Do not use it again.

## 4. Model

All our classes in `model.py` have the same network. They differ only in training.

- **Vision:** one ResNet18 for each camera (front, wrist), trained from scratch, full resolution 240×320. Each feature map becomes 8×10 = 80 tokens.
- **Language:** the instruction text only. The model does not get the task number.
- **Fusion:** a transformer encoder (4 layers) and decoder (2 layers), `d_model` 256, 8 heads. The decoder gives a chunk of 50 actions.
- **Inference:** the policy executes 20 of the 50 actions, then it predicts a new chunk.

| Class | Training |
|---|---|
| `act_plus_d256_cos` | Cosine decay of the learning rate (1e-4 to 5e-6, no warm-up). |
| `act_plus_d256_cos_rob` | + image augmentation: hue ±0.1 rad, saturation ±40 %, RGB gain ±12 %, brightness and contrast ±15 %, blur, noise, random erasing, rotation ±3°, scale ±6 %, shift ±8 pixels. |
| `act_plus_d256_cos_rob2` | The same augmentation with wider colour ranges: hue ±0.2 rad, saturation ±50 %, RGB gain ±20 %, brightness and contrast ±40 %. **This is the class of stage 1.** |
| `act_plus_d256_cos_rob15` | Colour ranges between `rob` and `rob2`. |
| `act_plus_d256_cos_rob3`, `act_plus_d256_cos_rob3g` | `rob2` + pasted distractor shapes; `rob3g` adds a small projective warp of the front image. **`rob3g` is the class of stage 2.** |
| `act_plus_d256_cos_rob2s`, `act_plus_d256_cos_rob3s` | `rob2` or `rob3` + joint-state augmentation: an offset of ±0.03 rad on each joint reading and small noise. It removes the joint-offset weakness, but the official score is lower (`RESULTS.md`). Not used. |

`model.py` holds more classes from earlier experiments (wider network, FiLM, 15×20 token grid, DINOv2 encoder, ImageNet weights). `RESULTS.md` says which of them gave no gain.

## 5. Data

A scripted IK expert of our own made all 5,889 episodes in the project simulator. The TA demonstrations are not in the training views. Stage 1 uses the first three rows (3,289 episodes). Stage 2 uses all rows.

| Part | Episodes | Purpose |
|---|---|---|
| Full demonstrations | 2,100 | 200 per task; 300 for task 9. Task 4 and task 9 use changed expert rules (grasp yaw from the block pose; a turn before the stack). |
| Near-block scenes | 570 | Scenes where the two blocks are less than 11 cm (270) or 9 cm (300) apart. The policy failed most in these scenes. |
| Recovery segments | 619 | DAgger style: a trained policy rolls out; when it misses a grasp or stalls, the expert takes over. The file holds the expert part only. |
| Wide-layout demonstrations (`v5_wide`) | 600 | The basket position and the block positions have a wider range than the official reset. The stage-1 policy failed when the basket was not at its usual position. |
| Randomized-scene demonstrations (`v6_dr`, `v7_dr`) | 2,000 | Each episode has a random scene: 0 to 4 extra objects (some next to a block), light level, direction and colour, camera pose, floor shade. Half of the episodes use the wide layout. Made after the TA notice of 2026-12-10. |

`data_recipes/README.md` describes each batch, its generation seeds and the file numbers.

## 6. What we learned

1. **The training seed changes the score more than most design choices.** Compare recipes by several seeds and by 6,000 episodes, not by one run.
2. **Cosine decay of the learning rate** gave the largest gain of one training change (1,973 to 1,990 of 2,000).
3. **Look at each failure.** 7.0 % of the episodes failed when the blocks were 7 to 9 cm apart and the other block was at the side of the grasp; 0.3 % failed elsewhere. Data for this case removed most of these failures.
4. **Without image augmentation the policy fails when the image changes** (0 of 500 under a colour or light change). The augmentation costs almost nothing on the sim score.
5. **Wider colour ranges are necessary for strong changes.** `rob` falls to 421–474 of 500 at brightness ×0.5 with a hue change; `rob2` stays at 493 or more.
6. **Action chunks without temporal ensembling work**: 20 executed steps per chunk gave the best score in our sweep, and inference runs at one twentieth of the steps.
7. More epochs, a wider network, ImageNet weights and a DINOv2 encoder gave no gain for this data.
8. **Image augmentation does not replace scene variation in the data.** Pasted 2D shapes helped little against 3D objects next to a block (83.5 % and 91 %, against 81 % without them). Demonstrations in randomized scenes helped much (97 to 99.5 % for the final model), also for object shapes that are not in the training data.
9. **A short fine-tuning is sufficient.** Four epochs from the stage-1 weights give the gain, with no loss on the official score. Six epochs or a third stage give no more.
10. **Test with seeds that did not select the model.** We compared the models on one seed of the TA-like test and then confirmed the order on two new seeds.

## 7. Limits

- All results are simulation results.
- The TA-like test is our own guess of the announced evaluation environment. The real environment can have other changes.
- The final model fails when the joint readings have an offset: 60 of 200 at ±0.02 rad on the test bench of S11. Long action delays are weak too (103 of 200 at 12 steps).
- Lowest condition on the teammate's 23-condition test bench: arm servo gain ×0.7 (96.5 %). All other conditions are at 99.5 % or more.
- After a short fine-tuning in a changed domain (10 demonstrations per task), the final model has 161 and 167 of 200 in two runs. The stage-1 model has 175 to 180. Without fine-tuning the final model is better (63 of 200 against 3 of 100).
- We selected the model with the 20 official seeds and with the TA-like test. These scores are optimistic.
