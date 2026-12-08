# Piper pick-and-place, Team 6: ACT with cosine decay and robustness augmentation

This repository holds the code, the data recipes and the results of one of the model lines of Team 6 for the Robot Learning final project.
The task is language-conditioned pick-and-place with a simulated Agilex Piper arm in MuJoCo (10 tasks).

Status: 2026-12-08 02:34 KST. The numbers of all runs are in [`RESULTS.md`](RESULTS.md).

## 요약 (팀원용)

- **모델**: ACT 변형 `act_plus_d256_cos_rob2`. ResNet18 두 개를 처음부터 학습, 30.03M 파라미터, 체크포인트 약 120 MB.
- **점수**: 공식 평가 스크립트로 12개 시드(6,000회) 중 5,991회 성공 (99.85 %). 현재 후보는 학습 시드 4입니다.
- **견고성**: 카메라 이미지 교란 6종에서 3,000회 중 2,995회 성공. 다른 팀원의 강건성 도구(23개 조건)에서는 98.3 %.
- **약점**: 테이블 위 방해 물체(91.5 %)와 정면 카메라 5 cm 이동(84.5 %).
- **보류 시드 9001**: 최종 체크포인트로 한 번만 평가했고 500회 모두 성공했습니다.
- **S11과의 교차 평가**: 공식 평가에서는 동률입니다 (S11의 시드 7개에서 우리 3,495 / 3,500, S11 3,494). S11의 59개 조건 강건성 도구에서는 우리 90.6 %, S11 97.5 %입니다.
- **새로 확인한 약점**: 관절 값에 ±0.02 rad 오차를 넣으면 우리 모델은 200회 중 82회만 성공합니다 (S11 200회). 같은 증강을 넣은 변형 `rob2s`를 학습 중입니다.
- **g_tr9와의 교차 평가**: g_tr9의 평가 시드 4개에서 우리 1,996 / 2,000 (g_tr9 1,967), g_tr9의 이미지 교란 검사에서 우리 1,796 / 1,800 (g_tr9 1,752), 우리 시드 12개에서 우리 5,991 / 6,000 (g_tr9 5,882).
- **팀원 강건성 도구(23개 조건)**: 우리 98.3 %, S11 94.0 %. S11은 옆 조명(62.5 %)과 카메라 화각 변경(39.0 %)에 약합니다.
- **fine-tuning 수정 패치 (g_tr9, S11)**: 두 모델은 제출 체크포인트에서 이어서 학습하면 ImageNet 가중치가 다시 올라갑니다. 추론에는 영향이 없습니다. 패치와 설명은 `finetune_fix/README.md`에 있습니다.
- **어디를 보면 되나**: 결과는 `RESULTS.md`, 재현 방법은 아래 3장, 데이터 설명은 `data_recipes/README.md`.

## 1. At a glance

| Item | Value |
|---|---|
| Official evaluation, 12 seeds × 10 tasks × 50 episodes | **5,991 of 6,000 (99.85 %)**, training seed 4 |
| The same recipe, 10 training seeds with all 12 evaluation seeds | 5,958 to 5,991 (99.3 % to 99.85 %) |
| Camera-image perturbation tests A to F, 500 episodes each | 2,995 of 3,000 |
| A teammate's robustness test bench, 23 simulator conditions | 4,522 of 4,600 (98.3 %) |
| Parameters | 30.03M (limit 50M) |
| Checkpoint | about 120 MB (limit 250 MB), safetensors + JSON |
| Inference | one forward pass per 20 control steps (`replan_every` 20); mean 1.2 ms per control step, maximum 19 ms (RTX 3090) |
| Training | 1 GPU, 27 epochs, batch 32; about 9 hours on one RTX 6000 Ada |
| Pretrained weights, external data | none |
| Held-out seed 9001, one run on the final checkpoint | 500 of 500 |

Conditions of all numbers: the unmodified `evaluate_multitask.py` and the default `ModelPolicy`, `replan_every` 20, no gripper snap.

### The other model lines of the team

| | This line (seed 4) | Team model S11 (branch `team06-final-s11` of the team fork) |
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
| `tools/` | `make_submission.py`: builds the submission folder from one checkpoint. |
| `reports/` | Result reports of the runs, one folder per training server. |
| `RESULTS.md` | The summary of the results. |

Not in this repository:

- Checkpoints, training data and image caches. They are too large for git.
- The generated training data is in the private Hugging Face dataset of the team: `RL-Actuators-Team6/piper-data-extra`, folder `piper_gen_team/` (3,289 episodes, 38.5 GiB).
- Ask the owner of this repository for a checkpoint.

Names and paths:

- The training servers have the neutral names `serverA` to `serverF`. A run name that ends in `_serverB`, `_serverC` or `_serverF` is a run on that server.
- The scripts in `datagen/` are copies of the scripts that we use. Their paths are placeholders that start with `/path/to/`. Replace them with your own paths before you start a script.
- The scripts in `datagen/archive/` call other scripts by their old location in `datagen/`. Move a script back before you start it.

## 3. How to reproduce the final recipe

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

**Caution: one training seed is not a result.** The same recipe gives 1,974 to 1,998 of 2,000 on the selection seeds for 12 training seeds.
Train several seeds and compare the sum over the three seed sets of `RESULTS.md`.

### Evaluation scripts

| Purpose | Script |
|---|---|
| Official score without the gripper snap, four seeds, replan 10 and 20, failure classes | `datagen/eval_sel.sh` |
| Official script at one replan value | `datagen/eval_replan_official.sh` |
| Camera-image perturbation tests A to F | `datagen/eval_perturbed.py`, `datagen/eval_perturbed_run.sh` |
| Failure classes of a policy | `datagen/diagnose_policy.py` |
| Check of a checkpoint folder against the submission limits | `datagen/check_submission.py` |

Do not use a generation seed for evaluation. `data_recipes/README.md` lists the generation seeds.
Seed 9001 is the held-out seed. We used it one time only, on the final checkpoint (500 of 500).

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
| `act_plus_d256_cos_rob2` | The same augmentation with wider colour ranges: hue ±0.2 rad, saturation ±50 %, RGB gain ±20 %, brightness and contrast ±40 %. **This is the class of the final recipe.** |
| `act_plus_d256_cos_rob15` | Colour ranges between `rob` and `rob2`. |
| `act_plus_d256_cos_rob3`, `act_plus_d256_cos_rob3g` | `rob2` + pasted distractor shapes; `rob3g` adds a small projective warp of the front image. In training since 2026-12-07; no result yet. |
| `act_plus_d256_cos_rob2s`, `act_plus_d256_cos_rob3s` | `rob2` or `rob3` + joint-state augmentation: an offset of ±0.03 rad on each joint reading and small noise. In training since 2026-12-08; no result yet. |

`model.py` holds more classes from earlier experiments (wider network, FiLM, 15×20 token grid, DINOv2 encoder, ImageNet weights). `RESULTS.md` says which of them gave no gain.

## 5. Data

A scripted IK expert of our own made all 3,289 episodes in the project simulator. The TA demonstrations are not in the training view.

| Part | Episodes | Purpose |
|---|---|---|
| Full demonstrations | 2,100 | 200 per task; 300 for task 9. Task 4 and task 9 use changed expert rules (grasp yaw from the block pose; a turn before the stack). |
| Near-block scenes | 570 | Scenes where the two blocks are less than 11 cm (270) or 9 cm (300) apart. The policy failed most in these scenes. |
| Recovery segments | 619 | DAgger style: a trained policy rolls out; when it misses a grasp or stalls, the expert takes over. The file holds the expert part only. |

`data_recipes/README.md` describes each batch, its generation seeds and the file numbers.

## 6. What we learned

1. **The training seed changes the score more than most design choices.** Compare recipes by several seeds and by 6,000 episodes, not by one run.
2. **Cosine decay of the learning rate** gave the largest gain of one training change (1,973 to 1,990 of 2,000).
3. **Look at each failure.** 7.0 % of the episodes failed when the blocks were 7 to 9 cm apart and the other block was at the side of the grasp; 0.3 % failed elsewhere. Data for this case removed most of these failures.
4. **Without image augmentation the policy fails when the image changes** (0 of 500 under a colour or light change). The augmentation costs almost nothing on the sim score.
5. **Wider colour ranges are necessary for strong changes.** `rob` falls to 421–474 of 500 at brightness ×0.5 with a hue change; `rob2` stays at 493 or more.
6. **Action chunks without temporal ensembling work**: 20 executed steps per chunk gave the best score in our sweep, and inference runs at one twentieth of the steps.
7. More epochs, a wider network, ImageNet weights and a DINOv2 encoder gave no gain for this data.

## 7. Limits

- All results are simulation results.
- Weak conditions of the candidate on the teammate's test bench: 3 unknown objects on the table (91.5 %), front camera moved by 5 cm (84.5 %), arm servo gain ×0.7 (96.0 %).
- The candidate fails when the joint readings have an offset: 82 of 200 at ±0.02 rad on the test bench of S11.
- The scores on the selection seeds are optimistic, because we selected with them. Sets B and C came later. Seed 9001 was not part of the selection.
