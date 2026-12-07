# Piper pick-and-place: team repository (Team 6)

This repository holds the code, the data recipes and the results of our work on the course final project.
The task is language-conditioned pick-and-place with a simulated Agilex Piper arm in MuJoCo (10 tasks).

Status: 2026-12-07. `RESULTS.md` gives the numbers.

## Layout

| Path | Content |
|---|---|
| `RL_project/` | Course code. Only `model.py` is ours. The other files are the fixed TA files. |
| `datagen/` | Scripts for data generation, training and evaluation. Read `datagen/README.md` first. |
| `datagen/archive/` | Records of single experiments and old launchers. They are not necessary for new work. |
| `data_recipes/` | The recipe lists (`views/`), `make_view.py` and the description of the generated data. |
| `tools/` | `make_submission.py`: builds the submission folder from one checkpoint. |
| `reports/` | Result reports of the runs, one folder per training server. |
| `RESULTS.md` | The summary of the results. |

## What is not here

- Checkpoints, training data and image caches. They are too large for git.
- The generated training data is in the private Hugging Face dataset of the team, in the folder `piper_gen_team/` (3,289 episodes).
- Ask the owner of this repository for a checkpoint.

## Names and paths

- The training servers have the neutral names `serverA` to `serverE`.
- A run name that ends in `_serverB` or `_serverC` is a run on that server.
- The scripts in `datagen/` are copies of the scripts that we use. Their paths are placeholders that start with `/path/to/`.
  Replace them with your own paths before you start a script.
- The scripts in `datagen/archive/` call other scripts by their old location in `datagen/`. Move a script back before you start it.

## Our model classes in `model.py`

All classes below have the same network: ACT with two ResNet18 encoders that train from scratch, full image resolution (240×320), `d_model` 256, 30.03M parameters, a checkpoint of about 120 MB.
They differ only in training.

| Class | Training |
|---|---|
| `act_plus_d256_cos` | Cosine decay of the learning rate (1e-4 to 5e-6, no warm-up). |
| `act_plus_d256_cos_rob` | + image augmentation: hue ±0.1 rad, saturation ±40 %, RGB gain ±12 %, brightness and contrast ±15 %, blur, noise, random erasing, rotation ±3°, scale ±6 %. |
| `act_plus_d256_cos_rob2` | The same augmentation with wider colour ranges: hue ±0.2 rad, saturation ±50 %, RGB gain ±20 %, brightness and contrast ±40 %. **This is the class of the final recipe.** |
| `act_plus_d256_cos_rob15` | Colour ranges between `rob` and `rob2`. |
| `act_plus_d256_cos_rob3`, `act_plus_d256_cos_rob3g` | `rob2` + pasted distractor shapes; `rob3g` adds a small projective warp of the front image. In training since 2026-12-07; no result yet. |

`model.py` holds more classes from earlier experiments (wider network, FiLM, 15×20 token grid, DINOv2 encoder, ImageNet weights). `RESULTS.md` says which of them gave no gain.

## How to train the final recipe

1. Download `piper_gen_team/` from the Hugging Face dataset. `data_recipes/README.md` gives the command and the disk space.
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
4. Evaluate with the official `evaluate_multitask.py`.
   Set `replan_every` to 20 and `grip_snap` to false in `config.json` of the checkpoint before the evaluation.
   `tools/make_submission.py` sets the two values when it builds the submission folder.

**Caution: one training seed is not a result.** The same recipe gives 1,974 to 1,998 of 2,000 on the selection seeds for 10 training seeds.
Train several seeds and compare the sum over the three seed sets of `RESULTS.md`.

## How to evaluate

| Purpose | Script |
|---|---|
| Official score without the gripper snap, four seeds, replan 10 and 20, failure classes | `datagen/eval_sel.sh` |
| Official script at one replan value | `datagen/eval_replan_official.sh` |
| Camera-image perturbation tests A to F | `datagen/eval_perturbed.py`, `datagen/eval_perturbed_run.sh` |
| Failure classes of a policy | `datagen/diagnose_policy.py` |
| Check of a checkpoint folder against the submission limits | `datagen/check_submission.py` |

Do not use a generation seed for evaluation. `data_recipes/README.md` lists the generation seeds.
Seed 9001 is the held-out seed. We use it one time only, on the final checkpoint.
