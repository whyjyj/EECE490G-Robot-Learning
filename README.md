# Piper pick-and-place: team repository (Team 6)

This repository holds the code, the data recipes and the results of our work on the course final project.
The task is language-conditioned pick-and-place with a simulated Agilex Piper arm in MuJoCo (10 tasks).

## Layout

| Path | Content |
|---|---|
| `RL_project/` | Course code. Only `model.py` is ours. The other files are the fixed TA files. |
| `datagen/` | Scripts for data generation, training and evaluation. Read `datagen/README.md` first. |
| `data_recipes/` | The recipe lists (`views/`), `make_view.py` and the description of the generated data. |
| `reports/` | Result reports of the runs, one folder per training server. |
| `RESULTS.md` | The summary of the results. |

## What is not here

- Checkpoints, training data and image caches. They are too large for git.
- The generated training data is in the private Hugging Face dataset of the team, in the folder `piper_gen_team/`.
- Ask the owner of this repository for a checkpoint.

## Names and paths

- The training servers have the neutral names `serverA` to `serverE`.
- A run name that ends in `_serverB` or `_serverC` is a run on that server.
- The scripts in `datagen/` are copies of the scripts that we use. Their paths are placeholders that start with `/path/to/`.
  Replace them with your own paths before you start a script.

## How to train the leading recipe

1. Download `piper_gen_team/` from the Hugging Face dataset. `data_recipes/README.md` gives the command and the disk space.
2. Build the view: `python make_view.py views/near_rec5_rec6t9.txt OUT_DIR`.
3. Train with the fixed `train.py`:

   ```bash
   ACT_SCHED_STEPS=443664 python train.py --model act_plus_d256_cos --data OUT_DIR --out checkpoint/NAME --epochs 27
   ```

   `ACT_SCHED_STEPS` is the number of optimizer steps of the full training (27 epochs of 16,432 steps for this view).
   `datagen/run_train_eval4.sh` shows the full command line that we use, with the evaluations.
4. Evaluate with the official `evaluate_multitask.py`. Set `replan_every` to 20 and `grip_snap` to false in `config.json` of the checkpoint.
