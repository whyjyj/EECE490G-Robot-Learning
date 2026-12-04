# SPEC

Input/output specification and evaluation protocol for the Piper pick-and-place multi-task challenge (10 language instructions). If your model follows the spec below, it can be evaluated directly with `evaluate_multitask.py`.

## 1. Task Overview

An Agilex Piper 6-axis robot arm with a gripper, in a MuJoCo simulation, moves or stacks red/yellow 5cm cubes on a table into a basket (26x17x8cm) or onto a green plate (15cm), following the given instruction. The positions and rotations of the objects are randomized every episode, so the model must actually find them in the images. The control rate is 20Hz (`env.CONTROL_HZ`).

### The 10 tasks (`tasks.TASKS` - re-exported as-is by `env.TASKS`)

```
0: put the red block in the basket
1: put the yellow block on the plate
2: put the red block on the plate next to the basket
3: put the yellow block in the basket next to the plate
4: put the red block in the basket and the yellow block on the plate
5: pick up the block on the plate and put it in the basket
6: pick up the block that is not on the plate and put it in the basket
7: pick up the block in the basket and put it on the plate
8: pick up the block that is not in the basket and put it on the plate
9: stack the red block on the yellow block
```

## 2. Observation Spec

The `obs` passed to `Policy.act(obs)`:

```
obs = {
    "front": (240, 320, 3) uint8 RGB,   # front camera
    "wrist": (240, 320, 3) uint8 RGB,   # wrist camera (mounted on link6)
    "state": (7,)          float32,     # current joint1~6 angles (rad) + gripper (0~1)
    "instruction": str,                 # one of the 10 sentences in env.TASKS
}
```

- For the gripper value in `state`: 0 = fully closed, 1 = fully open.
- **No task_id/task number is included anywhere in `obs`.** The model must actually read the instruction string to tell the tasks apart. Using task_id as an input (it is present in the data files) would make it impossible to evaluate language understanding, so it must not be used (see `text_utils.py` and the InstructionEncoder in `model.ACT`).

## 3. Action Spec

```
  action: (7,) float32
  action[0:6]  target angles for joint1~6 (rad)
  action[6]    gripper command (0 = close, 1 = open)
```

Even if values fall out of range, the harness clips each joint to its actuator `ctrlrange` and the gripper to `[0, 1]`.

## 4. Model / Policy Interface

In the typical case, you do not need to write a `Policy` yourself. Register a model that inherits from `BaseModel` in `model.py` (`compute_loss`/`predict`; see the spec in the docstring at the top of model.py) and train it with `train.py --model <name>`; `policy.ModelPolicy` then restores the model from the checkpoint and evaluates it.

Registering a new model is optional - it is also a valid approach to use the provided model (`act`) as-is and train after directly editing the hyperparameters of `ACT.__init__` (`d_model`/`kl_weight`, etc.) in the `model.py` code. `model.py` is part of the submission package, so editing it directly is expected anyway. The values actually applied (including defaults) are automatically recorded in the checkpoint's `config.json`, so the evaluator does not need to know them separately.

Only models that don't fit this framework need to subclass `policy.Policy` directly and implement `act()` (and `reset()` if needed). The constructor arguments are free to define, and the `--ckpt-dir` path is passed through as the `ckpt_dir=` kwarg. Specify it with `--policy module:ClassName`.

```python
class Policy(abc.ABC):
    def reset(self):
        """Called once at the start of an episode. Initialize any internal state here."""

    @abc.abstractmethod
    def act(self, obs: dict) -> np.ndarray:
        """obs -> (7,) float32 action. See Sections 2 and 3 above."""
```

## 5. Data Format

For each task, only the first 50 (`episode_0000` ~ `0049`) of the 200 expert (IK script) demonstrations are provided.

`piper_data/taskXX/episode_NNNN.npz` (T = number of steps in the episode, which differs per episode):

```
front        (T, 240, 320, 3) uint8    front camera
wrist        (T, 240, 320, 3) uint8    wrist camera
state        (T, 7)           float32  joint1~6 (rad) + gripper (0 = closed, 1 = open)
action       (T, 7)           float32  target joint1~6 (rad) + gripper command (0~1)
instruction  str                       one of the 10 sentences above
task_id      int                       0~9 (metadata only; do not use as a model input)
```

## 6. Success Criteria (`env.task_success`)

Judgment logic (the gripper must be open in all cases):

1. Basket: the block's (x, y) is within the inner range of the basket **"as it is now"** (the actual qpos at that moment, not at reset time) + height `-0.02 < z < 0.05`.
2. Plate: the block's center is within the plate's **"current"** radius (`PLATE_D/2`) minus 1.5cm + height `-0.02 < z < 0.05`.
3. Stacking (task 9): the red cube's center is directly above the yellow cube **"as it is now"** (horizontal distance < `2*CUBE_HALF` = one cube side, height difference < 1.5cm, measured relative to the yellow cube's current height) - it does not have to be stacked perfectly centered; merely resting on it with an overlap is accepted.

## 7. Checkpoint Format (saved by `artifacts.py` and `train.py`)

The checkpoint used for evaluation is a single **folder**:

```
<out_dir>/
├── weights.safetensors   # only the tensors of the model's state_dict
├── config.json           # model_name/chunk_size/model_kwargs (plain JSON)
├── normalization.npz     # state/action mean and standard deviation (loadable with allow_pickle=False)
└── vocab.json            # tokenizer word2idx/max_len (plain JSON)
```

`policy.ModelPolicy(ckpt_dir, ...)` reconstructs the model from this folder alone via `artifacts.load_artifacts()`. **At evaluation time, `vocab`/`max_len` are not rebuilt from `tasks.TASKS`; the values saved in this folder are used as-is** (so even if `tasks.py` changes later, the inference results of an already-trained checkpoint stay the same).

## 8. Evaluation Protocol (`evaluate_multitask.py`)

```
python evaluate_multitask.py --ckpt-dir checkpoint/act
```

- A single checkpoint directory is used to evaluate all 10 tasks.
- Evaluation conditions (the defaults are themselves the standard conditions): `--episodes 50` (attempts per task), `--max-steps 500`, and `--stable-steps 5` (the number of consecutive steps for which the success criteria must hold) are fixed values. **The TA will specify `--seed` arbitrarily at evaluation time.**
- Prints the per-task success rate with its 95% Wilson confidence interval, and finally the average over the 10 tasks.
- `--n-videos N` saves videos (front/wrist side by side) of the first N episodes of each task (default 0 = don't save). Exactly the first N are kept in order, regardless of success or failure.
- `--episodes`/`--max-steps`/`--stable-steps`/`--n-videos` have positivity checks (0 or more / 1 or more), and if `--stable-steps` is greater than `--max-steps` (in which case no episode could ever succeed), an error is raised immediately.
- If `policy.act()` throws an exception, or returns something that is not `(7,)` or contains non-finite values (NaN/Inf), that episode stops immediately with an exception.

## 9. Submission Package

Each team submits a single team folder (zip) containing the items below. The folder name is the team ID.

```
team01/
├── manifest.json
├── model.py                 # BaseModel,
│                             # add only your team's model at the "add new models here" spot at the bottom
├── checkpoint/               # the folder produced by artifacts.save_artifacts(), as is
│   ├── weights.safetensors
│   ├── config.json            # model_name must match the class name registered in model.py
│   ├── normalization.npz
│   └── vocab.json
├── custom_policy.py           # (optional) submit only for models that can't work with ModelPolicy - the file
│                             # name must differ from policy.py, since a name clash would conflict with the harness's own module
├── requirements-extra.txt    # only additionally approved packages (empty file if none)
└── report.pdf
```

- **`policy.py`/`train.py` are not part of the submission.** These two are a common, fixed pipeline that students do not modify (§4, README "Adding your own model"), so there is no reason for each team to hand in its own copy. To reproduce training with `train.py`, we plan to use `train_seed`/`train_hours` from `manifest.json`.
- **Teams on the standard path (only adding a model class to `model.py`) do not need `custom_policy.py` at all** - the default `policy.ModelPolicy` reconstructs the model from `checkpoint/` alone. Only teams whose model architecture goes beyond the chunk-prediction framework submit a separate file that subclasses `Policy`.
- `manifest.json` fields:

  | Key | Content | Example |
  |---|---|---|
  | `team_id` | Same as the team folder name | `"team01"` |
  | `entrypoint` | Policy class path. Omit on the standard path (default `"policy:ModelPolicy"`); when submitting a custom policy, point to that module | `"custom_policy:MyPolicy"` |
  | `api_version` | Spec version | `"1"` |
  | `algorithm` | Method used | `"ACT"` |
  | `pretrained_or_external_data` | Whether pretrained weights or external data were used, and their source | `false` |
  | `num_parameters` | Total number of parameters (including frozen weights) | `28000000` |
  | `train_seed` | Training seed | `0` |
  | `train_hours` | Training time (hours) | `6.5` |

Grading is done by the TA evaluating all teams in the same evaluation environment with a seed chosen by the TA.
