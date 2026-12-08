# Fine-tuning fix for the team models g_tr9 and S11

## 요약 (팀원용)

- **문제**: g_tr9와 S11은 학습을 시작할 때 ImageNet 가중치를 CNN에 다시 올립니다. 제출한 체크포인트에서 이어서 학습(fine-tuning)하면 학습된 CNN이 ImageNet 값으로 덮입니다.
- **영향**: 평가(추론)는 문제없습니다. 실제 로봇 단계에서 TA가 제출 체크포인트를 fine-tuning하는 경우에만 문제가 됩니다.
- **수정**: `model.py`에 `load_state_dict` 메서드를 더합니다 (g_tr9는 7줄씩 두 곳, S11은 한 곳과 `configure_optimizer` 몇 줄). 체크포인트와 재학습은 필요 없습니다.
- **확인**: 수정 전후의 `predict` 출력이 같습니다 (최대 차이 0.0). fine-tuning 리허설에서 g_tr9는 200회 중 49회에서 152회로 올랐습니다.
- **적용**: 아래 "How to apply"의 명령 한 줄입니다. 적용 여부는 각 모델 담당자가 정합니다.

## The problem

Both models use ResNet18 backbones with ImageNet weights. The checkpoint holds the trained backbones, so inference is correct.
The models load the ImageNet weights at the start of training:

- g_tr9 (`act_g3`): `compute_loss()` loads them when `pretrained` is true and the flag `_pretrained_loaded` is false. The flag is not saved, so it is false after each start.
- S11 (`act_plus_rob62k`): `configure_optimizer()` loads them, then loads the parent checkpoint that `init_from` names (`checkpoint/s9_mix10_ft`). That folder is not in the submission, so training stops with `FileNotFoundError`.

If a person builds the model, loads the submitted checkpoint and continues training, the trained backbones are lost (g_tr9) or training does not start (S11).
This is the procedure that we expect in the real-robot stage: the TA fine-tunes the submitted checkpoint on real demonstrations.

## The fix

- `gtr9_model.py.diff`: a `load_state_dict` override sets `_pretrained_loaded = True` in the two classes that have the reload. Weights that come from a checkpoint stay.
- `s11_model.py.diff`: a `load_state_dict` override sets a flag. `configure_optimizer()` then loads neither the ImageNet weights nor the `init_from` folder. The environment variable `ACT_INIT_FROM=<checkpoint folder>` is a second way to name the start checkpoint; it works with the unchanged `train.py`.

A model that is built from scratch still loads the ImageNet weights. Normal training does not change.
The checkpoint files do not change. No retraining is necessary.

## How to apply

Run one command in the folder that holds the `model.py` of the model:

```
patch model.py < gtr9_model.py.diff      # g_tr9
patch model.py < s11_model.py.diff       # S11
```

We made the diffs against the `model.py` files that we downloaded from the two team repositories.
If `patch` rejects a hunk, the file changed after our download. The change is small, so apply it by hand.

## Checks that we made

CPU test with the two submitted checkpoints:

| Check | g_tr9, before | g_tr9, fixed | S11, before | S11, fixed |
|---|---|---|---|---|
| Tensors that differ from the checkpoint after the start of training | 40 | 0 | `FileNotFoundError` | 0 |
| `predict` output, fixed code against old code (max abs difference) | – | 0.0 | – | 0.0 |
| A new model still loads ImageNet weights | – | yes | – | yes |

Fine-tuning rehearsal in simulation. Two pseudo-real domains (R2, R3) change the camera pose, the field of view, the colours and the joint offsets.
Each run fine-tunes the submitted checkpoint on 10 demonstrations per task for 20 epochs with learning rate 1e-5.
The table shows successes in the new domain (of 200) / in the nominal scene (of 100).

| Model | R2 | R3 |
|---|---|---|
| g_tr9, original code (ImageNet reload) | 49 / 19 | – |
| g_tr9, fixed code | 152 / 85 | 159 / 82 |
| S11, original code | does not start | does not start |
| S11, fixed code | 125 / 50 | 162 / 44 |
| Our model (`act_plus_d256_cos_rob2`, seed 4), for comparison | 180 / 81 | 175 / 54 |
| Training from scratch on the 100 demonstrations | 22 / 1 | 13 / 0 |

Each cell is one run, so differences of about 10 episodes are not significant.
