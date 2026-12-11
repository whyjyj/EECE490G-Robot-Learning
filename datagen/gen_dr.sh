#!/bin/bash
# Randomized-scene demonstrations for the TA notice of 2026-12-10 ("evaluation environment with added noise").
# The scripted expert makes each episode in a scene that ta_noise.py changes at the reset:
# extra objects on the table (free bodies, some next to a block), light level / direction / colour,
# front camera pose and field of view, wrist camera pose, floor shade. Tasks, objects and success criteria are unchanged.
#   batch v6_dr: 800 episodes, level ta_train,  seeds 7301-7304 (official layout) and 7305-7308 (wide layout)
#   batch v7_dr: 1,200 episodes, level ta_train2, seeds 7401-7406 (official layout) and 7407-7412 (wide layout)
# Wide layout = basket position jitter 0.10 m and block y range +-0.31 m (as batch v5_wide).
# Usage: gen_dr.sh <output root> [<python>]      Run it in datagen/ on a machine with one GPU (EGL).
O=${1:?output root}; PY=${2:-python}
mkdir -p $O/logs
gen() {  # <name> <level> <seeds> <expert kwargs> <tasks...>; env GEN_ES = --env-set value or empty
  local name=$1 level=$2 seeds=$3 kw=$4; shift 4
  local es=(); [ -n "$GEN_ES" ] && es=(--env-set "$GEN_ES")
  [ -e $O/$name/meta.json ] && { echo "gen $name exists"; return; }
  MUJOCO_GL=egl $PY gen_data.py --out $O/$name --seeds $seeds --tasks "$@" --per-seed 10 --max-attempts 80 \
      --procs 6 --gpus 0 --tag $name --expert-kwargs "$kw" --dr $level "${es[@]}" > $O/logs/gen_$name.log 2>&1
  echo "gen $name rc=$? $(tail -n 1 $O/logs/gen_$name.log | cut -c1-160)"
}
WIDE='{"BASKET_JITTER": 0.10, "OPEN_Y_RANGE": [-0.31, 0.31]}'; WIDE9='{"OPEN_Y_RANGE": [-0.31, 0.31]}'
for B in "v6_dr ta_train 7301:7302:7303:7304 7305:7306:7307:7308" "v7_dr ta_train2 7401:7402:7403:7404:7405:7406 7407:7408:7409:7410:7411:7412"; do
  set -- $B; V=$1; L=$2; SN=${3//:/ }; SW=${4//:/ }
  GEN_ES='';     gen ${V}_n    $L "$SN" '{"rot_weight": 0.03}' 0 1 2 3 5 6 7 8
  GEN_ES='';     gen ${V}_n_t4 $L "$SN" '{"rot_weight": 0.03, "yaw_rule": "pose"}' 4
  GEN_ES='';     gen ${V}_n_t9 $L "$SN" '{"rot_weight": 0.03, "stack_turn": true}' 9
  GEN_ES=$WIDE;  gen ${V}_w    $L "$SW" '{"rot_weight": 0.03}' 0 1 2 3 5 6 7 8
  GEN_ES=$WIDE;  gen ${V}_w_t4 $L "$SW" '{"rot_weight": 0.03, "yaw_rule": "pose"}' 4
  GEN_ES=$WIDE9; gen ${V}_w_t9 $L "$SW" '{"rot_weight": 0.03, "stack_turn": true}' 9
done
