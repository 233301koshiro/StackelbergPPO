#!/bin/bash
# 系譜 9-380 の読み 90（2026-12-25 に登録、ユーザー「できたと言えることは多い方がいいから2がいいな」）: こぼさずに運ぶを 2 段で学ぶ。
#   1 段目: 傾きの制約なし（読み 74 と同じ報酬）で 300 epoch。2 段目: 1 段目の best から、傾きの制約（30°・報酬の版 2 と同じ埋め方）を足して 100 epoch。
#   補正なし・補正あり × seed 0・1 の 4 組・8 本。4 組とも報酬・学習量は同じ。合否は 2 段目の best だけで judge_tilt_carry.py。
#   2 段目は +resume_reset_best=1（制約なしの時の best の点を引き継がない）。Adam・収益の正規化・観測の正規化は checkpoint から続ける。
#   順番: 読み 89 の 2 本が起動を終えてから、2 本の枠が空いたら起動する。先のキューは止めない・書き換えない。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1225_tilt90.log
WAITQ=single_run/queue_1224_wall89.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
T90="reward_specs.tilt_max_deg=30;reward_specs.tilt_spill_fill=start;resume_reset_best=1"
SRC=e2e_a1v_armA90_p15_fl_vp_nxag_zds
B1=e2e_a1v_armA90_p15_fl; B2=e2e_a1v_armA90_p15_tilt30ft_fl
# RUN:SRC:FROM:SCALE:SEED:EPOCH:EXTRA（FROM は続きを学ぶ元の run。- なら最初から。EXTRA は + を除いた追加の指定を ; で区切る、無ければ -）
PLAN="${B1}_vp_nxag_fz:$SRC:-:0.0001:0:300:-
${B1}_vp_nxag_z:$SRC:-:1:0:300:-
${B2}_vp_nxag_fz:$SRC:${B1}_vp_nxag_fz:0.0001:0:100:$T90
${B2}_vp_nxag_z:$SRC:${B1}_vp_nxag_z:1:0:100:$T90
${B1}_s2_vp_nxag_fz:$SRC:-:0.0001:1:300:-
${B1}_s2_vp_nxag_z:$SRC:-:1:1:300:-
${B2}_s2_vp_nxag_fz:$SRC:${B1}_s2_vp_nxag_fz:0.0001:1:100:$T90
${B2}_s2_vp_nxag_z:$SRC:${B1}_s2_vp_nxag_z:1:1:100:$T90"
alive(){ ps -eo comm,args | awk '$1=="choreonoid"' | grep -qE "hydra\.run\.dir=single_run/$1( |\$)"; }
launch(){ local RUN=$1 SRC=$2 FROM=$3 SCALE=$4 SEED=$5 EP=$6 EXTRA=$7
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔⛔ 元 $SRC の overrides か launch_env が無い。止まる"; return 1; fi
  if [ "$FROM" != "-" ]; then
    log "$RUN: 1 段目 $FROM の完走を待つ"
    until grep -aq 'training done!' single_run/$FROM/log/log_train.txt 2>/dev/null; do
      if ! alive "$FROM"; then sleep 60; grep -aq 'training done!' single_run/$FROM/log/log_train.txt 2>/dev/null || { log "⛔⛔ 1 段目 $FROM が完走せずに止まっている。$RUN を飛ばす"; return 0; }; fi
      sleep 60; done
    [ -f "single_run/$FROM/models/best.p" ] || { log "⛔⛔ 1 段目 $FROM に best.p が無い。$RUN を飛ばす"; return 0; }
  fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS PID W XA p d
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml \
    | grep -v '^min_batch_size=\|^eval_batch_size=\|^+design_start_ctrl_std=\|^save_model_interval=' \
    | sed -E "s/^\+robot_param_scale=.*$/+robot_param_scale=$SCALE/; s/^max_epoch_num=.*$/max_epoch_num=$EP/; s/^seed=.*$/seed=$SEED/" | tr '\n' ' ')
  XA=""; [ "$EXTRA" != "-" ] && XA=$(echo "$EXTRA" | tr ';' '\n' | sed 's/^/+/' | tr '\n' ' ')
  [ "$FROM" != "-" ] && XA="$XA +restore_dir=single_run/$FROM epoch=best"
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS $XA hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  元 $SRC  続きの元 $FROM  robot_param_scale $SCALE  seed $SEED  epoch $EP  追加 $XA  env: $ENVS  args: $ARGS"; sleep 240
  W=/tmp/cnoid_worker_${PID}_0.log
  local X='^- +reward_specs.tilt_max_deg=\|^- +reward_specs.tilt_spill_fill=\|^- +reward_specs.virtual_obstacles=\|^- +reward_specs.obstacle_link_radius=\|^- +reward_specs.obstacle_sweep=\|^- +reward_specs.obstacle_penalty_scale=\|^- +reward_specs.obstacle_depth=\|^- +resume_reset_best=\|^- +restore_dir=\|^- epoch=\|^- +robot_param_scale=\|^- max_epoch_num=\|^- min_batch_size=\|^- eval_batch_size=\|^- +design_start_ctrl_std=\|^- save_model_interval=\|^- seed='
  d=$(diff <(grep -v "$X" single_run/$SRC/.hydra/overrides.yaml) <(grep -v "$X" single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は決めた行のほかは元（$SRC）と同じ" || log "⛔⛔ $RUN: overrides がほかでも元と違う（diff $d 行）"
  if [ "$FROM" != "-" ]; then
    p=$(grep -a 'loading model from checkpoint' single_run/$RUN/log/log_train.txt 2>/dev/null | tail -1)
    case "$p" in *"single_run/$FROM/models/best.p"*) log "✅ $RUN: 1 段目の best を読んだ";; *) log "⛔⛔ $RUN: 1 段目の best を読んだ行が無い: '$p'";; esac
    for p in 'best の報酬を引き継がない' '収益の正規化の統計を読んだ' 'オプティマイザの状態を読んだ'; do
      grep -aq "$p" single_run/$RUN/log/log_train.txt && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 「$p」の行が無い"; done
  fi
  grep -q "^- seed=$SEED\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: seed=$SEED" || log "⛔⛔ $RUN: seed が $SEED でない"
  grep -q "^- max_epoch_num=$EP\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=$EP" || log "⛔⛔ $RUN: max_epoch_num が $EP でない"
  grep -q '^- min_batch_size=\|^- eval_batch_size=' single_run/$RUN/.hydra/overrides.yaml && log "⛔⛔ $RUN: 試運転のバッチの指定が残っている" || log "✅ $RUN: バッチは既定（50000・10000）"
  grep -aq '形の学習を待つ' single_run/$RUN/log/log_train.txt && log "⛔⛔ $RUN: 待たせない run なのに形の学習を待っている" || log "✅ $RUN: 形の学習を待たない"
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in *"= $SCALE"*) log "✅ $RUN: 学習が読んだ $p";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が $SCALE でない／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は元と同じ" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  python3 - "$RUN" "$FROM" <<'PY' && log "✅ $RUN: 傾きの制約が段のとおり（1 段目は無し、2 段目は 30°・start）" || log "⛔⛔ $RUN: 傾きの設定が期待と違う"
import sys, yaml
c = yaml.safe_load(open(f'single_run/{sys.argv[1]}/.hydra/config.yaml'))['reward_specs']
got = (c.get('tilt_max_deg'), c.get('tilt_spill_fill'), c.get('virtual_obstacles'))
print(got)
sys.exit(0 if got == ((None, None, None) if sys.argv[2] == '-' else (30, 'start', None)) else 1)
PY
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 系譜 9-380 の読み 90（こぼさずに運ぶ・制約なし 300 epoch → 制約つき 100 epoch）の 8 本のキューを始める HEAD=$(git rev-parse --short HEAD)。読み 89 のキューが起動を終えるのを待つ"
until grep -aq "=== 起動が済んだ" $WAITQ 2>/dev/null; do sleep 120; done
log "先のキューが起動を終えた。2 本の枠が空いたら起動する HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1225_tilt90.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1225_tilt90.code.diff) 行を single_run/queue_1225_tilt90.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、読み 90 の 8 本）"
while IFS=: read -r RUN SRC FROM SCALE SEED EP EXTRA; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$SRC" "$FROM" "$SCALE" "$SEED" "$EP" "$EXTRA" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
