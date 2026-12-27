#!/bin/bash
# 系譜 9-380 の読み 91（2026-12-27 に登録、ユーザー「いいよ、2本の登録と修論の修正を進めて」）: 動くコンベアから拾う課題を、
#   吸盤の課題（読み 79）で合格した補正あり seed 0 の形（ギア比 41.3287/150/150/150・太さ 0.036422/0.03/0.049358 m）に固定し、動きだけを学ぶ。
#   2 本（seed 0・1）、300 epoch。元はコンベアの補正なし e2e_a1v_armA90_conv15r10_fl_vp_nxag_fz で、違うのは xml_name（と seed）だけ。
#   合否は読み 81 と同じ judge_suction_carry.py（best の全 5 話で、吸った、かつ最後の 1 秒ずっと B から 35.5 mm 以内）。
#   順番: 読み 90 の 8 本が起動を終えてから、2 本の枠が空いたら起動する。先のキューは止めない・書き換えない。
#   確かめだけ（起動しない）: bash scripts/queue_1227_conv91.sh dry
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1227_conv91.log
WAITQ=single_run/queue_1225_tilt90.log
SRC=e2e_a1v_armA90_conv15r10_fl_vp_nxag_fz
XML=e2e_a1v_phys_arm171_fix79s0
EP=300
# RUN:SEED
PLAN="e2e_a1v_armA90_conv15r10_fl_vp_nxag_fix79s0_fz:0
e2e_a1v_armA90_conv15r10_fl_s2_vp_nxag_fix79s0_fz:1"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
args_for(){ sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | sed -E "s/^xml_name=.*$/xml_name=$XML/; s/^seed=.*$/seed=$1/" | tr '\n' ' '; }
envs(){ python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))"; }
for f in single_run/$SRC/.hydra/overrides.yaml single_run/$SRC/launch_env.json assets/mujoco_envs/$XML.xml; do
  [ -f "$f" ] || { echo "⛔⛔ $f が無い。起動しない"; exit 1; }; done
if [ "${1:-}" = "dry" ]; then
  while IFS=: read -r RUN SEED; do echo "== $RUN"; diff <(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml) <(args_for "$SEED" | tr ' ' '\n' | sed '/^$/d'); done <<< "$PLAN"
  echo "env: $(envs)"; exit 0
fi
launch(){ local RUN=$1 SEED=$2 PID W d p AV
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $(envs) \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $(args_for "$SEED") hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  元 $SRC  xml $XML  seed $SEED  epoch $EP  env: $(envs)  args: $(args_for "$SEED")"; sleep 240
  W=/tmp/cnoid_worker_${PID}_0.log
  d=$(diff <(grep -v '^- xml_name=\|^- seed=' single_run/$SRC/.hydra/overrides.yaml) <(grep -v '^- xml_name=\|^- seed=' single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は xml_name と seed のほかは元（$SRC）と同じ" || log "⛔⛔ $RUN: overrides がほかでも元と違う（diff $d 行）"
  grep -q "^- xml_name=$XML\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: xml_name=$XML" || log "⛔⛔ $RUN: xml_name が $XML でない"
  grep -q "^- seed=$SEED\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: seed=$SEED" || log "⛔⛔ $RUN: seed が $SEED でない"
  grep -q "^- max_epoch_num=$EP\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=$EP" || log "⛔⛔ $RUN: max_epoch_num が $EP でない"
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in *"= 0.0001"*) log "✅ $RUN: 学習が読んだ $p（形は固定）";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が 0.0001 でない／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は元と同じ" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  p=$(grep -aoh '\[suction\] ⭐ 仮想の吸盤を使う.*' "$W" 2>/dev/null | head -1)
  [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 吸盤の設定の行が無い（ワーカーのログ $W）"
  p=$(grep -aoh '速度の上限を減速比に反比例させる.*' "$W" 2>/dev/null | tail -1)
  case "$p" in *"41.3"*"150.0"*) log "✅ $RUN: ワーカーのギア比 $p";; *) log "⛔⛔ $RUN: ワーカーのギア比の行に 41.3 と 150 が無い: '$p'";; esac
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 系譜 9-380 の読み 91（コンベア・吸盤で合格した形に固定、2 本）のキューを始める HEAD=$(git rev-parse --short HEAD)。読み 90 のキューが起動を終えるのを待つ"
until grep -aq "=== 起動が済んだ" $WAITQ 2>/dev/null; do sleep 120; done
log "先のキューが起動を終えた。2 本の枠が空いたら起動する HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1227_conv91.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1227_conv91.code.diff) 行を single_run/queue_1227_conv91.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、読み 91 の 2 本）"
while IFS=: read -r RUN SEED; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$SEED" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
