#!/bin/bash
# 系譜 9-373 の読み 73b（2026-12-14、ユーザー「いいよ」）: 15 kg を支える実験を、最初から 400 epoch で取り直す。
#   読み 73（epoch_0200 からの延長）は再開の最初の更新で方策が崩れて使えなかった（Bug 133、手当て 2 回とも失敗）。
#   補正ありの seed 0・1・2 と、凍結の seed 0（対照）の 4 本。新しいフォルダ <元>_e400s へ書く（元の 200 epoch の判定の根拠は残す）。
#   起動行は元の .hydra/overrides.yaml から max_epoch_num 200 → 400 だけを変え、再開の行（+restore_dir・epoch=）は外す。物理は元の launch_env.json。
#   ⭐ 今のコードは checkpoint に Adam の状態と収益の正規化の統計を保存する（0b3110a4）ので、途中で止まっても状態ごと再開できる。
#   2 本ずつ。順は 補正ありの seed 1・2 → 補正ありの seed 0 と凍結の seed 0。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1214_p15_scratch400.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
B=e2e_a1v_reach_p15_fl_z08_lt
PLAN="${B}_s2_vp_nx ${B}_s3_vp_nx ${B}_vp_nx ${B}_vp_nx_fz"
launch(){ local SRC=$1 RUN=$1_e400s
  local S=single_run/$SRC D=single_run/$1_e400s
  if [ -d "$D/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  for f in .hydra/overrides.yaml launch_env.json; do
    [ -f "$S/$f" ] || { log "⛔⛔ 元 $SRC に $f が無い。飛ばす"; return 0; }; done
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  local ARGS ENVS PID p d
  ARGS=$(sed -n 's/^- //p' $S/.hydra/overrides.yaml | grep -v '^+restore_dir=\|^epoch=' \
    | sed -E 's/^max_epoch_num=.*$/max_epoch_num=400/' | tr '\n' ' ')
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('$S/launch_env.json')).items()))")
  mkdir -p $D
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS hydra.run.dir=$D > $D/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  最初から  env: $ENVS  args: $ARGS"
  sleep 240
  p=$(grep -a 'loading model from checkpoint' $D/log/log_train.txt 2>/dev/null | tail -1)
  [ -z "$p" ] && log "✅ $RUN: checkpoint を読んでいない（最初から）" || log "⛔⛔ $RUN: checkpoint を読んだ行がある: '$p'"
  p=$(grep -aoP '\] \K\d+(?=\tT_sample)' $D/log/log_train.txt 2>/dev/null | head -1)
  [ "$p" = 0 ] && log "✅ $RUN: 最初の epoch の行が 0" || log "⚠️ $RUN: 最初の epoch の行がまだ無い／0 でない: '$p'（240 秒では 1 epoch 終わらないことがある）"
  # 元との差は max_epoch_num と再開の行だけのはず
  local X='^- max_epoch_num=\|^- +restore_dir=\|^- epoch='
  d=$(diff <(grep -v "$X" $S/.hydra/overrides.yaml) <(grep -v "$X" $D/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は max_epoch_num と再開の行のほかは元と同じ" || log "⛔⛔ $RUN: overrides がほかでも元と違う（diff $d 行）"
  grep -q '^- max_epoch_num=400$' $D/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=400" || log "⛔⛔ $RUN: max_epoch_num が 400 でない"
  grep -q 'restore_dir\|^- epoch=' $D/.hydra/overrides.yaml && log "⛔⛔ $RUN: 再開の行が残っている" || log "✅ $RUN: 再開の行は無い"
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' $D/log/log_train.txt 2>/dev/null | head -1)
  local want; want=$(sed -n 's/^- +robot_param_scale=//p' $S/.hydra/overrides.yaml)
  case "$p" in *"= $want"*) log "✅ $RUN: 学習が読んだ $p（元と同じ）";; *) log "⛔⛔ $RUN: robot_param_scale が元（$want）と違う／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" $S/launch_env.json $D/launch_env.json \
    && log "✅ $RUN: launch_env.json は元と同じ" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  if grep -aq 'は読まれない' $D/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 読み 73b（15 kg を最初から 400 epoch で取り直す、4 本）のキューを始める HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1214_p15_scratch400.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1214_p15_scratch400.code.diff) 行を single_run/queue_1214_p15_scratch400.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RN=$(for r in $PLAN; do printf '%s_e400s ' $r; done)
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、この 4 本）"
for r in $PLAN; do launch "$r" || break; done
log "=== 起動が済んだ（または止まった）"
