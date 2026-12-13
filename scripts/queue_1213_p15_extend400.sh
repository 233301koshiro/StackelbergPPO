#!/bin/bash
# 系譜 9-373 の読み 73（2026-12-13、ユーザー「いいよ」）: 15 kg を支える実験（読み 70・71）の 6 本を 200 → 400 epoch へ延長する。
#   補正ありの 3 本が 200 epoch の最後まで良くなり続けていた（best の更新が ep193〜199）ので、「3 本中 1 本」が収束前の判定かを確かめる。
#   ⭐ 元のフォルダには書き足さない（読み 70・71 の判定の根拠を残す）。新しいフォルダ <元>_e400 へ書く。
#   起動行は元の .hydra/overrides.yaml から max_epoch_num 200 → 400 と、再開の指定（+restore_dir=<元> epoch=200）だけを変える。
#   元に残っている再開の行（12-09・12-11 の再起動の +restore_dir・epoch=60/100）は外す。物理は元の launch_env.json。
#   元の best.p を新しいフォルダへ写してから始める（best_rewards は epoch_0200.p から読まれるので、best は 0〜399 epoch の最良になる）。
#   ⚠️ checkpoint に無いもの: Adam の内部状態・乱数の続き（resume_after_stop_20261211.sh と同じ但し書き）。
#   2 本ずつ。順は 補正ありの seed 1・2 → 凍結の seed 1・2 → seed 0 の 2 本。
#   ⛔ 12-13 12:30 の 1 回目（<元>_e400）は再開の最初の更新で方策が崩れた（Bug 133: checkpoint に Adam の状態が無い）。2 本で止めて残してある。
#   ⭐ 2 回目は <元>_e400w へ書き、+resume_adam_warmup=1（最初の 1 epoch を学習率 0 で回して Adam の m・v だけをためる）を足す。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1213_p15_extend400.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
B=e2e_a1v_reach_p15_fl_z08_lt
PLAN="${B}_s2_vp_nx ${B}_s3_vp_nx ${B}_s2_vp_nx_fz ${B}_s3_vp_nx_fz ${B}_vp_nx ${B}_vp_nx_fz"
launch(){ local SRC=$1 RUN=$1_e400w
  local S=single_run/$SRC D=single_run/$1_e400w
  if [ -d "$D/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  for f in .hydra/overrides.yaml launch_env.json models/epoch_0200.p models/best.p; do
    [ -f "$S/$f" ] || { log "⛔⛔ 元 $SRC に $f が無い。飛ばす"; return 0; }; done
  grep -aq 'training done!' $S/log/log_train.txt || { log "⛔⛔ 元 $SRC が完走していない。飛ばす"; return 0; }
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  local ARGS ENVS PID p d
  ARGS=$(sed -n 's/^- //p' $S/.hydra/overrides.yaml | grep -v '^+restore_dir=\|^epoch=' \
    | sed -E 's/^max_epoch_num=.*$/max_epoch_num=400/' | tr '\n' ' ')
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('$S/launch_env.json')).items()))")
  mkdir -p $D/models
  cp -a $S/models/best.p $D/models/best.p
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS +resume_adam_warmup=1 +restore_dir=$S epoch=200 hydra.run.dir=$D > $D/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  元 $SRC の epoch_0200 から  env: $ENVS  args: $ARGS +resume_adam_warmup=1 +restore_dir=$S epoch=200"
  sleep 150
  p=$(grep -a 'loading model from checkpoint' $D/log/log_train.txt 2>/dev/null | tail -1)
  case "$p" in *"$S/models/epoch_0200.p"*) log "✅ $RUN: $p";; *) log "⛔⛔ $RUN: checkpoint を読んだ行が期待（$S/models/epoch_0200.p）と違う／無い: '$p'";; esac
  p=$(grep -aoP '\] \K\d+(?=\tT_sample)' $D/log/log_train.txt 2>/dev/null | head -1)
  [ "$p" = 200 ] && log "✅ $RUN: 最初の epoch の行が 200" || log "⚠️ $RUN: 最初の epoch の行がまだ無い／200 でない: '$p'（150 秒では 1 epoch 終わらないことがある）"
  # 元との差は max_epoch_num・restore_dir・epoch の 3 つだけのはず
  local X='^- max_epoch_num=\|^- +restore_dir=\|^- epoch=\|^- +resume_adam_warmup='
  d=$(diff <(grep -v "$X" $S/.hydra/overrides.yaml) <(grep -v "$X" $D/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は max_epoch_num・restore_dir・epoch のほかは元と同じ" || log "⛔⛔ $RUN: overrides がほかでも元と違う（diff $d 行）"
  grep -q '^- max_epoch_num=400$' $D/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=400" || log "⛔⛔ $RUN: max_epoch_num が 400 でない"
  p=$(grep -a 'Adam の m・v だけをためる' $D/log/log_train.txt 2>/dev/null | head -1)
  case "$p" in *"epoch 200"*) log "✅ $RUN: $p";; *) log "⛔⛔ $RUN: Adam の状態をためる epoch 200 の行が無い: '$p'";; esac
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' $D/log/log_train.txt 2>/dev/null | head -1)
  local want; want=$(sed -n 's/^- +robot_param_scale=//p' $S/.hydra/overrides.yaml)
  case "$p" in *"= $want"*) log "✅ $RUN: 学習が読んだ $p（元と同じ）";; *) log "⛔⛔ $RUN: robot_param_scale が元（$want）と違う／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" $S/launch_env.json $D/launch_env.json \
    && log "✅ $RUN: launch_env.json は元と同じ" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  if grep -aq 'は読まれない' $D/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 読み 73（15 kg の 6 本を 400 epoch へ延長）のキューを始める（2 回目、_e400w・Adam の状態をためてから）HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1213_p15_extend400.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1213_p15_extend400.code.diff) 行を single_run/queue_1213_p15_extend400.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RN=$(for r in $PLAN; do printf '%s_e400w ' $r; done)
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、この 6 本）"
for r in $PLAN; do launch "$r" || break; done
log "=== 起動が済んだ（または止まった）"
