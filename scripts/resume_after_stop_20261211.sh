#!/bin/bash
# 2026-12-11 に止まった読み 71（系譜 9-373）の 2 本を、最新の checkpoint から続ける（ユーザー「ゲーム終わったから学習を再起動」）。
#   p15 s3（補正あり）   : 13:37 ごろ CUDA の out of memory で epoch 66 に落ちた（Bug 132）→ epoch_0060 から（60〜66 の 7 epoch は捨てる）
#   p15 s3 fz（凍結）    : 15:01 にユーザーの指示で止めた。epoch 99 の直後に書かれた epoch_0100 から（捨てる epoch は無い）
# 手順は resume_after_reboot_20261209.sh と同じ: 起動行は各 run の .hydra/overrides.yaml、物理は launch_env.json をそのまま使い、
#   `+restore_dir=<自分> epoch=<N>` だけ足す。reset_epoch は付けない。lr_decay は false。
#   ⚠️ checkpoint に無いもの: Adam の内部状態・乱数の続き（読み 70 の 2 本と同じ但し書き）。
#   stdout.log は追記（Bug 25）。log_train.txt は追記なので捨てた epoch の行が重複して残る（Bug 18: 後の出現を採る）。
# p15 s3 の best.p は捨てる側の epoch 66 で書かれた（−398.19）ので best_prestop_ep66.p へ改名して退ける（消さない）。
#   fz の best.p は epoch 97（−106.22）で、続ける側なのでそのまま。
# 再開の後: 前のセッションの終わりに一緒に止まった、読み 71 の完走後の自動再生・学習中の見張り・読み 72 のキュー（queue_1211b_armA.sh、
#   12-11 14 時に承認済み・中身は変えない）を起動し直す。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1211_payload_p15_s3.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
log "=== 12-11 の停止（Bug 132・ユーザーの指示）からの再開 HEAD=$(git rev-parse --short HEAD)"
resume(){ local RUN=$1 EP=$2 D=single_run/$1
  if ps -eo args | grep -q "[c]horeonoid_train.py.*hydra.run.dir=$D\( \|$\)"; then log "$RUN は動いている。飛ばす"; return 0; fi
  if grep -aq 'training done!' $D/log/log_train.txt; then log "$RUN は完走済み。飛ばす"; return 0; fi
  [ -f $D/models/$(printf 'epoch_%04d.p' $EP) ] || { log "⛔⛔ $RUN: epoch_$EP の checkpoint が無い"; return 1; }
  [ -d $D/.hydra_prereboot ] || cp -a $D/.hydra $D/.hydra_prereboot
  [ -f $D/launch_env_prereboot.json ] || cp -a $D/launch_env.json $D/launch_env_prereboot.json
  local ARGS ENVS PID
  ARGS=$(sed -n 's/^- //p' $D/.hydra_prereboot/overrides.yaml | tr '\n' ' ')
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('$D/launch_env_prereboot.json')).items()))")
  echo "===== $(date '+%F %T') 停止からの再開（epoch $EP から） =====" >> $D/stdout.log
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS +restore_dir=$D epoch=$EP hydra.run.dir=$D >> $D/stdout.log 2>&1 &
  PID=$!
  log "$RUN を epoch $EP から再開（PID $PID）env: $ENVS  args: $ARGS +restore_dir=$D epoch=$EP"
  sleep 90
  local p
  p=$(grep -a 'loading model from checkpoint' $D/log/log_train.txt | tail -1)
  case "$p" in *"epoch_$(printf '%04d' $EP).p"*) log "✅ $RUN: $p";; *) log "⛔⛔ $RUN: checkpoint を読んだ行が期待と違う: '$p'";; esac
  p=$(grep -a 'robot_param_scale = ' $D/log/log_train.txt | tail -1); log "（確認）$RUN: 最後の $p"
  diff <(grep -v 'restore_dir\|^- epoch=' $D/.hydra_prereboot/overrides.yaml) <(grep -v 'restore_dir\|^- epoch=' $D/.hydra/overrides.yaml) > /dev/null \
    && log "✅ $RUN: overrides は restore_dir・epoch のほかは再起動前と同じ" || log "⛔⛔ $RUN: overrides が再起動前と違う"
  cmp -s $D/launch_env_prereboot.json $D/launch_env.json && log "✅ $RUN: launch_env.json は再起動前と同じ" || log "⛔⛔ $RUN: launch_env.json が再起動前と違う"
  return 0; }
D2=single_run/e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx/models
if [ -f $D2/best.p ] && [ ! -f $D2/best_prestop_ep66.p ]; then mv $D2/best.p $D2/best_prestop_ep66.p; log "p15 s3 の best.p（捨てる側の epoch 66、−398.19）を best_prestop_ep66.p へ改名"; fi
resume e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx_fz 100
resume e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx 60
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動し直した（PID $!）"
fi
RUNS="e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx_fz" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "読み 71 の 2 本の完走後の自動再生 queue_postrun_replay.sh を起動し直した（PID $!）"
nohup setsid bash scripts/queue_1211b_armA.sh > /dev/null 2>&1 < /dev/null &
log "読み 72 のキュー queue_1211b_armA.sh を起動し直した（PID $!、読み 71 の 2 本の完走を待つ）"
