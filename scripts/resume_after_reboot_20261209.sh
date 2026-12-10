#!/bin/bash
# 2026-12-09 18 時前の再起動で止まった読み 70（系譜 9-373）の 2 本を、最新の checkpoint から続ける（ユーザー「はい」、12-09 18 時台）。
#   p15 fz s0: 102 epoch で停止 → epoch_0100 から（100〜102 の 3 epoch は捨てる）
#   p15 s0   :  60 epoch で停止 → epoch_0060 から（60 の 1 epoch は捨てる）
# 起動行は各 run の .hydra/overrides.yaml、物理は各 run の launch_env.json をそのまま使い、`+restore_dir=<自分> epoch=<N>` だけ足す。
#   reset_epoch は付けない（epoch の数は続きから。max_epoch_num=200 まで）。lr_decay は false なので学習率の減衰の食い違いは無い。
#   ⚠️ checkpoint に無いもの: Adam の内部状態・乱数の続き。なので止まらずに通した場合とは一致しない（系譜 9-373 に記録）。
#   stdout.log は追記（Bug 25: 上書きすると再起動前の出力が消える）。log_train.txt は追記なので、捨てた epoch の行が重複して残る（Bug 18: 後の出現を採る）。
# 起動前に .hydra と launch_env.json を *_prereboot に写す（hydra が書き直すため）。
# p15 s0 の best.p は捨てる側の epoch 60 で書かれた（−92.33）ので best_prereboot_ep60.p へ改名して退ける（消さない）。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1209_payload_tiers.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
log "=== 再起動（18 時前）からの再開 HEAD=$(git rev-parse --short HEAD)"
resume(){ local RUN=$1 EP=$2 D=single_run/$1
  if ps -eo args | grep -q "[c]horeonoid_train.py.*hydra.run.dir=$D\( \|$\)"; then log "$RUN は動いている。飛ばす"; return 0; fi
  if grep -aq 'training done!' $D/log/log_train.txt; then log "$RUN は完走済み。飛ばす"; return 0; fi
  [ -f $D/models/$(printf 'epoch_%04d.p' $EP) ] || { log "⛔⛔ $RUN: epoch_$EP の checkpoint が無い"; return 1; }
  [ -d $D/.hydra_prereboot ] || cp -a $D/.hydra $D/.hydra_prereboot
  [ -f $D/launch_env_prereboot.json ] || cp -a $D/launch_env.json $D/launch_env_prereboot.json
  local ARGS ENVS PID
  ARGS=$(sed -n 's/^- //p' $D/.hydra_prereboot/overrides.yaml | tr '\n' ' ')
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('$D/launch_env_prereboot.json')).items()))")
  echo "===== $(date '+%F %T') 再起動からの再開（epoch $EP から） =====" >> $D/stdout.log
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
D2=single_run/e2e_a1v_reach_p15_fl_z08_lt_vp_nx/models
if [ -f $D2/best.p ] && [ ! -f $D2/best_prereboot_ep60.p ]; then mv $D2/best.p $D2/best_prereboot_ep60.p; log "p15 s0 の best.p（捨てる側の epoch 60、−92.33）を best_prereboot_ep60.p へ改名"; fi
resume e2e_a1v_reach_p15_fl_z08_lt_vp_nx_fz 100
resume e2e_a1v_reach_p15_fl_z08_lt_vp_nx 60
log "=== 再開が済んだ。続けて queue_1209_payload_tiers.sh を起動し直す（既にある 2 本は飛ばし、残り 6 本は枠が空いたら）"
nohup setsid bash scripts/queue_1209_payload_tiers.sh > /dev/null 2>&1 < /dev/null &
log "queue_1209_payload_tiers.sh を起動し直した（PID $!）"
