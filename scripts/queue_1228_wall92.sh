#!/bin/bash
# 系譜 9-380 の読み 92（2026-12-28 に登録、ユーザー「いいよ」）: 仕切り 0.4 m を越えて 15 kg を運ぶ課題を、B に止まれる方策の続きから学ぶ。
#   出発点は読み 88（減点の係数 1）の best。そこから読み 89 と同じ報酬（減点の係数 10）で 100 epoch。補正ありの 2 本（seed 0・1）。
#   起動行は読み 89 の同じ seed の run と同じで、違うのは学習量（300 → 100）と、続きから学ぶ 3 つの指定
#   （+restore_dir・epoch=best・+resume_reset_best=1）だけ。続け方は読み 90 の 2 段目と同じ。
#   合否は読み 82・83・88・89 と同じ judge_virtual_wall.py（best の全 5 話で食い込み 0、かつ最後の 1 秒ずっと B から 35.5 mm 以内）。
#   順番: 読み 91 の 2 本が起動を終えてから、2 本の枠が空いたら起動する。先のキューは止めない・書き換えない。
#   確かめだけ（起動しない）: bash scripts/queue_1228_wall92.sh dry
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1228_wall92.log
WAITQ=single_run/queue_1227_conv91.log
EP=100
# RUN:SRC:FROM:SEED（SRC は起動行の元＝読み 89、FROM は続きを学ぶ元＝読み 88）
PLAN="e2e_a1v_armA90_p15_wall04top10ft_fl_vp_nxag_z:e2e_a1v_armA90_p15_wall04top10_fl_vp_nxag_z:e2e_a1v_armA90_p15_wall04top_fl_vp_nxag_z:0
e2e_a1v_armA90_p15_wall04top10ft_fl_s2_vp_nxag_z:e2e_a1v_armA90_p15_wall04top10_fl_s2_vp_nxag_z:e2e_a1v_armA90_p15_wall04top_fl_s2_vp_nxag_z:1"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
args_for(){ sed -n 's/^- //p' single_run/$1/.hydra/overrides.yaml | sed -E "s/^max_epoch_num=.*$/max_epoch_num=$EP/" | tr '\n' ' '; echo "+resume_reset_best=1 +restore_dir=single_run/$2 epoch=best"; }
envs(){ python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$1/launch_env.json')).items()))"; }
while IFS=: read -r RUN SRC FROM SEED; do
  for f in single_run/$SRC/.hydra/overrides.yaml single_run/$SRC/launch_env.json single_run/$FROM/models/best.p; do
    [ -f "$f" ] || { echo "⛔⛔ $f が無い。起動しない"; exit 1; }; done
  grep -q "^- seed=$SEED\$" single_run/$SRC/.hydra/overrides.yaml && grep -q "^- seed=$SEED\$" single_run/$FROM/.hydra/overrides.yaml || { echo "⛔⛔ $RUN: 元の seed が $SEED でない。起動しない"; exit 1; }
done <<< "$PLAN"
if [ "${1:-}" = "dry" ]; then
  while IFS=: read -r RUN SRC FROM SEED; do echo "== $RUN（読み 89 の同じ seed との差）"; diff <(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml) <(args_for "$SRC" "$FROM" | tr ' ' '\n' | sed '/^$/d'); echo "env: $(envs "$SRC")"; done <<< "$PLAN"
  exit 0
fi
launch(){ local RUN=$1 SRC=$2 FROM=$3 SEED=$4 PID d p AV X
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $(envs "$SRC") \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $(args_for "$SRC" "$FROM") hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  起動行の元 $SRC  続きの元 $FROM  seed $SEED  epoch $EP  env: $(envs "$SRC")  args: $(args_for "$SRC" "$FROM")"; sleep 240
  X='^- max_epoch_num=\|^- +resume_reset_best=\|^- +restore_dir=\|^- epoch='
  d=$(diff <(grep -v "$X" single_run/$SRC/.hydra/overrides.yaml) <(grep -v "$X" single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は学習量と続きの指定のほかは読み 89 と同じ" || log "⛔⛔ $RUN: overrides がほかでも読み 89 と違う（diff $d 行）"
  grep -q "^- seed=$SEED\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: seed=$SEED" || log "⛔⛔ $RUN: seed が $SEED でない"
  grep -q "^- max_epoch_num=$EP\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=$EP" || log "⛔⛔ $RUN: max_epoch_num が $EP でない"
  p=$(grep -a 'loading model from checkpoint' single_run/$RUN/log/log_train.txt 2>/dev/null | tail -1)
  case "$p" in *"single_run/$FROM/models/best.p"*) log "✅ $RUN: 読み 88 の best を読んだ";; *) log "⛔⛔ $RUN: 読み 88 の best を読んだ行が無い: '$p'";; esac
  for p in 'best の報酬を引き継がない' '収益の正規化の統計を読んだ' 'オプティマイザの状態を読んだ'; do
    grep -aq "$p" single_run/$RUN/log/log_train.txt && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 「$p」の行が無い"; done
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in *"= 1"*) log "✅ $RUN: 学習が読んだ $p（補正あり）";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が 1 でない／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は読み 89 と同じ" || log "⛔⛔ $RUN: launch_env.json が読み 89 と違う"
  python3 - "$RUN" <<'PY' && log "✅ $RUN: 仕切り（高さ 0.4）・減点の係数 10・深さの測り方 top が設定に入った" || log "⛔⛔ $RUN: 仕切りの設定が期待と違う"
import sys, yaml
c = yaml.safe_load(open(f'single_run/{sys.argv[1]}/.hydra/config.yaml'))['reward_specs']
sys.exit(0 if (c.get('virtual_obstacles') == [[0.15, -0.025, 0.0, 1.15, 0.025, 0.4]] and c.get('obstacle_link_radius') is True
               and c.get('obstacle_sweep') == 8 and float(c.get('obstacle_penalty_scale', 0)) == 10.0 and c.get('obstacle_depth') == 'top') else 1)
PY
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 系譜 9-380 の読み 92（仕切り 0.4 m・B に止まれる方策の続きから減点 10 倍で 100 epoch、2 本）のキューを始める HEAD=$(git rev-parse --short HEAD)。読み 91 のキューが起動を終えるのを待つ"
until grep -aq "=== 起動が済んだ" $WAITQ 2>/dev/null; do sleep 120; done
log "先のキューが起動を終えた。2 本の枠が空いたら起動する HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1228_wall92.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1228_wall92.code.diff) 行を single_run/queue_1228_wall92.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、読み 92 の 2 本）"
while IFS=: read -r RUN SRC FROM SEED; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$SRC" "$FROM" "$SEED" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
