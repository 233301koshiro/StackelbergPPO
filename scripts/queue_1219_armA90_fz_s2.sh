#!/bin/bash
# 系譜 9-373 の読み 76（2026-12-17 夜に準備、起動はユーザーの承認の後）: 旋回 90° で荷物 0 kg を運ぶ課題の、補正なし（凍結）の seed 1 を 1 本足す。
#   問い: 読み 74 の 74-1'' で、0 kg の seed 0 は補正あり 2 本とも補正なしより悪かった（−9.29・−8.10 対 −7.05）。seed 1 の補正あり（待たせる、−5.14）は
#     seed 0 の補正なしの最小より上だったが、seed 1 の補正なしが無く、seed 1 は道も違う（外側の弧）ので、補正の効き目か道の違いかを分けられなかった。
#     「補正すると描いた形より悪くなる」を修論 5.3 に判定器の弱点として書くかを、同じ seed 1 の補正なしと比べて決める（9-375 #3。ユーザー「いいよ」12-17 夜）。
#   起動行は読み 74 の _fz（queue_1215_armA90.sh）と同じ作り方で、違うのは seed=1 だけ（元は同じ試運転 smoke_armA90_p0）。300 epoch・+design_zero_init=1。
#   ⭐ 読み 75（ホッケー、queue_1217_hockey_fl.sh）の 6 本を全部起動し終えてから、2 本の枠が空いたら起動する。読み 75 のキューは書き換えない。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1219_armA90_fz_s2.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
SRC=smoke_armA90_p0
HQ=single_run/queue_1217_hockey_fl.log
# RUN:CFG:SCALE:SEED:EXTRA（EXTRA は + を除いた追加の指定、無ければ -）
PLAN="e2e_a1v_armA90_p0_fl_s2_vp_nxag_fz:pusher_tripo_v3_reallen_pay0_fixlen_nxag:0.0001:1:-"
launch(){ local RUN=$1 CFG=$2 SCALE=$3 SEED=$4 EXTRA=$5
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔⛔ 元 $SRC の overrides か launch_env が無い。止まる"; return 1; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS PID W XA p d
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml \
    | grep -v '^min_batch_size=\|^eval_batch_size=\|^+design_start_ctrl_std=\|^save_model_interval=' \
    | sed -E "s/^cfg=.*$/cfg=$CFG/; s/^\+robot_param_scale=.*$/+robot_param_scale=$SCALE/; s/^max_epoch_num=.*$/max_epoch_num=300/; s/^seed=.*$/seed=$SEED/" | tr '\n' ' ')
  XA="+design_zero_init=1"; [ "$EXTRA" != "-" ] && XA="$XA +$EXTRA"
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS $XA hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  cfg $CFG  robot_param_scale $SCALE  seed $SEED  追加 $XA  env: $ENVS  args: $ARGS"; sleep 240
  W=/tmp/cnoid_worker_${PID}_0.log
  p=$(grep -aoh '腕の初期姿勢を指定（arm_init_qpos[^:]*: \[[^]]*\]' "$W" 2>/dev/null | head -1)
  case "$p" in *"[45.0, 73.17, -31.0, 1.88]"*) log "✅ $RUN: $p";; *) log "⛔⛔ $RUN: 腕の初期姿勢の行が期待（45.0, 73.17, -31.0, 1.88）と違う／無い: '$p'（ワーカーのログ $W）";; esac
  p=$(grep -aoh 'tick の前にトルクを絞って速度の上限を守る: [0-9]* 関節 \[[^]]*\]' "$W" 2>/dev/null | head -1)
  [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: PRETICK の行が無い"
  p=$(grep -aoh '可動域をトルクで掛ける: [0-9]* 関節' "$W" 2>/dev/null | head -1)
  [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 「可動域をトルクで掛ける」の行が無い"
  grep -aq '形の方策の最後の層.*0 で初期化した' single_run/$RUN/stdout.log && log "✅ $RUN: 形の方策の最後の層を 0 で初期化した（Bug 134）" || log "⛔⛔ $RUN: 0 で初期化した行が無い"
  if [ "$EXTRA" != "-" ]; then
    grep -aq '形の学習を待つ' single_run/$RUN/log/log_train.txt && log "✅ $RUN: 形の学習を待っている" || log "⛔⛔ $RUN: 形の学習を待つ行が無い"
  else
    grep -aq '形の学習を待つ' single_run/$RUN/log/log_train.txt && log "⛔⛔ $RUN: 待たせない run なのに形の学習を待っている" || log "✅ $RUN: 形の学習を待たない"
  fi
  local X='^- cfg=\|^- +robot_param_scale=\|^- max_epoch_num=\|^- min_batch_size=\|^- eval_batch_size=\|^- +design_start_ctrl_std=\|^- save_model_interval=\|^- +design_zero_init=\|^- seed='
  d=$(diff <(grep -v "$X" single_run/$SRC/.hydra/overrides.yaml) <(grep -v "$X" single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は決めた行のほかは元（$SRC）と同じ" || log "⛔⛔ $RUN: overrides がほかでも元と違う（diff $d 行）"
  grep -q "^- seed=$SEED\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: seed=$SEED" || log "⛔⛔ $RUN: seed が $SEED でない"
  grep -q '^- max_epoch_num=300$' single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=300" || log "⛔⛔ $RUN: max_epoch_num が 300 でない"
  grep -q '^- min_batch_size=\|^- eval_batch_size=' single_run/$RUN/.hydra/overrides.yaml && log "⛔⛔ $RUN: 試運転のバッチの指定が残っている" || log "✅ $RUN: バッチは既定（50000・10000）"
  grep -q '^- +reward_specs.target_x=0.5657$' single_run/$RUN/.hydra/overrides.yaml && grep -q '^- +reward_specs.target_y=-0.5657$' single_run/$RUN/.hydra/overrides.yaml \
    && log "✅ $RUN: 目標 (0.5657, −0.5657)" || log "⛔⛔ $RUN: 目標が (0.5657, −0.5657) でない"
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in *"= $SCALE"*) log "✅ $RUN: 学習が読んだ $p";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が $SCALE でない／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は元と同じ（GEAR_REF=150 を含む）" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 読み 76（旋回 90°・0 kg の補正なし seed 1、1 本・300 epoch）のキューを始める HEAD=$(git rev-parse --short HEAD)。読み 75 のキューが 6 本を起動し終えるのを待つ"
until grep -aq "=== 起動が済んだ" $HQ 2>/dev/null; do sleep 120; done
log "読み 75 のキューが起動を終えた。2 本の枠が空いたら起動する HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1219_armA90_fz_s2.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1219_armA90_fz_s2.code.diff) 行を single_run/queue_1219_armA90_fz_s2.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RN=$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、この 1 本）"
while IFS=: read -r RUN CFG SCALE SEED EXTRA; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$CFG" "$SCALE" "$SEED" "$EXTRA" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
