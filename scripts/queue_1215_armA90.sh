#!/bin/bash
# 系譜 9-373 の読み 74（2026-12-14 に準備、起動はユーザーの承認の後）: 荷物を旋回 90° 運ぶ実験（A 旋回 +45° → B 旋回 −45°）。
#   問い 1: 補正が「通らない → 通る」に変え、旋回のギア比の向きが荷物で分かれるか（0 kg は下げる、15 kg は上げる）。
#   問い 2: 形の学習を待たせる手直し（研究方針 12-14）で、探索の揺らぎによる上向きの偏りが減るか（0 kg で待たせない run と並べる）。
#   ⭐ 12-14 夕方に見直した（系譜 9-375、外部の方針レビューを受けて。ユーザー「見直そう」→「どうぞ」）: 15 kg の凍結を外し、
#     0 kg の待たせない／待たせるの 2 本を seed 1 でも足した（6 本・2 本ずつ 3 組。GPU は前と同じ約 45 時間）。
#   6 本、300 epoch。全部 +design_zero_init=1（Bug 134: 最初の形を描いた形にそろえる）。seed 1 の run は名前に _s2。
#     _fz  凍結（robot_param_scale 0.0001）
#     _z   補正あり・待たせない
#     _zds 補正あり・制御の標準偏差 0.25 以下まで形を待たせる（+design_start_ctrl_std=0.25）
#   元（雛形）は試運転 smoke_armA90_p0（起動行・launch_env.json。GEAR_REF=150・arm_init_qpos +45°・目標 −45°）。
#   元との差は cfg・robot_param_scale・max_epoch_num と、試運転だけの 4 行（min_batch_size・eval_batch_size・design_start_ctrl_std・save_model_interval）を外して足す口だけ。
#   ⭐ 読み 73b（15 kg を最初から 400 epoch）の 4 本が全部完走してから 1 本目を起動する。そのあとは 2 本ずつ。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1215_armA90.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
SRC=smoke_armA90_p0
B=e2e_a1v_reach_p15_fl_z08_lt
WAIT_FOR="${B}_s2_vp_nx_e400s ${B}_s3_vp_nx_e400s ${B}_vp_nx_e400s ${B}_vp_nx_fz_e400s"
# RUN:CFG:SCALE:SEED:EXTRA（EXTRA は + を除いた追加の指定、無ければ -）
PLAN="e2e_a1v_armA90_p0_fl_vp_nxag_z:pusher_tripo_v3_reallen_pay0_fixlen_nxag:1:0:-
e2e_a1v_armA90_p0_fl_vp_nxag_zds:pusher_tripo_v3_reallen_pay0_fixlen_nxag:1:0:design_start_ctrl_std=0.25
e2e_a1v_armA90_p0_fl_s2_vp_nxag_z:pusher_tripo_v3_reallen_pay0_fixlen_nxag:1:1:-
e2e_a1v_armA90_p0_fl_s2_vp_nxag_zds:pusher_tripo_v3_reallen_pay0_fixlen_nxag:1:1:design_start_ctrl_std=0.25
e2e_a1v_armA90_p0_fl_vp_nxag_fz:pusher_tripo_v3_reallen_pay0_fixlen_nxag:0.0001:0:-
e2e_a1v_armA90_p15_fl_vp_nxag_zds:pusher_tripo_v3_reallen_pay15_fixlen_nxag:1:0:design_start_ctrl_std=0.25"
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
log "=== 読み 74（旋回 90° の 6 本、300 epoch。12-14 夕方に見直した版）のキューを始める HEAD=$(git rev-parse --short HEAD)。読み 73b の 4 本の完走を待つ"
for r in $WAIT_FOR; do
  until grep -aq "training done" single_run/$r/log/log_train.txt 2>/dev/null; do sleep 60; done
  log "読み 73b の $r が完走した"
done
for i in $(seq 60); do [ "$(njobs)" -ge 1 ] || break; sleep 30; done
[ "$(njobs)" -ge 1 ] && log "⚠️ 読み 73b の完走から 30 分たっても choreonoid_train が $(njobs) 本残っている（残留の疑い、Bug 26）。2 本未満の枠で進む"
log "読み 73b の 4 本が終わった。起動する HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1215_armA90.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1215_armA90.code.diff) 行を single_run/queue_1215_armA90.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RN=$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、この 6 本）"
while IFS=: read -r RUN CFG SCALE SEED EXTRA; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$CFG" "$SCALE" "$SEED" "$EXTRA" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
