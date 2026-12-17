#!/bin/bash
# 系譜 9-378 の読み 75（2026-12-17 に準備、起動はユーザーの承認の後）: ホッケーを今のシステムの設定で取り直す。
#   問い: 描いたまま（補正なし）ではできなかったホッケーが、システムの補正でできるようになるか（研究方針「タスクの位置づけ」12-17 夜）。
#   腕: ホッケーの台に合わせた腕（e2e_hockey_easy_phys_arm171、ユーザーが選んだ）。
#   設計空間と物理: 4.6 の運搬と同じ（cfg pusher_tripo_v3_reallen_pay0_fixlen_nxag・launch_env は読み 74 と同じ ＋ ホッケーの 2 つ）。
#   報酬: ホッケーの PBRS（制御コスト 0）。起動前に決め、結果を見て変えない。
#   6 本、300 epoch、全部 +design_zero_init=1（Bug 134）。seed 1 の run は名前に _s2。
#     _fz  補正なし（robot_param_scale 0.0001）
#     _zds 補正あり・制御の標準偏差 0.25 以下まで形を待たせる（研究方針 12-14）
#     _z   補正あり・待たせない（CLAUDE.md §6「待たせない run を必ず並べる」）
#   元（雛形）は試運転 smoke_hockey_fl_nxag2（Bug 137 を直した後。起動行・launch_env.json）。
#   元との差は robot_param_scale・max_epoch_num・seed と、試運転だけの 4 行（min_batch_size・eval_batch_size・design_start_ctrl_std・save_model_interval）を外して足す口だけ。
#   完走したら best を 20 話再生し（trace/arm_trace_20.npz）、judge_hockey_goal.py で読み 75 の合格の線を出す。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1217_hockey_fl.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
SRC=smoke_hockey_fl_nxag2
CFG=pusher_tripo_v3_reallen_pay0_fixlen_nxag
# RUN:SCALE:SEED:EXTRA（EXTRA は + を除いた追加の指定、無ければ -）。順: 各 seed の補正なしと補正あり（待たせる）を先に並べる
PLAN="hockey_fl_nxag_fz:0.0001:0:-
hockey_fl_nxag_zds:1:0:design_start_ctrl_std=0.25
hockey_fl_s2_nxag_fz:0.0001:1:-
hockey_fl_s2_nxag_zds:1:1:design_start_ctrl_std=0.25
hockey_fl_nxag_z:1:0:-
hockey_fl_s2_nxag_z:1:1:-"
launch(){ local RUN=$1 SCALE=$2 SEED=$3 EXTRA=$4
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔⛔ 元 $SRC の overrides か launch_env が無い。止まる"; return 1; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS PID W XA p d n
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml \
    | grep -v '^min_batch_size=\|^eval_batch_size=\|^+design_start_ctrl_std=\|^save_model_interval=\|^+design_zero_init=' \
    | sed -E "s/^\+robot_param_scale=.*$/+robot_param_scale=$SCALE/; s/^max_epoch_num=.*$/max_epoch_num=300/; s/^seed=.*$/seed=$SEED/" | tr '\n' ' ')
  XA="+design_zero_init=1"; [ "$EXTRA" != "-" ] && XA="$XA +$EXTRA"
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS $XA hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  robot_param_scale $SCALE  seed $SEED  追加 $XA  env: $ENVS  args: $ARGS"; sleep 240
  W=/tmp/cnoid_worker_${PID}_0.log
  grep -aq '\[arm_safe_init\] ⭐ 採用した段' "$W" 2>/dev/null && log "✅ $RUN: 腕の初期姿勢の探索が解けた" || log "⛔⛔ $RUN: 腕の初期姿勢の探索の行が無い（ワーカーのログ $W）"
  p=$(grep -aoh 'tick の前にトルクを絞って速度の上限を守る: [0-9]* 関節' "$W" 2>/dev/null | head -1)
  [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: PRETICK の行が無い"
  p=$(grep -aoh '可動域をトルクで掛ける: [0-9]* 関節' "$W" 2>/dev/null | head -1)
  [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 「可動域をトルクで掛ける」の行が無い"
  grep -aq 'CNOID_JOINT_MAX_VEL_GEAR_REF=150' "$W" 2>/dev/null && log "✅ $RUN: 速度の上限 ∝ 1/ギア比（GEAR_REF=150）" || log "⛔⛔ $RUN: GEAR_REF の行が無い"
  grep -aq '腕のカプセル本体' "$W" 2>/dev/null && log "✅ $RUN: 腕の壁ブロック（3d_axis）が動いている" || log "⛔⛔ $RUN: 腕の壁ブロックの行が無い"
  n=$(cat /tmp/cnoid_worker_${PID}_*.log 2>/dev/null | grep -ac '1 step でペナルティ終了')
  log "$RUN: 置いた瞬間の接触で 1 step 終了した話 $n（Bug 137 の後。試運転は 48 話中 0）"
  grep -aq '形の方策の最後の層.*0 で初期化した' single_run/$RUN/stdout.log && log "✅ $RUN: 形の方策の最後の層を 0 で初期化した（Bug 134）" || log "⛔⛔ $RUN: 0 で初期化した行が無い"
  if [ "$EXTRA" != "-" ]; then
    grep -aq '形の学習を待つ' single_run/$RUN/log/log_train.txt && log "✅ $RUN: 形の学習を待っている" || log "⛔⛔ $RUN: 形の学習を待つ行が無い"
  else
    grep -aq '形の学習を待つ' single_run/$RUN/log/log_train.txt && log "⛔⛔ $RUN: 待たせない run なのに形の学習を待っている" || log "✅ $RUN: 形の学習を待たない"
  fi
  local X='^- +robot_param_scale=\|^- max_epoch_num=\|^- min_batch_size=\|^- eval_batch_size=\|^- +design_start_ctrl_std=\|^- save_model_interval=\|^- +design_zero_init=\|^- seed='
  d=$(diff <(grep -v "$X" single_run/$SRC/.hydra/overrides.yaml) <(grep -v "$X" single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は決めた行のほかは元（$SRC）と同じ" || log "⛔⛔ $RUN: overrides がほかでも元と違う（diff $d 行）"
  grep -q "^- cfg=$CFG\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: cfg=$CFG" || log "⛔⛔ $RUN: cfg が $CFG でない"
  grep -q "^- seed=$SEED\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: seed=$SEED" || log "⛔⛔ $RUN: seed が $SEED でない"
  grep -q '^- max_epoch_num=300$' single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=300" || log "⛔⛔ $RUN: max_epoch_num が 300 でない"
  grep -q '^- min_batch_size=\|^- eval_batch_size=' single_run/$RUN/.hydra/overrides.yaml && log "⛔⛔ $RUN: 試運転のバッチの指定が残っている" || log "✅ $RUN: バッチは既定（50000・10000）"
  grep -q '^- +reward_specs.target_x=1.55$' single_run/$RUN/.hydra/overrides.yaml && grep -q '^- +reward_specs.ctrl_cost_coeff=0$' single_run/$RUN/.hydra/overrides.yaml \
    && log "✅ $RUN: 目標 x 1.55・制御コスト 0（ホッケーの報酬）" || log "⛔⛔ $RUN: 目標か制御コストが決めた値でない"
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in *"= $SCALE"*) log "✅ $RUN: 学習が読んだ $p";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が $SCALE でない／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は元と同じ" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
replay20(){ local RUN=$1 D=single_run/$1
  until grep -aq "training done" $D/log/log_train.txt 2>/dev/null; do sleep 120; done
  [ -f $D/trace/arm_trace_20.npz ] && { log "$RUN: 20 話の軌跡は既にある"; return 0; }
  mkdir -p $D/trace
  EVAL_RESTORE_DIR=$D EVAL_CHECKPOINT=best TRACE_EPISODES=20 TRACE_OUT=$D/trace/arm_trace_20.npz USE_CHOREONOID=1 OMP_NUM_THREADS=1 \
    timeout -k 30 3600 /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/record_arm_trace.py > $D/trace_20.log 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || [ ! -f $D/trace/arm_trace_20.npz ]; then log "⛔ $RUN: 20 話の再生に失敗（exit $rc、$D/trace_20.log）"; return 1; fi
  python3 scripts/judge_hockey_goal.py $RUN > $D/trace/judge_hockey_goal.txt 2>&1
  log "$RUN: 20 話の判定 $(grep -a '読み 75 の合格の線' $D/trace/judge_hockey_goal.txt | sed 's/.*）: //')（$D/trace/judge_hockey_goal.txt）"; }
log "=== 読み 75（ホッケーを今のシステムの設定で、6 本・300 epoch）のキューを始める HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1217_hockey_fl.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1217_hockey_fl.code.diff) 行を single_run/queue_1217_hockey_fl.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RN=$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、この 6 本。5 話の再生と反実仮想）"
( for r in $RN; do until [ -d single_run/$r/log ]; do sleep 120; done; replay20 $r; done ) &
log "20 話の再生と判定の見張りを起動（PID $!）"
while IFS=: read -r RUN SCALE SEED EXTRA; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$SCALE" "$SEED" "$EXTRA" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）。20 話の判定は完走ごとに上の見張りが書く"
wait
log "=== 20 話の判定まで全部済んだ"
