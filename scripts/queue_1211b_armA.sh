#!/bin/bash
# 系譜 9-373 の読み 72（2026-12-11、ユーザー「それで準備して、71 が終わったら起動していいよ」）: 案 A の本番（探索の 1 seed）。
#   荷物を A（旋回 +170°）から B（旋回 −10°、目標 (0.7878, −0.1389, 0.8)）へ 180° 旋回して運び T 秒以内に止める。
#   荷物 {0, 15} kg × {凍結（robot_param_scale 0.0001）, 補正あり（1）} × seed 0 の 4 本。T は 0 kg 0.6 s・15 kg 1.3 s（判定は再生の後）。
#   元（雛形）はスモーク smoke_armA170_p15_e11（起動行・launch_env.json。GEAR_REF=150・arm_init_qpos・目標を含む）。
#   元との差は cfg・seed・robot_param_scale・max_epoch_num の 4 行だけ（cfg は回転子 ∝ ギア比² の 3 行を足した _nxag）。
#   ⭐ 読み 71 の 2 本が両方とも完走してから 1 本目を起動する（ユーザーの指示）。そのあとは 2 本ずつ。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1211b_armA.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
SRC=smoke_armA170_p15_e11
WAIT_FOR="e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx_fz"
# RUN:CFG:SEED:SCALE
PLAN="e2e_a1v_armA_p0_fl_vp_nxag:pusher_tripo_v3_reallen_pay0_fixlen_nxag:0:1
e2e_a1v_armA_p0_fl_vp_nxag_fz:pusher_tripo_v3_reallen_pay0_fixlen_nxag:0:0.0001
e2e_a1v_armA_p15_fl_vp_nxag:pusher_tripo_v3_reallen_pay15_fixlen_nxag:0:1
e2e_a1v_armA_p15_fl_vp_nxag_fz:pusher_tripo_v3_reallen_pay15_fixlen_nxag:0:0.0001"
launch(){ local RUN=$1 CFG=$2 SEED=$3 SCALE=$4
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔⛔ 元 $SRC の overrides か launch_env が無い。止まる"; return 1; fi
  if [ ! -f "design_opt/cfg/$CFG.yml" ]; then log "⛔⛔ $CFG.yml が無い。飛ばす"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS PID W
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml \
    | sed -E "s/^cfg=.*$/cfg=$CFG/; s/^seed=.*$/seed=$SEED/; s/^\+robot_param_scale=.*$/+robot_param_scale=$SCALE/; s/^max_epoch_num=.*$/max_epoch_num=200/" | tr '\n' ' ')
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  元 $SRC  cfg $CFG  seed $SEED  robot_param_scale $SCALE  env: $ENVS  args: $ARGS"; sleep 150
  W=/tmp/cnoid_worker_${PID}_0.log
  local want="[$((1000*SEED+1)), $((1000*SEED+2)), $((1000*SEED+3)), $((1000*SEED+4))]" s p d
  s=$(grep -ao 'ワーカーの乱数の種 \[[0-9, ]*\]' single_run/$RUN/stdout.log | head -1)
  case "$s" in *"$want"*) log "✅ $RUN: $s";; *) log "⛔⛔ $RUN: 種の行が期待（$want）と違う／無い: '$s'";; esac
  p=$(grep -aoh 'tick の前にトルクを絞って速度の上限を守る: [0-9]* 関節 \[[^]]*\]' "$W" 2>/dev/null | head -1)
  if [ -n "$p" ]; then log "✅ $RUN: $p（最後の数が回転子の慣性 J）"; else log "⛔⛔ $RUN: ワーカー 0 のログ $W に PRETICK の行が無い"; fi
  # 回転子 ∝ ギア比²: J が全部 1.71 のままなら armature の 3 行が効いていない
  case "$p" in *"1.71)"*"1.71)"*"1.71)"*"1.71)"*) log "⛔⛔ $RUN: 回転子の慣性 J が 4 関節とも 1.71（armature_* が効いていない）";; "") ;; *) log "✅ $RUN: 回転子の慣性 J がギア比で変わっている";; esac
  p=$(grep -aoh '可動域をトルクで掛ける: [0-9]* 関節' "$W" 2>/dev/null | head -1)
  if [ -n "$p" ]; then log "✅ $RUN: $p"; else log "⛔⛔ $RUN: 「可動域をトルクで掛ける」の行が無い"; fi
  p=$(grep -aFh '速度の上限を減速比に反比例させる' "$W" 2>/dev/null | head -1 | cut -c1-200)
  [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 「速度の上限を減速比に反比例させる」の行が無い"
  p=$(grep -aoh '腕の初期姿勢を指定（arm_init_qpos[^:]*: \[[^]]*\]' "$W" 2>/dev/null | head -1)
  case "$p" in *"[170.0, 73.17, -31.0, 1.88]"*) log "✅ $RUN: $p";; *) log "⛔⛔ $RUN: 腕の初期姿勢の行が期待（170.0, 73.17, -31.0, 1.88）と違う／無い: '$p'";; esac
  # 元との差は cfg・seed・robot_param_scale・max_epoch_num の 4 行だけのはず
  local X='^- cfg=\|^- seed=\|^- +robot_param_scale=\|^- max_epoch_num='
  d=$(diff <(grep -v "$X" single_run/$SRC/.hydra/overrides.yaml) <(grep -v "$X" single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は cfg・seed・robot_param_scale・max_epoch_num のほかは元（$SRC）と同じ" || log "⛔⛔ $RUN: overrides が 4 行のほかでも元と違う（diff $d 行）"
  grep -q "^- cfg=$CFG\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: cfg=$CFG" || log "⛔⛔ $RUN: cfg が $CFG でない"
  grep -q "^- max_epoch_num=200\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=200" || log "⛔⛔ $RUN: max_epoch_num が 200 でない"
  grep -q '^- +reward_specs.target_x=0.7878$' single_run/$RUN/.hydra/overrides.yaml && grep -q '^- +reward_specs.target_y=-0.1389$' single_run/$RUN/.hydra/overrides.yaml \
    && log "✅ $RUN: 目標 (0.7878, −0.1389)" || log "⛔⛔ $RUN: 目標が (0.7878, −0.1389) でない"
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in *"= $SCALE"*) log "✅ $RUN: 学習が読んだ $p";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が $SCALE でない／行が無い: '$p'";; esac
  p=$(sed -n 's/^ *payload_mass: *\([0-9.]*\).*/\1/p' design_opt/cfg/$CFG.yml); log "✅ $RUN: 荷物 ${p} kg（$CFG.yml）"
  [ "$(grep -c '^ *armature_ref_gear: 150' design_opt/cfg/$CFG.yml)" = 1 ] && log "✅ $RUN: $CFG.yml に armature_ref_gear: 150" || log "⛔⛔ $RUN: $CFG.yml に armature_ref_gear が無い"
  grep -q '^ *ext_start:' design_opt/cfg/$CFG.yml && log "⛔⛔ $RUN: $CFG.yml に ext_start が残っている" || log "✅ $RUN: $CFG.yml に ext_start が無い"
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は元と同じ（GEAR_REF=150 を含む）" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の robot の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 読み 72（案 A の本番、4 本）のキューを始める HEAD=$(git rev-parse --short HEAD)。読み 71 の完走を待つ"
for r in $WAIT_FOR; do
  until grep -aq "training done" single_run/$r/log/log_train.txt 2>/dev/null; do sleep 60; done
  log "読み 71 の $r が完走した"
done
# 読み 71 の choreonoid が抜けるのを待つ（読み 70 のキューでは完走から 30 秒以内に抜けた）。30 分で抜けなければ ⚠️ を出して進む（launch は 2 本未満まで待つ）
for i in $(seq 60); do [ "$(njobs)" -ge 1 ] || break; sleep 30; done
[ "$(njobs)" -ge 1 ] && log "⚠️ 読み 71 の完走から 30 分たっても choreonoid_train が $(njobs) 本残っている（残留の疑い、Bug 26）。2 本未満の枠で進む"
log "読み 71 の 2 本が終わった。起動する HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1211b_armA.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1211b_armA.code.diff) 行を single_run/queue_1211b_armA.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RN=$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、この 4 本）"
while IFS=: read -r RUN CFG SEED SCALE; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$CFG" "$SEED" "$SCALE" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
