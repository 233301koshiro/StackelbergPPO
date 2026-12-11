#!/bin/bash
# 系譜 9-373 の読み 71（2026-12-11、ユーザー「全ておすすめで」）: 読み 70 の 70-2（15 kg・補正あり）は seed 1 が可動域の端に頼って除外され、
#   「補正すれば通る」が 1 seed だけになった。物理を変えずに seed 2 を足す（端を書き戻しにして学習し直す案は物理が変わるので採らない）。
#   同じ seed の対で比べるため、凍結（補正なし）も seed 2 を回す。2 本並列なので 1 本だけ回すのと所要時間は同じ（約 11 時間）。
#   元（雛形）・起動行・確かめる項目は queue_1209_payload_tiers.sh と同じ。変えるのは PLAN と名前だけ。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1211_payload_p15_s3.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
SRC=e2e_a1v_reach_p20_fl_z08_lt_s2_vp_nx
XML=e2e_a1v_phys_arm171
# RUN:CFG:SEED:SCALE
PLAN="e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx:pusher_tripo_v3_reallen_pay15_fixlen_nx:2:1
e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx_fz:pusher_tripo_v3_reallen_pay15_fixlen_nx:2:0.0001"
launch(){ local RUN=$1 CFG=$2 SEED=$3 SCALE=$4
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔⛔ 元 $SRC の overrides か launch_env が無い。止まる"; return 1; fi
  if [ ! -f "design_opt/cfg/$CFG.yml" ]; then log "⛔⛔ $CFG.yml が無い。飛ばす"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS PID W
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml \
    | sed -E "s/^cfg=.*$/cfg=$CFG/; s/^seed=.*$/seed=$SEED/; s/^\+robot_param_scale=.*$/+robot_param_scale=$SCALE/" | tr '\n' ' ')
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  元 $SRC  cfg $CFG  seed $SEED  robot_param_scale $SCALE  env: $ENVS  args: $ARGS"; sleep 60
  W=/tmp/cnoid_worker_${PID}_0.log
  local want="[$((1000*SEED+1)), $((1000*SEED+2)), $((1000*SEED+3)), $((1000*SEED+4))]" s p d
  s=$(grep -ao 'ワーカーの乱数の種 \[[0-9, ]*\]' single_run/$RUN/stdout.log | head -1)
  case "$s" in *"$want"*) log "✅ $RUN: $s";; *) log "⛔⛔ $RUN: 種の行が期待（$want）と違う／無い: '$s'";; esac
  p=$(grep -ao 'tick の前にトルクを絞って速度の上限を守る: [0-9]* 関節' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
  if [ -n "$p" ]; then log "✅ $RUN: $p"; else log "⛔⛔ $RUN: PRETICK の行が無い（ワーカー 0 のログ $W と stdout のどちらにも）"; fi
  p=$(grep -ao '可動域をトルクで掛ける: [0-9]* 関節' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
  if [ -n "$p" ]; then log "✅ $RUN: $p"; else log "⛔⛔ $RUN: 「可動域をトルクで掛ける」の行が無い"; fi
  # 元との差は cfg・seed・robot_param_scale の 3 行だけのはず
  d=$(diff <(grep -v '^- cfg=\|^- seed=\|^- +robot_param_scale=' single_run/$SRC/.hydra/overrides.yaml) <(grep -v '^- cfg=\|^- seed=\|^- +robot_param_scale=' single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は cfg・seed・robot_param_scale のほかは元（$SRC）と同じ" || log "⛔⛔ $RUN: overrides が cfg・seed・robot_param_scale のほかでも元と違う（diff $d 行）"
  grep -q "^- cfg=$CFG\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: cfg=$CFG" || log "⛔⛔ $RUN: cfg が $CFG でない"
  grep -q "^- +robot_param_scale=$SCALE\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: robot_param_scale=$SCALE" || log "⛔⛔ $RUN: robot_param_scale が $SCALE でない"
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in *"= $SCALE"*) log "✅ $RUN: 学習が読んだ $p";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が $SCALE でない／行が無い: '$p'";; esac
  p=$(sed -n 's/^ *payload_mass: *\([0-9.]*\).*/\1/p' design_opt/cfg/$CFG.yml); log "✅ $RUN: 荷物 ${p} kg（$CFG.yml）"
  grep -q '^ *ext_start:' design_opt/cfg/$CFG.yml && log "⛔⛔ $RUN: $CFG.yml に ext_start が残っている" || log "✅ $RUN: $CFG.yml に ext_start が無い"
  [ "$(grep -c -- '+env_specs.init_self_contact_caps=true' single_run/$RUN/.hydra/overrides.yaml)" = 1 ] && log "✅ $RUN: init_self_contact_caps=true が 1 つ" || log "⛔⛔ $RUN: init_self_contact_caps=true が無い・重複"
  python3 -c "import json,sys;l=lambda f:{k:v for k,v in json.load(open(f)).items() if k!='CNOID_SELF_CONTACT_CAPS'};sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は元と同じ" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の robot の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 読み 71（15 kg の seed 2、2 本）を始める HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1211_payload_p15_s3.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1211_payload_p15_s3.code.diff) 行を single_run/queue_1211_payload_p15_s3.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RN=$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、この 2 本）"
while IFS=: read -r RUN CFG SEED SCALE; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$CFG" "$SEED" "$SCALE" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
