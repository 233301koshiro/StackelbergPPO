#!/bin/bash
# 系譜 9-380 の読み 83（2026-12-21 深夜に登録）: 仕切りの高さだけを 1.0 → 0.4 m に下げた補正あり 2 本（300 epoch）を、
#   こぼさずに運ぶ（読み 80）の seed 1 の 2 本の前に回す（ユーザー「0.4 m で補正ありだけ、tilt seed1 の前に入れて」）。
#   読み 80 のキュー queue_1222_tilt.sh は seed 0 の 2 本を起動した後に止め、seed 1 の 2 本の起動はこのキューが引き継ぐ
#   （起動の手順・確かめは queue_1222_tilt.sh と同じ）。最後に queue_1222_tilt.log へ「=== 起動が済んだ」を書き、
#   それを待っている queue_1223_suction.sh を進める。
#   仕切りの 2 本は読み 82 の補正あり _z と同じで、virtual_obstacles の高さだけ 0.4。合否は scripts/judge_virtual_wall.py。
#   ⭐ 先のキューを待たない。2 本の枠が空いたら起動する。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1222b_wall04.log
QT=single_run/queue_1222_tilt.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
W83="reward_specs.virtual_obstacles=[[0.15,-0.025,0.0,1.15,0.025,0.4]];reward_specs.obstacle_link_radius=true;reward_specs.obstacle_sweep=8;reward_specs.obstacle_penalty_scale=1.0"
W80="reward_specs.tilt_max_deg=30"
SRC=e2e_a1v_armA90_p15_fl_vp_nxag_zds
# RUN:SRC:XML:SCALE:SEED:EPOCH:EXTRA（XML が - なら元のまま。EXTRA は + を除いた追加の指定を ; で区切る、無ければ -）
PLAN="e2e_a1v_armA90_p15_wall04_fl_vp_nxag_z:$SRC:-:1:0:300:$W83
e2e_a1v_armA90_p15_wall04_fl_s2_vp_nxag_z:$SRC:-:1:1:300:$W83
e2e_a1v_armA90_p15_tilt30_fl_s2_vp_nxag_fz:$SRC:-:0.0001:1:300:$W80
e2e_a1v_armA90_p15_tilt30_fl_s2_vp_nxag_z:$SRC:-:1:1:300:$W80"
launch(){ local RUN=$1 SRC=$2 XML=$3 SCALE=$4 SEED=$5 EP=$6 EXTRA=$7
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔⛔ 元 $SRC の overrides か launch_env が無い。止まる"; return 1; fi
  if [ "$XML" != "-" ] && [ ! -f "assets/mujoco_envs/$XML.xml" ]; then log "⛔⛔ XML $XML が無い。止まる"; return 1; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS PID W XA p d
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml \
    | grep -v '^min_batch_size=\|^eval_batch_size=\|^+design_start_ctrl_std=\|^save_model_interval=' \
    | sed -E "s/^\+robot_param_scale=.*$/+robot_param_scale=$SCALE/; s/^max_epoch_num=.*$/max_epoch_num=$EP/; s/^seed=.*$/seed=$SEED/" | tr '\n' ' ')
  [ "$XML" != "-" ] && ARGS=$(echo "$ARGS" | sed -E "s/(^| )xml_name=[^ ]*/\1xml_name=$XML/")
  XA=""; [ "$EXTRA" != "-" ] && XA=$(echo "$EXTRA" | tr ';' '\n' | sed 's/^/+/' | tr '\n' ' ')
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS $XA hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  元 $SRC  xml $XML  robot_param_scale $SCALE  seed $SEED  epoch $EP  追加 $XA  env: $ENVS  args: $ARGS"; sleep 240
  W=/tmp/cnoid_worker_${PID}_0.log
  local X='^- +reward_specs.tilt_max_deg=\|^- +reward_specs.virtual_obstacles=\|^- +reward_specs.obstacle_link_radius=\|^- +reward_specs.obstacle_sweep=\|^- +reward_specs.obstacle_penalty_scale=\|^- xml_name=\|^- +robot_param_scale=\|^- max_epoch_num=\|^- min_batch_size=\|^- eval_batch_size=\|^- +design_start_ctrl_std=\|^- save_model_interval=\|^- seed='
  d=$(diff <(grep -v "$X" single_run/$SRC/.hydra/overrides.yaml) <(grep -v "$X" single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は決めた行のほかは元（$SRC）と同じ" || log "⛔⛔ $RUN: overrides がほかでも元と違う（diff $d 行）"
  if [ "$XML" != "-" ]; then
    grep -q "^- xml_name=$XML\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: xml_name=$XML" || log "⛔⛔ $RUN: xml_name が $XML でない"
    p=$(grep -aoh 'gear="[0-9.]*"' assets/mujoco_envs/$XML.xml | sort | uniq -c | tr '\n' ' ')
    log "   $XML のギア比: $p"
  fi
  grep -q "^- seed=$SEED\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: seed=$SEED" || log "⛔⛔ $RUN: seed が $SEED でない"
  grep -q "^- max_epoch_num=$EP\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=$EP" || log "⛔⛔ $RUN: max_epoch_num が $EP でない"
  grep -q '^- min_batch_size=\|^- eval_batch_size=' single_run/$RUN/.hydra/overrides.yaml && log "⛔⛔ $RUN: 試運転のバッチの指定が残っている" || log "✅ $RUN: バッチは既定（50000・10000）"
  grep -aq '形の学習を待つ' single_run/$RUN/log/log_train.txt && log "⛔⛔ $RUN: 待たせない run なのに形の学習を待っている" || log "✅ $RUN: 形の学習を待たない"
  p=$(grep -ao 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in *"= $SCALE"*) log "✅ $RUN: 学習が読んだ $p";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が $SCALE でない／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は元と同じ" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  if [ "$EXTRA" = "$W83" ]; then
    python3 - "$RUN" <<'PY' && log "✅ $RUN: 仕切り（高さ 0.4）・太さ・途中の姿勢・減点の係数が設定に入った（傾きの制約は無い）" || log "⛔⛔ $RUN: 仕切りの設定が期待と違う"
import sys, yaml
c = yaml.safe_load(open(f'single_run/{sys.argv[1]}/.hydra/config.yaml'))['reward_specs']
ok = (c.get('virtual_obstacles') == [[0.15, -0.025, 0.0, 1.15, 0.025, 0.4]] and c.get('obstacle_link_radius') is True
      and c.get('obstacle_sweep') == 8 and float(c.get('obstacle_penalty_scale', 0)) == 1.0 and c.get('tilt_max_deg') is None)
print(c.get('virtual_obstacles'), c.get('obstacle_link_radius'), c.get('obstacle_sweep'), c.get('obstacle_penalty_scale'), c.get('tilt_max_deg'))
sys.exit(0 if ok else 1)
PY
  else
    python3 -c "import sys,yaml;c=yaml.safe_load(open('single_run/$RUN/.hydra/config.yaml'))['reward_specs'];sys.exit(0 if c.get('tilt_max_deg')==30 and not c.get('virtual_obstacles') else 1)" \
      && log "✅ $RUN: tilt_max_deg=30 が設定に入った（仕切りは無い）" || log "⛔⛔ $RUN: 傾きの設定が期待と違う"
    p=$(grep -aoh '\[tilt\] ⭐ 傾きの制約を使う: [0-9.]*°' "$W" 2>/dev/null | head -1)
    [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 傾きの制約の行がワーカーのログに無い（$W）"
  fi
  if grep -aq 'suction_pick' single_run/$RUN/.hydra/overrides.yaml; then
    p=$(grep -aoh '\[suction\] ⭐ 仮想の吸盤を使う.*' "$W" 2>/dev/null | head -1)
    [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 吸盤の設定の行が無い（ワーカーのログ $W）"
  fi
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 系譜 9-380 の読み 83（仕切り 0.4 m の補正あり 2 本）→ 読み 80 の seed 1 の 2 本のキューを始める HEAD=$(git rev-parse --short HEAD)。先のキューは待たない"
if pgrep -f "^bash scripts/queue_1222_tilt.sh" > /dev/null; then
  log "⛔⛔ queue_1222_tilt.sh がまだ動いている（seed 1 を二重に起動しうる）。止めてから起動し直す"; exit 1
fi
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1222b_wall04.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1222b_wall04.code.diff) 行を single_run/queue_1222b_wall04.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="e2e_a1v_armA90_p15_wall04_fl_vp_nxag_z e2e_a1v_armA90_p15_wall04_fl_s2_vp_nxag_z" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、仕切り 0.4 m の 2 本。読み 80 の seed 1 の 2 本は PID 32641 が既に受け持つ）"
while IFS=: read -r RUN SRC XML SCALE SEED EP EXTRA; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$SRC" "$XML" "$SCALE" "$SEED" "$EP" "$EXTRA" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
echo "[$(date '+%m-%d %H:%M:%S')] === 起動が済んだ（queue_1222b_wall04.sh が読み 80 の seed 1 の 2 本を引き継いで起動した。または止まった。詳細は single_run/queue_1222b_wall04.log）" >> $QT
