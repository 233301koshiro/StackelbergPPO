#!/bin/bash
# 系譜 9-380 の ② こぼさずに運ぶ・読み 80（2026-12-18 に登録、起動はユーザーの承認の後）: 4 本、300 epoch。
#   読み 74 の旋回 90°・15 kg（A 旋回 +45° → B 旋回 −45°）に、傾きの制約 tilt_max_deg=30 を足す。
#   運び始め（実行の段の始め）に鉛直だった先端の向きが 30° を超えて傾いたら、こぼれたとして話を終え、
#   残りの step をその時の距離の報酬で埋める。30° は「15 kg の水を入れた内径 30 cm・高さ 30 cm の容器」で水面が縁に届く傾き。
#   元は読み 74 の 15 kg 補正あり e2e_a1v_armA90_p15_fl_vp_nxag_zds。12-18 夕の決定（形の学習は最初から）で
#   design_start_ctrl_std を外す。補正なし _fz（robot_param_scale 0.0001）・形も最初から学ぶ補正あり _z × seed 0・1。
#   合否は scripts/judge_tilt_carry.py（best の全 5 話で、こぼれず最後まで続き、最後の 1 秒ずっと B から 35.5 mm 以内）。
#   ⭐ queue_1221_wall.sh（仕切り）が起動を終えてから、2 本の枠が空いたら起動する。先のキューは書き換えない。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1222_tilt.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
WAITQ="single_run/queue_1221_wall.log"
W80="reward_specs.tilt_max_deg=30"
SRC80=e2e_a1v_armA90_p15_fl_vp_nxag_zds
# RUN:SRC:XML:SCALE:SEED:EPOCH:EXTRA（XML が - なら元のまま。EXTRA は + を除いた追加の指定を ; で区切る、無ければ -）
PLAN="e2e_a1v_armA90_p15_tilt30_fl_vp_nxag_fz:$SRC80:-:0.0001:0:300:$W80
e2e_a1v_armA90_p15_tilt30_fl_vp_nxag_z:$SRC80:-:1:0:300:$W80
e2e_a1v_armA90_p15_tilt30_fl_s2_vp_nxag_fz:$SRC80:-:0.0001:1:300:$W80
e2e_a1v_armA90_p15_tilt30_fl_s2_vp_nxag_z:$SRC80:-:1:1:300:$W80"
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
  local X='^- +reward_specs.tilt_max_deg=\|^- xml_name=\|^- +robot_param_scale=\|^- max_epoch_num=\|^- min_batch_size=\|^- eval_batch_size=\|^- +design_start_ctrl_std=\|^- save_model_interval=\|^- seed='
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
  python3 -c "import sys,yaml;c=yaml.safe_load(open('single_run/$RUN/.hydra/config.yaml'))['reward_specs'];sys.exit(0 if c.get('tilt_max_deg')==30 and not c.get('virtual_obstacles') else 1)" \
    && log "✅ $RUN: tilt_max_deg=30 が設定に入った（仕切りは無い）" || log "⛔⛔ $RUN: 傾きの設定が期待と違う"
  p=$(grep -aoh '\[tilt\] ⭐ 傾きの制約を使う: [0-9.]*°' "$W" 2>/dev/null | head -1)
  [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 傾きの制約の行がワーカーのログに無い（$W）"
  if grep -aq 'suction_pick' single_run/$RUN/.hydra/overrides.yaml; then
    p=$(grep -aoh '\[suction\] ⭐ 仮想の吸盤を使う.*' "$W" 2>/dev/null | head -1)
    [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 吸盤の設定の行が無い（ワーカーのログ $W）"
  fi
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 系譜 9-380 の ② こぼさずに運ぶ（読み 80、4 本）のキューを始める HEAD=$(git rev-parse --short HEAD)。先のキューが起動を終えるのを待つ"
for f in $WAITQ; do until grep -aq "=== 起動が済んだ" $f 2>/dev/null; do sleep 120; done; done
log "先のキューが起動を終えた。2 本の枠が空いたら起動する HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1222_tilt.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1222_tilt.code.diff) 行を single_run/queue_1222_tilt.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RN=$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、この $(echo "$PLAN" | wc -l) 本）"
while IFS=: read -r RUN SRC XML SCALE SEED EP EXTRA; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$SRC" "$XML" "$SCALE" "$SEED" "$EP" "$EXTRA" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
