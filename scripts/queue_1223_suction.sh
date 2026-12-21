#!/bin/bash
# 系譜 9-380 の ① 吸盤で取りに行って運ぶ（読み 79）と ③ 動くコンベアから拾う（読み 81）の本番（2026-12-18 に、試運転の結果より前に書いた）:
#   8 本、300 epoch。① の 4 本 → ③ の 4 本。どちらも補正なし _fz（robot_param_scale 0.0001）・形も最初から学ぶ補正あり _z × seed 0・1。
#   元は試運転と同じスモーク smoke_suction_p15（出発 B 旋回 −45°・吸う点 P は A〔旋回 +45°〕の先端・目標 B・荷物 15 kg）。
#   design_start_ctrl_std・試運転のバッチの指定は外す（12-18 夕の決定: 形の学習は最初から）。
#   ③ は吸う点を P0=(0.4243, 0.7071, 0.8) に置き、A を通る接線に沿って v=(0.07071, −0.07071, 0) m/s（0.1 m/s）で流す（2.0 s で A を通る）。
#
#   ⭐ 吸う条件は、試運転 e2e_a1v_armA90_suc15_fl_vp_nxag_z_try30 の結果で、事前に決めた決まり（系譜 9-380「① の試運転」）どおりに選ぶ:
#     30 epoch までのワーカーのログ（[suction] 吸った話 n / N）で 1 話でも吸えていれば keep（1 cm・0.05 m/s のまま）、
#     0 話なら relax（3 cm・0.1 m/s）。起動の引数で必ずどちらかを指定する（指定が無ければ起動しない）。
#       bash scripts/queue_1223_suction.sh keep   または   bash scripts/queue_1223_suction.sh relax
#     relax の run は名前に r3 を付ける（suc15r3・conv15r3）。
#     ⭐ 12-21: 試運転で見えた数は全部 0（ワーカーのログ 0/100×4・epoch 30 の再生 0/5、先端と P の最小 58〜118 mm を 2〜3 m/s で通過）。
#       ユーザーが「本番の速さと距離の基準をもうちょい緩めよう」で 10 cm・0.5 m/s を選んだ（登録の 2 択の外）。引数 relax10、run 名に r10（suc15r10・conv15r10）
#       bash scripts/queue_1223_suction.sh relax10
#   合否: best の全 5 話で「吸った、かつ最後の 1 秒ずっと B から 35.5 mm 以内」（scripts/judge_suction_carry.py）。
#   ⭐ queue_1222_tilt.sh（こぼさずに運ぶ）が起動を終えてから、2 本の枠が空いたら起動する。先のキューは書き換えない。
set -u
MODE=${1:-}
case "$MODE" in
  keep)  RAD=0.01; SPD=0.05; TAG="";;
  relax) RAD=0.03; SPD=0.1;  TAG="r3";;
  relax10) RAD=0.10; SPD=0.5; TAG="r10";;   # 12-21 ユーザーの決定（登録の 2 択の外。系譜 9-380「① の試運転」の 12-21 の追記）
  *) echo "⛔ 引数に keep（試運転で 1 話でも吸えた）・relax（0 話）・relax10（12-21 のユーザーの決定）のどれかを指定する。決まりは系譜 9-380「① の試運転」"; exit 2;;
esac
cd /userdir/StackelbergPPO
Q=single_run/queue_1223_suction.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
WAITQ="single_run/queue_1222_tilt.log"
SRCS=smoke_suction_p15
CONV="reward_specs.suction_pick_vel=[0.07071,-0.07071,0]"
P1="[0.5657,0.5657,0.8]"
P3="[0.4243,0.7071,0.8]"
# RUN:SRC:XML:SCALE:SEED:EPOCH:EXTRA（XML が - なら元のまま。EXTRA は + を除いた追加の指定を ; で区切る、無ければ -）
# RUN:SRC:XML:SCALE:SEED:EPOCH:EXTRA:PICK（PICK は吸う点 P0。元の suction_pick をこれで置き換える）
PLAN="e2e_a1v_armA90_suc15${TAG}_fl_vp_nxag_fz:$SRCS:-:0.0001:0:300:-:$P1
e2e_a1v_armA90_suc15${TAG}_fl_vp_nxag_z:$SRCS:-:1:0:300:-:$P1
e2e_a1v_armA90_suc15${TAG}_fl_s2_vp_nxag_fz:$SRCS:-:0.0001:1:300:-:$P1
e2e_a1v_armA90_suc15${TAG}_fl_s2_vp_nxag_z:$SRCS:-:1:1:300:-:$P1
e2e_a1v_armA90_conv15${TAG}_fl_vp_nxag_fz:$SRCS:-:0.0001:0:300:$CONV:$P3
e2e_a1v_armA90_conv15${TAG}_fl_vp_nxag_z:$SRCS:-:1:0:300:$CONV:$P3
e2e_a1v_armA90_conv15${TAG}_fl_s2_vp_nxag_fz:$SRCS:-:0.0001:1:300:$CONV:$P3
e2e_a1v_armA90_conv15${TAG}_fl_s2_vp_nxag_z:$SRCS:-:1:1:300:$CONV:$P3"
launch(){ local RUN=$1 SRC=$2 XML=$3 SCALE=$4 SEED=$5 EP=$6 EXTRA=$7 PICK=$8
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔⛔ 元 $SRC の overrides か launch_env が無い。止まる"; return 1; fi
  if [ "$XML" != "-" ] && [ ! -f "assets/mujoco_envs/$XML.xml" ]; then log "⛔⛔ XML $XML が無い。止まる"; return 1; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS PID W XA p d
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml \
    | grep -v '^min_batch_size=\|^eval_batch_size=\|^+design_start_ctrl_std=\|^save_model_interval=' \
    | sed -E "s/^\+robot_param_scale=.*$/+robot_param_scale=$SCALE/; s/^max_epoch_num=.*$/max_epoch_num=$EP/; s/^seed=.*$/seed=$SEED/" | tr '\n' ' ')
  ARGS=$(echo "$ARGS" | sed -E "s/(^| )\+reward_specs\.suction_pick=[^ ]*/\1+reward_specs.suction_pick=$PICK/; s/(^| )\+reward_specs\.suction_radius=[^ ]*/\1+reward_specs.suction_radius=$RAD/; s/(^| )\+reward_specs\.suction_max_speed=[^ ]*/\1+reward_specs.suction_max_speed=$SPD/")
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
  local X='^- +reward_specs.suction_pick=\|^- +reward_specs.suction_pick_vel=\|^- +reward_specs.suction_radius=\|^- +reward_specs.suction_max_speed=\|^- xml_name=\|^- +robot_param_scale=\|^- max_epoch_num=\|^- min_batch_size=\|^- eval_batch_size=\|^- +design_start_ctrl_std=\|^- save_model_interval=\|^- seed='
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
  python3 - "$RUN" "$PICK" "$RAD" "$SPD" "$EXTRA" <<'PY' && log "✅ $RUN: 吸う点・吸う条件・流れの速さが設定に入った（$PICK・$RAD m・$SPD m/s）" || log "⛔⛔ $RUN: 吸盤の設定が期待と違う"
import sys, json, yaml
run, pick, rad, spd, extra = sys.argv[1:]
c = yaml.safe_load(open(f'single_run/{run}/.hydra/config.yaml'))['reward_specs']
vel = [0.07071, -0.07071, 0] if 'suction_pick_vel' in extra else None
ok = (c.get('suction_pick') == json.loads(pick) and float(c.get('suction_radius')) == float(rad)
      and float(c.get('suction_max_speed')) == float(spd) and float(c.get('suction_mass')) == 15.0
      and c.get('suction_pick_vel') == vel and c.get('tilt_max_deg') is None and not c.get('virtual_obstacles'))
print(c.get('suction_pick'), c.get('suction_radius'), c.get('suction_max_speed'), c.get('suction_mass'), c.get('suction_pick_vel'))
sys.exit(0 if ok else 1)
PY
  if grep -aq 'suction_pick' single_run/$RUN/.hydra/overrides.yaml; then
    p=$(grep -aoh '\[suction\] ⭐ 仮想の吸盤を使う.*' "$W" 2>/dev/null | head -1)
    [ -n "$p" ] && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 吸盤の設定の行が無い（ワーカーのログ $W）"
  fi
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 系譜 9-380 の ① 吸盤の本番（読み 79）と ③ コンベア（読み 81）、8 本のキューを始める（吸う条件 $MODE: $RAD m・$SPD m/s） HEAD=$(git rev-parse --short HEAD)。先のキューが起動を終えるのを待つ"
for f in $WAITQ; do until grep -aq "=== 起動が済んだ" $f 2>/dev/null; do sleep 120; done; done
log "先のキューが起動を終えた。2 本の枠が空いたら起動する HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1223_suction.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1223_suction.code.diff) 行を single_run/queue_1223_suction.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RN=$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、この $(echo "$PLAN" | wc -l) 本）"
while IFS=: read -r RUN SRC XML SCALE SEED EP EXTRA PICK; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$SRC" "$XML" "$SCALE" "$SEED" "$EP" "$EXTRA" "$PICK" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
