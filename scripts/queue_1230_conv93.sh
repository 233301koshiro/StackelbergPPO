#!/bin/bash
# 系譜 9-380 の読み 93（2026-12-30 に登録、ユーザー「いいよ」）: コンベアから拾って 15 kg を運ぶ課題を 2 段で学ぶ。
#   1 段目: 荷物をコンベアの最初の位置に止めたまま 300 epoch。速さを 0 でなく 1e-9 m/s にするのは、方策に見せる入力を 2 段目と同じ
#     （吸う点 − 先端）にするため（0 だと、退避した箱 − 先端が入る。12-30 の確かめ）。
#   2 段目: 1 段目の best から、荷物を 0.1 m/s で動かして 100 epoch。補正ありの 2 本（seed 0・1）。
#   起動行は読み 81 の補正あり（同じ seed）と同じで、違うのは 1 段目の速さ、2 段目の学習量（300 → 100）と続きの指定だけ。続け方は読み 90 の 2 段目と同じ。
#   合否は 2 段目の best だけを judge_suction_carry.py で見る（全 5 話で、吸った、かつ最後の 1 秒ずっと B から 35.5 mm 以内）。
#   順番: 学習中が 2 本未満になったら起動する。学習中の run（読み 92）は止めない。
#   確かめだけ（起動しない）: bash scripts/queue_1230_conv93.sh dry
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1230_conv93.log
V0='[1.0e-9,0.0,0.0]'
# RUN:SRC:FROM:SEED:EPOCH（SRC は起動行の元＝読み 81 の補正あり、FROM は続きを学ぶ元。- なら最初から＝1 段目）
S0=e2e_a1v_armA90_conv15r10_fl_vp_nxag_z; S1=e2e_a1v_armA90_conv15r10_fl_s2_vp_nxag_z
A0=e2e_a1v_armA90_conv15r10st_fl_vp_nxag_z; A1=e2e_a1v_armA90_conv15r10st_fl_s2_vp_nxag_z
PLAN="$A0:$S0:-:0:300
$A1:$S1:-:1:300
e2e_a1v_armA90_conv15r10ft_fl_vp_nxag_z:$S0:$A0:0:100
e2e_a1v_armA90_conv15r10ft_fl_s2_vp_nxag_z:$S1:$A1:1:100"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
alive(){ ps -eo comm,args | awk '$1=="choreonoid"' | grep -qE "hydra\.run\.dir=single_run/$1( |\$)"; }
args_for(){ local SRC=$1 FROM=$2 EP=$3   # 1 行に 1 つ
  sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | sed -E "s/^max_epoch_num=.*$/max_epoch_num=$EP/" \
    | if [ "$FROM" = "-" ]; then sed -E "s/^\+reward_specs\.suction_pick_vel=.*$/+reward_specs.suction_pick_vel=$V0/"; else cat; fi
  [ "$FROM" = "-" ] || printf '%s\n' "+resume_reset_best=1" "+restore_dir=single_run/$FROM" "epoch=best"; }
envs(){ python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$1/launch_env.json')).items()))"; }
while IFS=: read -r RUN SRC FROM SEED EP; do
  for f in single_run/$SRC/.hydra/overrides.yaml single_run/$SRC/launch_env.json; do [ -f "$f" ] || { echo "⛔⛔ $f が無い。起動しない"; exit 1; }; done
  grep -q "^- seed=$SEED\$" single_run/$SRC/.hydra/overrides.yaml || { echo "⛔⛔ $RUN: 元の seed が $SEED でない。起動しない"; exit 1; }
done <<< "$PLAN"
if [ "${1:-}" = "dry" ]; then
  while IFS=: read -r RUN SRC FROM SEED EP; do echo "== $RUN（読み 81 の $SRC との差）"; diff <(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml) <(args_for "$SRC" "$FROM" "$EP"); done <<< "$PLAN"
  exit 0
fi
launch(){ local RUN=$1 SRC=$2 FROM=$3 SEED=$4 EP=$5 PID d p AV X ENVS; local -a ARGS
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ "$FROM" != "-" ]; then
    log "$RUN: 1 段目 $FROM の完走を待つ"
    until grep -aq 'training done!' single_run/$FROM/log/log_train.txt 2>/dev/null; do
      if ! alive "$FROM"; then sleep 60; grep -aq 'training done!' single_run/$FROM/log/log_train.txt 2>/dev/null || { log "⛔⛔ 1 段目 $FROM が完走せずに止まっている。$RUN を飛ばす"; return 0; }; fi
      sleep 60; done
    [ -f "single_run/$FROM/models/best.p" ] || { log "⛔⛔ 1 段目 $FROM に best.p が無い（点が −1000 を超えなかった。Bug 141）。$RUN を飛ばす"; return 0; }
  fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mapfile -t ARGS < <(args_for "$SRC" "$FROM" "$EP"); ENVS=$(envs "$SRC")
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    "${ARGS[@]}" hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  HEAD $(git rev-parse --short HEAD)  起動行の元 $SRC  続きの元 $FROM  seed $SEED  epoch $EP  env: $ENVS  args: ${ARGS[*]}"; sleep 240
  X='^- max_epoch_num=\|^- +reward_specs.suction_pick_vel=\|^- +resume_reset_best=\|^- +restore_dir=\|^- epoch='
  d=$(diff <(grep -v "$X" single_run/$SRC/.hydra/overrides.yaml) <(grep -v "$X" single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は決めた行のほかは読み 81 と同じ" || log "⛔⛔ $RUN: overrides がほかでも読み 81 と違う（diff $d 行）"
  if [ "$FROM" != "-" ]; then
    p=$(grep -a 'loading model from checkpoint' single_run/$RUN/log/log_train.txt 2>/dev/null | tail -1)
    case "$p" in *"single_run/$FROM/models/best.p"*) log "✅ $RUN: 1 段目の best を読んだ";; *) log "⛔⛔ $RUN: 1 段目の best を読んだ行が無い: '$p'";; esac
    for p in 'best の報酬を引き継がない' '収益の正規化の統計を読んだ' 'オプティマイザの状態を読んだ'; do
      grep -aq "$p" single_run/$RUN/log/log_train.txt && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 「$p」の行が無い"; done
  fi
  grep -q "^- seed=$SEED\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: seed=$SEED" || log "⛔⛔ $RUN: seed が $SEED でない"
  grep -q "^- max_epoch_num=$EP\$" single_run/$RUN/.hydra/overrides.yaml && log "✅ $RUN: max_epoch_num=$EP" || log "⛔⛔ $RUN: max_epoch_num が $EP でない"
  p=$(grep -aho 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  [ "$p" = "robot_param_scale = 1" ] || [ "$p" = "robot_param_scale = 1.0" ] && log "✅ $RUN: 学習が読んだ $p（補正あり）" || log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が 1 でない／行が無い: '$p'"
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は読み 81 と同じ" || log "⛔⛔ $RUN: launch_env.json が読み 81 と違う"
  python3 - "$RUN" "$FROM" <<'PY' && log "✅ $RUN: 吸う点の位置と速さが段のとおり（1 段目は 1e-9、2 段目は 0.1 m/s）" || log "⛔⛔ $RUN: 吸う点の設定が期待と違う"
import sys, yaml
c = yaml.safe_load(open(f'single_run/{sys.argv[1]}/.hydra/config.yaml'))['reward_specs']
v = [float(x) for x in c['suction_pick_vel']]
want = [1e-9, 0.0, 0.0] if sys.argv[2] == '-' else [0.07071, -0.07071, 0.0]
print(c['suction_pick'], v)
sys.exit(0 if v == want and [float(x) for x in c['suction_pick']] == [0.4243, 0.7071, 0.8] else 1)
PY
  grep -aqs '吸着点が動く' single_run/$RUN/stdout.log /tmp/cnoid_worker_${PID}_*.log && log "✅ $RUN: 方策に見せる入力はコンベアの形（「吸着点が動く」の行がある）" || log "⛔⛔ $RUN: 「吸着点が動く」の行が無い（入力が吸盤の形の疑い）"
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 系譜 9-380 の読み 93（コンベア・止めた荷物 300 epoch → 動かして 100 epoch、補正あり 2 seed、4 本）のキューを始める HEAD=$(git rev-parse --short HEAD)。学習中が 2 本未満になったら起動する"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1230_conv93.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1230_conv93.code.diff) 行を single_run/queue_1230_conv93.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$(echo "$PLAN" | cut -d: -f1 | tr '\n' ' ')" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、読み 93 の 4 本）"
while IFS=: read -r RUN SRC FROM SEED EP; do
  [ -n "$RUN" ] || continue
  launch "$RUN" "$SRC" "$FROM" "$SEED" "$EP" < /dev/null || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
