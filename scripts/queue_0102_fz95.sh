#!/bin/bash
# 系譜 9-380 の読み 95（2027-01-02 に登録、ユーザー「いいよ」）: コンベアと仕切り 0.4 m を、補正なし（描いた形のまま）で、補正ありと同じ学び方で学ぶ。
#   コンベア: 荷物を止めて 300 epoch → 0.1 m/s で動かして 100 epoch（補正ありは読み 93）。
#   仕切り 0.4 m: 報酬の版 2 で 300 epoch → 版 3 で 100 epoch → 版 4 で 100 epoch（補正ありは読み 88 → 92 → 94）。
#   各 seed 0・1 の 2 系列、全部で 10 本。起動行は、補正ありの同じ段・同じ seed の run と同じで、違うのは
#   +robot_param_scale（1 → 0.0001）と、続きを学ぶ元（+restore_dir の _z → _fz）だけ。2 本ずつ同時に回す。
#   合否は各系列の最後の段の best だけを見る（コンベアは judge_suction_carry.py、仕切りは judge_virtual_wall.py）。
#   確かめだけ（起動しない）: bash scripts/queue_0102_fz95.sh dry
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_0102_fz95.log
B=e2e_a1v_armA90
# 補正ありの run（＝起動行の元）を、回す順に並べる。回す run の名前は末尾の _z を _fz に替えたもの
SRCS="${B}_conv15r10st_fl_vp_nxag_z ${B}_conv15r10st_fl_s2_vp_nxag_z
${B}_conv15r10ft_fl_vp_nxag_z ${B}_conv15r10ft_fl_s2_vp_nxag_z
${B}_p15_wall04top_fl_vp_nxag_z ${B}_p15_wall04top_fl_s2_vp_nxag_z
${B}_p15_wall04top10ft_fl_vp_nxag_z ${B}_p15_wall04top10ft_fl_s2_vp_nxag_z
${B}_p15_wall04endft_fl_vp_nxag_z ${B}_p15_wall04endft_fl_s2_vp_nxag_z"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
alive(){ ps -eo comm,args | awk '$1=="choreonoid"' | grep -qE "hydra\.run\.dir=single_run/$1( |\$)"; }
fz(){ echo "${1%_z}_fz"; }
args_for(){ sed -n 's/^- //p' single_run/$1/.hydra/overrides.yaml \
  | sed -E 's/^\+robot_param_scale=1$/+robot_param_scale=0.0001/; s#^(\+restore_dir=.*)_z$#\1_fz#'; }   # 1 行に 1 つ
from_of(){ args_for "$1" | sed -n 's#^+restore_dir=single_run/##p'; }
envs(){ python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$1/launch_env.json')).items()))"; }
for SRC in $SRCS; do
  for f in single_run/$SRC/.hydra/overrides.yaml single_run/$SRC/launch_env.json; do [ -f "$f" ] || { echo "⛔⛔ $f が無い。起動しない"; exit 1; }; done
  n=$(args_for "$SRC" | grep -cx '+robot_param_scale=0.0001'); [ "$n" -eq 1 ] || { echo "⛔⛔ $SRC: 補正なしへの置き換えが $n 件。起動しない"; exit 1; }
done
if [ "${1:-}" = "dry" ]; then
  for SRC in $SRCS; do echo "== $(fz "$SRC")（$SRC との差）"; diff <(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml) <(args_for "$SRC"); args_for "$SRC" | grep -E '^(seed|max_epoch_num)=' | tr '\n' ' '; echo; done
  exit 0
fi
launch(){ local SRC=$1 RUN FROM PID d p AV X ENVS; local -a ARGS
  RUN=$(fz "$SRC"); FROM=$(from_of "$SRC")
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ -n "$FROM" ]; then
    log "$RUN: 前の段 $FROM の完走を待つ"
    until grep -aq 'training done!' single_run/$FROM/log/log_train.txt 2>/dev/null; do
      if ! alive "$FROM"; then sleep 60; grep -aq 'training done!' single_run/$FROM/log/log_train.txt 2>/dev/null || { log "⛔⛔ 前の段 $FROM が完走せずに止まっている。$RUN を飛ばす"; return 0; }; fi
      sleep 60; done
    [ -f "single_run/$FROM/models/best.p" ] || { log "⛔⛔ 前の段 $FROM に best.p が無い。$RUN を飛ばす"; return 0; }
  fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mapfile -t ARGS < <(args_for "$SRC"); ENVS=$(envs "$SRC")
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    "${ARGS[@]}" hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  HEAD $(git rev-parse --short HEAD)  起動行の元 $SRC  続きの元 ${FROM:--}  env: $ENVS  args: ${ARGS[*]}"; sleep 240
  X='^- +robot_param_scale=\|^- +restore_dir='
  d=$(diff <(grep -v "$X" single_run/$SRC/.hydra/overrides.yaml) <(grep -v "$X" single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は補正の有無と続きの元のほかは補正ありと同じ" || log "⛔⛔ $RUN: overrides がほかでも補正ありと違う（diff $d 行）"
  p=$(grep -aho 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in "robot_param_scale = 0.0001"|"robot_param_scale = 1e-4"|"robot_param_scale = 1e-04") log "✅ $RUN: 学習が読んだ $p（補正なし）";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が 0.0001 でない／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は補正ありと同じ" || log "⛔⛔ $RUN: launch_env.json が補正ありと違う"
  if [ -n "$FROM" ]; then
    p=$(grep -a 'loading model from checkpoint' single_run/$RUN/log/log_train.txt 2>/dev/null | tail -1)
    case "$p" in *"single_run/$FROM/models/best.p"*) log "✅ $RUN: 前の段の best を読んだ";; *) log "⛔⛔ $RUN: 前の段の best を読んだ行が無い: '$p'";; esac
    for p in 'best の報酬を引き継がない' '収益の正規化の統計を読んだ' 'オプティマイザの状態を読んだ'; do
      grep -aq "$p" single_run/$RUN/log/log_train.txt && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 「$p」の行が無い"; done
  fi
  case "$RUN" in
    *conv15r10*) p='吸着点が動く';;
    *wall04endft*) p='仕切りに触れたら不達成として話を終え';;
    *) p='';; esac
  if [ -n "$p" ]; then grep -aqs "$p" single_run/$RUN/stdout.log /tmp/cnoid_worker_${PID}_*.log && log "✅ $RUN: env の「$p」の行がある" || log "⛔⛔ $RUN: env の「$p」の行が無い"; fi
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 系譜 9-380 の読み 95（コンベアと仕切り 0.4 m の補正なし、補正ありと同じ学び方、10 本）のキューを始める HEAD=$(git rev-parse --short HEAD)。学習中が 2 本未満になったら起動する"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_0102_fz95.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_0102_fz95.code.diff) 行を single_run/queue_0102_fz95.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$(for SRC in $SRCS; do fz "$SRC"; done | tr '\n' ' ')" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、読み 95 の 10 本）"
for SRC in $SRCS; do launch "$SRC" < /dev/null || break; done
log "=== 起動が済んだ（または止まった）"
