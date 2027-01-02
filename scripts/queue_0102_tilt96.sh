#!/bin/bash
# 系譜 9-380 の読み 96（2027-01-02 に登録、ユーザー「いいよ」）: こぼさずに運ぶを、荷物 10 kg・補正なし（描いた形のまま）で学ぶ。
#   1 段目: 傾きの制約なしで 300 epoch → 2 段目: 1 段目の best から、傾きの制約（30°）を足して 100 epoch。seed 0・1 の 2 系列、全部で 4 本。
#   起動行は、15 kg の補正なし（読み 90 の _fz）の同じ段・同じ seed の run と同じで、違うのは cfg（荷物 15 → 10 kg）と、続きの元（自分の 1 段目）だけ。
#   合否は 2 段目の best だけを judge_tilt_carry.py で見る。
#   順番: 読み 95 のキューが起動を終えてから、2 本の枠が空いたら起動する。先のキューは止めない・書き換えない。
#   確かめだけ（起動しない）: bash scripts/queue_0102_tilt96.sh dry
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_0102_tilt96.log
WAITQ=single_run/queue_0102_fz95.log
B=e2e_a1v_armA90
# 15 kg の補正なしの run（＝起動行の元）を、回す順に並べる。回す run の名前は _p15_ を _p10_ に替えたもの
SRCS="${B}_p15_fl_vp_nxag_fz ${B}_p15_fl_s2_vp_nxag_fz
${B}_p15_tilt30ft_fl_vp_nxag_fz ${B}_p15_tilt30ft_fl_s2_vp_nxag_fz"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
alive(){ ps -eo comm,args | awk '$1=="choreonoid"' | grep -qE "hydra\.run\.dir=single_run/$1( |\$)"; }
p10(){ echo "${1/_p15_/_p10_}"; }
args_for(){ sed -n 's/^- //p' single_run/$1/.hydra/overrides.yaml \
  | sed -E 's/^cfg=pusher_tripo_v3_reallen_pay15_fixlen_nxag$/cfg=pusher_tripo_v3_reallen_pay10_fixlen_nxag/; s#^(\+restore_dir=.*)_p15_#\1_p10_#'; }   # 1 行に 1 つ
from_of(){ args_for "$1" | sed -n 's#^+restore_dir=single_run/##p'; }
envs(){ python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$1/launch_env.json')).items()))"; }
for SRC in $SRCS; do
  for f in single_run/$SRC/.hydra/overrides.yaml single_run/$SRC/launch_env.json; do [ -f "$f" ] || { echo "⛔⛔ $f が無い。起動しない"; exit 1; }; done
  n=$(args_for "$SRC" | grep -cx 'cfg=pusher_tripo_v3_reallen_pay10_fixlen_nxag\|+robot_param_scale=0.0001'); [ "$n" -eq 2 ] || { echo "⛔⛔ $SRC: 荷物 10 kg の cfg と補正なしの指定がそろわない（$n 件）。起動しない"; exit 1; }
done
if [ "${1:-}" = "dry" ]; then
  for SRC in $SRCS; do echo "== $(p10 "$SRC")（$SRC との差）"; diff <(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml) <(args_for "$SRC"); args_for "$SRC" | grep -E '^(seed|max_epoch_num)=' | tr '\n' ' '; echo; done
  exit 0
fi
launch(){ local SRC=$1 RUN FROM PID d p AV X ENVS; local -a ARGS
  RUN=$(p10 "$SRC"); FROM=$(from_of "$SRC")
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
  X='^- cfg=\|^- +restore_dir='
  d=$(diff <(grep -v "$X" single_run/$SRC/.hydra/overrides.yaml) <(grep -v "$X" single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は荷物の cfg と続きの元のほかは 15 kg と同じ" || log "⛔⛔ $RUN: overrides がほかでも 15 kg と違う（diff $d 行）"
  p=$(grep -aho 'robot_param_scale = [0-9.e-]*' single_run/$RUN/log/log_train.txt single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$p" in "robot_param_scale = 0.0001"|"robot_param_scale = 1e-4"|"robot_param_scale = 1e-04") log "✅ $RUN: 学習が読んだ $p（補正なし）";; *) log "⛔⛔ $RUN: 学習が読んだ robot_param_scale が 0.0001 でない／行が無い: '$p'";; esac
  python3 -c "import json,sys;l=lambda f:json.load(open(f));sys.exit(l(sys.argv[1])!=l(sys.argv[2]))" single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は 15 kg と同じ" || log "⛔⛔ $RUN: launch_env.json が 15 kg と違う"
  if [ -n "$FROM" ]; then
    p=$(grep -a 'loading model from checkpoint' single_run/$RUN/log/log_train.txt 2>/dev/null | tail -1)
    case "$p" in *"single_run/$FROM/models/best.p"*) log "✅ $RUN: 前の段の best を読んだ";; *) log "⛔⛔ $RUN: 前の段の best を読んだ行が無い: '$p'";; esac
    for p in 'best の報酬を引き継がない' '収益の正規化の統計を読んだ' 'オプティマイザの状態を読んだ'; do
      grep -aq "$p" single_run/$RUN/log/log_train.txt && log "✅ $RUN: $p" || log "⛔⛔ $RUN: 「$p」の行が無い"; done
  fi
  python3 - "$RUN" "$FROM" <<'PY' && log "✅ $RUN: 荷物 10 kg、傾きの制約は段のとおり（1 段目は無し、2 段目は 30°・start）" || log "⛔⛔ $RUN: 荷物か傾きの設定が期待と違う"
import sys, yaml
c = yaml.safe_load(open(f'single_run/{sys.argv[1]}/.hydra/config.yaml'))
pay = yaml.safe_load(open(f"design_opt/cfg/{c['cfg']}.yml"))['robot'].get('payload_mass')   # 荷物は cfg の yml にだけあり、config.yaml には無い
got = (pay, c['reward_specs'].get('tilt_max_deg'), c['reward_specs'].get('tilt_spill_fill'))
print(got)
sys.exit(0 if got == ((10, 30, 'start') if sys.argv[2] else (10, None, None)) else 1)
PY
  if [ -n "$FROM" ]; then grep -aqs '傾きの制約を使う' single_run/$RUN/stdout.log /tmp/cnoid_worker_${PID}_*.log && log "✅ $RUN: env の「傾きの制約を使う」の行がある" || log "⛔⛔ $RUN: env の「傾きの制約を使う」の行が無い"; fi
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の指定が読まれていない警告がある"; fi
  return 0; }
log "=== 系譜 9-380 の読み 96（こぼさずに運ぶ・荷物 10 kg・補正なし、4 本）のキューを始める HEAD=$(git rev-parse --short HEAD)。読み 95 のキューが起動を終えるのを待つ"
until grep -aq "=== 起動が済んだ" $WAITQ 2>/dev/null; do
  if ! pgrep -f "^bash scripts/queue_0102_fz95.sh" > /dev/null; then sleep 5; grep -aq "=== 起動が済んだ" $WAITQ || { log "⛔⛔ 読み 95 のキューが終わりの行を書かずに消えた。起動せずに止まる"; exit 1; }; fi
  sleep 120; done
log "読み 95 のキューが起動を終えた。2 本の枠が空いたら起動する HEAD=$(git rev-parse --short HEAD)"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_0102_tilt96.code.diff
cp design_opt/cfg/pusher_tripo_v3_reallen_pay10_fixlen_nxag.yml single_run/queue_0102_tilt96.cfg.yml   # この cfg が未コミットのまま始まっても中身が残るように
log "コードの未コミットの差分 $(wc -l < single_run/queue_0102_tilt96.code.diff) 行を single_run/queue_0102_tilt96.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$(for SRC in $SRCS; do p10 "$SRC"; done | tr '\n' ' ')" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、読み 96 の 4 本）"
for SRC in $SRCS; do launch "$SRC" < /dev/null || break; done
log "=== 起動が済んだ（または止まった）"
