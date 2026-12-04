#!/bin/bash
# 縦型の R2 を、ギア比を上げると遅くなる損つきで学習する 6 本（系譜 9-372、事前登録 読み 69）。
#   12-04 午後、ユーザー「ギア比にマイナス要素をつけて形状の最適化をありにして、先端リンクの太さと長さとギア比に目をつけたら差が出るかも」→「1,2,3全部やる」。
# ⭐ なぜ: 9-351（費用なし）と 9-361（回転子の慣性 ∝ ギア比²）の両方で、ギア比はタスクで分かれなかった（上げるほど制御コストが下がる上げ得、9-360）。
#   実在のモータは減速比を上げると速度の上限が下がる。押しは先端の速さが要るので、この損を入れればギア比がタスクで分かれる理屈が立つ。
# ⭐ 表 4.3 のどの欄か: R2（タスクの要求が形態に反映されること、修論 4.4.2）。
# ⭐ 変える変数: 9-361 の縦型 6 本（*_ag）の起動行と launch_env をそのまま使い、CNOID_JOINT_MAX_VEL_GEAR_REF=150（9-367）を 1 つ足す。
#   速度の上限 ＝ 3.1416 × 150 / ギア比 rad/s。run 名は末尾 _ag → _agv。
#   ⚠️ もう 1 つの違い: 初期接触の門をカプセルで測る（CNOID_SELF_CONTACT_CAPS=1、12-04 から学習の既定、Bug 128）。6 本そろって同じ。
# ⭐ 順番: 荷物のキュー（queue_1202_payload_wide.sh）が起動を終えて抜けてから始める（キューの書き換えはしない）。
#
# ⭐⭐ 事前登録した読み 69（投入前の 12-04 午後に書いた。結果を見てから変えない。全文は系譜 9-372）:
#   69-1（主）: 関節 4 のギア比、到達 3 対 押し 3。a 範囲が重ならない / b 重なる。予想は押しが低い側。
#   69-2: 肘より先のリンク長（前腕・先端）。a 2 つとも重ならず押しが長い / b 片方 / c どちらも重なる。
#   69-3 記録: 関節 1〜3 のギア比・太さ・上腕・総リーチ・20 話の成功率・速度の上限にいる step の割合。
#   停止条件: exec_R_eps の跳び（Bug 129 の型）・箱が 1 step に 10 m/s 超・床・台座の ⛔⛔ → 判定の前に再生して見る。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1204_r2_agv.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
NEW_ENV="CNOID_JOINT_MAX_VEL_GEAR_REF=150"
# 到達と押しを同じ seed で組にして並べる（2 本ずつ並列で、組がそろって終わる）
PLAN="e2e_a1v_reach_phys_vp_ag:e2e_a1v_reach_phys_vp_agv
e2e_a1v_pusher_phys_vp_ag:e2e_a1v_pusher_phys_vp_agv
e2e_a1v_reach_phys_s2_ws_vp_ag:e2e_a1v_reach_phys_s2_ws_vp_agv
e2e_a1v_pusher_phys_s2_ws_vp_ag:e2e_a1v_pusher_phys_s2_ws_vp_agv
e2e_a1v_reach_phys_s3_vp_ag:e2e_a1v_reach_phys_s3_vp_agv
e2e_a1v_pusher_phys_s3_vp_ag:e2e_a1v_pusher_phys_s3_vp_agv"
RN="e2e_a1v_reach_phys_vp_agv e2e_a1v_pusher_phys_vp_agv e2e_a1v_reach_phys_s2_ws_vp_agv e2e_a1v_pusher_phys_s2_ws_vp_agv e2e_a1v_reach_phys_s3_vp_agv e2e_a1v_pusher_phys_s3_vp_agv"
# DRY=1 で起動行だけ出して抜ける（投入前の確かめ）
DRY=${DRY:-0}

launch(){ local SRC=$1 RUN=$2
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔ $SRC の overrides か launch_env が無い。飛ばす"; return 0; fi
  grep -q '^- cfg=pusher_tripo_v3_reallen_ag$' single_run/$SRC/.hydra/overrides.yaml || { log "⛔⛔ $SRC の cfg が想定外（*_ag でない）。飛ばす"; return 0; }
  local ARGS ENVS SEED PID W
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | tr '\n' ' ')
  SEED=$(sed -n 's/^- seed=//p' single_run/$SRC/.hydra/overrides.yaml | head -1)
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
  case " $ENVS " in *" CNOID_JOINT_MAX_VEL_GEAR_REF="*) log "⛔⛔ $SRC の launch_env に既に GEAR_REF がある。飛ばす"; return 0;; esac
  if [ "$DRY" = 1 ]; then log "[DRY] $RUN  元 $SRC  seed $SEED  env: $ENVS $NEW_ENV  args: $ARGS"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS $NEW_ENV \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  元 $SRC  seed $SEED  env: $ENVS $NEW_ENV  args: $ARGS"; sleep 60
  W=/tmp/cnoid_worker_${PID}_0.log
  local want="[$((1000*SEED+1)), $((1000*SEED+2)), $((1000*SEED+3)), $((1000*SEED+4))]" s d
  s=$(grep -ao 'ワーカーの乱数の種 \[[0-9, ]*\]' single_run/$RUN/stdout.log | head -1)
  case "$s" in *"$want"*) log "✅ $RUN: $s";; *) log "⛔⛔ $RUN: 種の行が期待（$want）と違う／無い: '$s'";; esac
  # 何に対して効いたか（⑤-3-2）: 速度の上限の行（関節ごとのギア比と上限）。grep -F で固定文字列を探す（queue_1204_nxagv_push_sub5.sh の正規表現は行があっても ⛔⛔ を出した）
  s=$(grep -aFh '速度の上限を減速比に反比例させる' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1 | cut -c1-300)
  [ -n "$s" ] && log "✅ $RUN: $s" || log "⛔⛔ $RUN: 「速度の上限を減速比に反比例させる」の行が無い"
  grep -q '"CNOID_JOINT_MAX_VEL_GEAR_REF": "150"' single_run/$RUN/launch_env.json 2>/dev/null && log "✅ $RUN: launch_env.json に GEAR_REF=150（再生も同じ上限で走る）" || log "⛔⛔ $RUN: launch_env.json に GEAR_REF=150 が無い"
  d=$(diff single_run/$SRC/.hydra/overrides.yaml single_run/$RUN/.hydra/overrides.yaml | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は元（$SRC）と同じ" || log "⛔⛔ $RUN: overrides が元と違う（diff $d 行）"
  d=$(python3 -c "import json;a=json.load(open('single_run/$SRC/launch_env.json'));b=json.load(open('single_run/$RUN/launch_env.json'));print(sorted(set(b.items())^set(a.items())))")
  log "launch_env の元との差: $d（期待: GEAR_REF=150 と SELF_CONTACT_CAPS=1 だけ）"
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の robot の指定が読まれていない警告がある"; fi
  return 0; }

log "=== 12-04 午後 縦型の R2 を速度の損つきで（系譜 9-372、読み 69）HEAD=$(git rev-parse --short HEAD) DRY=$DRY"
if [ "$DRY" = 1 ]; then
  while IFS=: read -r SRC RUN; do [ -n "$SRC" ] && launch "$SRC" "$RUN"; done <<< "$PLAN"
  exit 0
fi
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1204_r2_agv.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1204_r2_agv.code.diff) 行を single_run/queue_1204_r2_agv.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$RN" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、_agv の 6 本）"
log "荷物のキュー queue_1202_payload_wide.sh が起動を終えるのを待つ"
while pgrep -f "^bash scripts/queue_1202_payload_wide.sh" > /dev/null; do sleep 60; done
log "queue_1202_payload_wide.sh は起動を終えた。始める"
while IFS=: read -r SRC RUN; do
  [ -n "$SRC" ] || continue
  launch "$SRC" "$RUN" || break
done <<< "$PLAN"
log "=== 起動が済んだ（または止まった）"
