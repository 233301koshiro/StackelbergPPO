#!/bin/bash
# 実在に近づけた設計空間＋駆動の模型（9-362・9-367、cfg *_nxag ＋ CNOID_PIPE_WALL・CNOID_JOINT_MAX_VEL_GEAR_REF）の seed 1・2 を足す 8 本。
#   読み 62-1 b（押し）と 62-2 b（到達）の事前の表の次の手「seed 1・2 を足して帯で見る」（12-01 夜、ユーザー「8 本とも足す」「seed をばねの箱の前に」）。
# ⭐ 表 4.3 のどの欄か: R2（到達と押しで形の順位が逆）の順位が、直した設計空間でも 3 seed の帯で保たれるか。保たれなければ修論の数値の全面の取り直しを決める（研究方針「キューへの投入の優先度」の核）。
# ⭐ 元は修論の帯を作った seed 1・2 の run（押しは 9-351 の取り直し `_s2_ws_vp`・`_s3_vp`、到達は `_s2_ws`・`_s3`）。どれも seed 0 の元と、seed 以外の起動行・launch_env が同じ（12-01 夜に diff で確かめた）。
#   変えるのは 9-362 と同じ 2 か所（cfg を *_nxag に、起動行に CNOID_PIPE_WALL=0.002・CNOID_JOINT_MAX_VEL_GEAR_REF=150）。起動の後の確かめも 9-362 と同じ。
# ⭐ 順番: E1（queue_1127d_box_offaxis.sh）が 8 本を起動し終えて抜けてから始める。ばねの箱（queue_1127c_spring_box_nxag.sh）はこのキューが抜けるまで待つ（そちらに 1 行足した）。
#
# ⭐⭐ 事前登録した読み 62 の続き（12-01 夜、投入前。結果を見てから変えない。全文は系譜 9-362）:
#   量: best のエピソード報酬の 3 seed の帯（seed 0 は既にある `*_nxagv`）。
#   62-4 押し: a 長腕の帯が中腕の帯より完全に上（重ならない）/ b 重なる / c 中腕が上。
#   62-5 到達: a 中腕の帯が長腕の帯より完全に上（報酬は大きいほど良い）/ b 重なる / c 長腕が上。あわせて 6 本とも最後の誤差 < 10 mm（5 話）か。
#   62-6 記録のみ: 各形の新しい帯が元の帯（押し 中腕 [8.38, 8.63]・長腕 [25.15, 40.31]、到達 中腕 [-1.85, -1.64]・長腕 [-9.68, -7.71]）と重なるか、学習したギア比。
#   書くこと: 62-4 a かつ 62-5 a なら「直した設計空間と駆動の模型でも、3 seed の帯で到達と押しの順位は元と同じ」。b か c が 1 つでもあれば、全面の取り直しをユーザーと決める。
#   予想（判定に使わない）: 62-4 a、62-5 a。
#   停止条件: 床・台座・触れる前の ⛔⛔ が出たら、判定の前に再生して見る。
# ⭐ 12-02 に順を組み直した（ユーザー「おすすめの順で」）: 目標 z 0.8 の静力学の確かめ直し（queue_1202_payload_z08.sh、読み 67）→ このキュー → E1 の残り。
#   E1 のキューを待っていたのを、queue_1202_payload_z08.sh を待つように変えた（12-01 23:19 に起動した版は 12-02 03:44 に PID で止めた。学習は起動していなかった）。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1202_nxagv_seeds.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
NEW_ENV="CNOID_PIPE_WALL=0.002 CNOID_JOINT_MAX_VEL_GEAR_REF=150"
# 元 → 新しい run（check_before_conclusion.py の事前登録の判定が run 名を拾えるように、名前は省かずに書く）
PAIRS="tripo_pjp_mid_phys_s2_ws_vp:tripo_pjp_mid_phys_s2_ws_vp_nxagv
tripo_pjp_long_phys_s2_ws_vp:tripo_pjp_long_phys_s2_ws_vp_nxagv
tripo_pj_mid_phys_s2_ws:tripo_pj_mid_phys_s2_ws_nxagv
tripo_pj_long_phys_s2_ws:tripo_pj_long_phys_s2_ws_nxagv
tripo_pjp_mid_phys_s3_vp:tripo_pjp_mid_phys_s3_vp_nxagv
tripo_pjp_long_phys_s3_vp:tripo_pjp_long_phys_s3_vp_nxagv
tripo_pj_mid_phys_s3:tripo_pj_mid_phys_s3_nxagv
tripo_pj_long_phys_s3:tripo_pj_long_phys_s3_nxagv"
RUNS="tripo_pjp_mid_phys_s2_ws_vp_nxagv tripo_pjp_long_phys_s2_ws_vp_nxagv tripo_pj_mid_phys_s2_ws_nxagv tripo_pj_long_phys_s2_ws_nxagv tripo_pjp_mid_phys_s3_vp_nxagv tripo_pjp_long_phys_s3_vp_nxagv tripo_pj_mid_phys_s3_nxagv tripo_pj_long_phys_s3_nxagv"

launch(){ local SRC=$1 RUN=$2
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔ $SRC の overrides か launch_env が無い。飛ばす"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS SEED CFG PID W
  CFG=$(sed -n 's/^- cfg=//p' single_run/$SRC/.hydra/overrides.yaml | head -1)
  [ "$CFG" = pusher_gearonly_real ] || { log "⛔⛔ $SRC の cfg が想定外（$CFG）。飛ばす"; return 0; }
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | sed "s/^cfg=$CFG\$/cfg=${CFG}_nxag/" | tr '\n' ' ')
  SEED=$(sed -n 's/^- seed=//p' single_run/$SRC/.hydra/overrides.yaml | head -1)
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS $NEW_ENV \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  元 $SRC  seed $SEED  env: $ENVS $NEW_ENV  args: $ARGS"; sleep 60
  W=/tmp/cnoid_worker_${PID}_0.log
  local want="[$((1000*SEED+1)), $((1000*SEED+2)), $((1000*SEED+3)), $((1000*SEED+4))]" s p nb ne np
  s=$(grep -ao 'ワーカーの乱数の種 \[[0-9, ]*\]' single_run/$RUN/stdout.log | head -1)
  case "$s" in *"$want"*) log "✅ $RUN: $s";; *) log "⛔⛔ $RUN: 種の行が期待（$want）と違う／無い: '$s'";; esac
  nb=$(grep -ac '^\[bone_frac\].* の size:' single_run/$RUN/stdout.log); ne=$(grep -ac '^\[bone_frac\].* の ext_start:' single_run/$RUN/stdout.log)
  if [ "$nb" -eq 3 ] && [ "$ne" -eq 0 ]; then log "✅ $RUN: [bone_frac] は size の 3 本だけ（後方延長は設計変数に無い）"; grep -a '^\[bone_frac\]' single_run/$RUN/stdout.log | sed 's/^/    /' | tee -a $Q > /dev/null
  else log "⛔⛔ $RUN: [bone_frac] の行が size ${nb} 本・ext_start ${ne} 本（期待 3・0）"; fi
  np=$(grep -ac '^\[pipe\]' "$W" 2>/dev/null)
  if [ "${np:-0}" -ge 3 ]; then log "✅ $RUN: [pipe] の行 ${np} 本（ワーカー 0）"; grep -a '^\[pipe\]' "$W" | head -3 | sed 's/^/    /' | tee -a $Q > /dev/null
  else log "⛔⛔ $RUN: ワーカー 0 のログ（$W）に [pipe] の行が無い（質量の式が効いていない疑い）"; fi
  if grep -q CNOID_JOINT_MAX_VEL_PRETICK single_run/$SRC/launch_env.json; then
    p=$(grep -ao 'tick の前にトルクを絞って速度の上限を守る: [0-9]* 関節' "$W" 2>/dev/null | head -1)
    if [ -n "$p" ]; then log "✅ $RUN: $p（ワーカー 0）"; else log "⛔⛔ $RUN: ワーカー 0 のログに PRETICK の行が無い（元は持つのに）"; fi
  fi
  grep -q "^- cfg=${CFG}_nxag\$" single_run/$RUN/.hydra/overrides.yaml 2>/dev/null && log "✅ $RUN: cfg=${CFG}_nxag" || log "⛔⛔ $RUN: overrides に cfg=${CFG}_nxag が無い"
  local vg; vg=$(grep -aoh '速度の上限を減速比に反比例させる[^）]*）: [0-9]* 関節 \[[^]]*\]' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
  if [ -n "$vg" ]; then log "✅ $RUN: $vg"; else log "⛔⛔ $RUN: 「速度の上限を減速比に反比例させる」の行が無い（9-367 の直しが効いていない疑い）"; fi
  grep -q '"CNOID_JOINT_MAX_VEL_GEAR_REF": "150"' single_run/$RUN/launch_env.json 2>/dev/null && log "✅ $RUN: launch_env.json に CNOID_JOINT_MAX_VEL_GEAR_REF=150" || log "⛔⛔ $RUN: launch_env.json に CNOID_JOINT_MAX_VEL_GEAR_REF が無い"
  grep -q '"CNOID_PIPE_WALL": "0.002"' single_run/$RUN/launch_env.json 2>/dev/null && log "✅ $RUN: launch_env.json に CNOID_PIPE_WALL=0.002（再生も同じ質量で走る）" || log "⛔⛔ $RUN: launch_env.json に CNOID_PIPE_WALL が無い"
  return 0; }

log "=== 12-01 9-362 の seed 1・2（読み 62-4・62-5・62-6）HEAD=$(git rev-parse --short HEAD)。8 本。目標 z 0.8 の確かめ直しのキューの起動が終わるのを待つ（12-02 に順を組み直した）"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1202_nxagv_seeds.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1202_nxagv_seeds.code.diff) 行を single_run/queue_1202_nxagv_seeds.code.diff に残した（空ならコミット済み）"
while pgrep -f "^bash scripts/queue_1202_payload_z08.sh" > /dev/null; do sleep 60; done
log "目標 z 0.8 の確かめ直しのキュー（queue_1202_payload_z08.sh）は起動を終えた。始める"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$RUNS" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、8 本）"
for P in $PAIRS; do
  launch "${P%%:*}" "${P##*:}" || break
done
log "=== 8 本の起動が済んだ（または止まった）"
