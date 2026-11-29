#!/bin/bash
# 実在に近づけた設計空間で、判定が変わるかを確かめる学習 4 本（系譜 9-362、2026-11-27、ユーザー「じぶんの研究に明確なミスがあるまま進めたくない」
#   「後方延長という概念はもはや消して良くない？」→「1 それでいこう。2 確かめは案 1。3 これをしたほうがいいならやって」）。
#
# ⭐ なぜ: 太さ size [0.03, 0.10] m と後方延長 ext_start [0, 0.2] m は、原論文の公開実装の Pusher（リンク 0.566 m）の絶対値のままだった。
#   リンク長とギア比の範囲は UR5e に合わせて変えたのに、この 2 つは変えていない。マトリクスは同じ形を 0.5・1.1・1.8 倍した比較なので、
#   上限 ÷ リンク長がそろわない（後方延長で短腕 196 %・中腕 89 %・長腕 55 %）。さらに、密度は初期の半径の平均から 1 回だけ出した値で、
#   太さを学習すると質量が r² で増え、肉厚 2 mm のパイプ（≒ r に比例）と食い違う。
# ⭐ 変えるもの（案 1 ＝ 最終の設計空間をまとめて確かめる。どれが効いたかは分けない）:
#   ① 後方延長を設計変数から外す（cfg `pusher_gearonly_real_nx`）
#   ② 太さの範囲をリンクの設計長に比例させる（同じ cfg の bone_frac。設計長 × [0.0530, 0.1768]、原論文の Pusher の比を縮尺）
#   ③ 質量をいまの半径から薄肉パイプで計算する（起動行に CNOID_PIPE_WALL=0.002。mujoco_env_choreonoid.py）
#   それ以外の起動行は元 run の `.hydra/overrides.yaml` と `launch_env.json` をそのまま読む。seed も元のまま（seed 0）。
#   押しの元は取り直し（9-351）の `_vp`（Bug 106・107 の直しの入った物理）、到達の元は修論の到達マトリクスの run（直しの前の物理）。
# ⭐ 起動から 60 秒後に確かめる: 種の行、[bone_frac] の行（3 本 ＝ 3 リンクの size。ext_start の行が無いこと）、[pipe] の行（ワーカー 0 のログ）、
#   PRETICK の行（元が持つときだけ。ワーカー 0 のログ。本体の stdout には出ない＝系譜 9-351 の 11-17 追記）。
# ⭐ 9-361 のキュー（queue_1127_armature_gear.sh）が全部を起動し終えてから始める（ユーザー「おすすめで」: 9-361 を続け、その後ろ）。
# ⭐⭐ 11-28 0 時台（ユーザー「後方延長を入れたタイミングと同じ時にいれれない？」→「やろう」、系譜 9-367）: 駆動の模型も最終の形にする。
#   ④ 回転子の慣性 ∝ ギア比²（cfg `pusher_gearonly_real_nxag`。_nx との差は gear の 3 行、9-361 の _ag と同じ）
#   ⑤ 速度の上限を減速比に反比例（起動行に CNOID_JOINT_MAX_VEL_GEAR_REF=150。ギア比 150 で今の 3.1416）
#   同じモーターで減速比を変えるなら力・慣性・速さの 3 つが一緒に変わるので、④⑤はセット。run 名は `_nxagv`。読み 62 は投入前に書き直した。
#   待っていた bash（何も起動していない）を PID で止め、この版で起動し直した。
# ⭐ 11-27 夜（ユーザー「やろう。…判定機の核なのではやめにやらない？」→「いいよ」）: 縦型の到達＋先端の荷物（queue_1127e_vertical_payload.sh、系譜 9-366）の
#   後ろへ回した。待っていた bash（何も起動していない）を PID で止め、この待ちの条件を足して起動し直した。
# ⭐ 11-27 13:55 に一度投入した版（後方延長と太さを比例させる cfg `_sc`、run 名 `*_sc`）は、何も起動しないうちにユーザーの承認で止めて、この版に書き直した。
#
# ⭐⭐ 事前登録した読み 62（11-28 0 時台に書き直した〔駆動の模型を足したので予測の前提が変わった。投入前〕。結果を見てから変えない。全文は系譜 9-362）:
#   元の帯（3 seed の最良エピソード報酬）: 押し 中腕 [8.38, 8.63]・長腕 [25.15, 40.31]、到達 中腕 [-1.85, -1.64]・長腕 [-9.68, -7.71]。
#   ⚠️ 元との差は 5 つ（後方延長なし・太さ比例・薄肉パイプの質量・回転子の慣性 ∝ ギア比²・速度の上限 ∝ 1/ギア比）。どれが効いたかは分けない（案 1）。
#   62-1 押し: a 新しい 2 本がどちらも元の帯の中 / b 長腕 ＞ 中腕は保つが、どちらかが帯の外 → seed 1・2 を足して帯で見る / c 長腕 ≦ 中腕 → 判定が設計空間と駆動の模型に依る。全面の取り直しをユーザーと決める。
#   62-2 到達: 同じ a・b・c（順位は 中腕 ＞ 長腕、報酬は大きいほど良い）。あわせて両方とも目標に届くか（最終の誤差 < 10 mm）。
#   62-3 形（記録だけ）: 学習したギア比（低いほど速いので 150 から離れるか）、関節ごとの速度の上限、先端の半径、リンクの質量。
#   予測: 62-1 は b（低いギア比で速く当てられるので値は帯より上へ動きうるが、長腕 ＞ 中腕は保つ。9-365 の計算ではどのギア比でも長腕が 1.6〜2.9 倍）。
#        62-2 は a か b（届くかは運動学で決まり、順位は保つ）。62-3 は押しで 20〜75 側（9-365 の計算で形ごとの最良が 20〜40）。
#   停止条件: 床・台座・触れる前の ⛔⛔ が出たら、判定の前に再生して見る。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1127b_scaled_range.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
NEW_ENV="CNOID_PIPE_WALL=0.002 CNOID_JOINT_MAX_VEL_GEAR_REF=150"
# 元 → 新しい run（check_before_conclusion.py の事前登録の判定が run 名を拾えるように、名前は省かずに書く）
PAIRS="tripo_pjp_mid_phys_vp:tripo_pjp_mid_phys_vp_nxagv
tripo_pjp_long_phys_vp:tripo_pjp_long_phys_vp_nxagv
tripo_pj_mid_phys:tripo_pj_mid_phys_nxagv
tripo_pj_long_phys:tripo_pj_long_phys_nxagv"
RUNS="tripo_pjp_mid_phys_vp_nxagv tripo_pjp_long_phys_vp_nxagv tripo_pj_mid_phys_nxagv tripo_pj_long_phys_nxagv"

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

log "=== 11-28 実在に近づけた設計空間＋駆動の模型の確かめ（系譜 9-362・9-367、読み 62 を 11-28 に書き直した）HEAD=$(git rev-parse --short HEAD)。4 本。9-361 のキューの起動が終わるのを待つ"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1127b_scaled_range.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1127b_scaled_range.code.diff) 行を single_run/queue_1127b_scaled_range.code.diff に残した（空ならコミット済み）"
# ⭐ 11-29: 荷物 20 kg の 2 本（queue_1129_payload20.sh、系譜 9-370）の後ろに回した（ユーザー「はい」）。起動を待つキューに足した
while pgrep -f "^bash scripts/queue_1127_armature_gear.sh" > /dev/null || pgrep -f "^bash scripts/queue_1127e_vertical_payload.sh" > /dev/null || pgrep -f "^bash scripts/queue_1129_payload20.sh" > /dev/null; do sleep 60; done
log "9-361 と縦型の荷物（9-366）と荷物 20 kg（9-370）のキューは起動を終えた。始める"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$RUNS" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、4 本）"
for P in $PAIRS; do
  launch "${P%%:*}" "${P##*:}" || break
done
log "=== 4 本の起動が済んだ（または止まった）"
