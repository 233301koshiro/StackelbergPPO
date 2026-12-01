#!/bin/bash
# 縦型の到達で腕の先端に荷物を持たせる学習の確かめ直し 3 本: 目標を z 0.6 → 0.8 に上げる（系譜 9-370 の「続け方の調査」、読み 67）。
#   2026-12-02 にユーザーが案 ③（目標を肩が端に来ない位置へ動かす）を選んだ（ユーザー「おすすめで」）。
#   順は ③ のこの 3 本 → 9-362 の seed（queue_1202_nxagv_seeds.sh）→ E1 の残り（queue_1127d_box_offaxis.sh）→ ばねの箱（ユーザー「おすすめの順で」、12-02）。
#   予備審査は 12-07（ユーザー）。19 枚目の「確認中」を結果に置き換えるため、先頭に入れる。
#
# ⭐ なぜ（系譜 9-370）: 目標 z 0.6 では 3 本とも肩を可動域の端（90°）を越えて置き、上限の無い端のばねが荷重を受けた（66-1 b）。
#   幾何で数えると、z 0.6 の目標の 35.5 mm 以内の姿勢は肩が 23〜108° に振れ、7,795 姿勢が端を使える。
#   z 0.8 では 35.5 mm 以内の肩は最大 81°（端まで 9°）で、床にも届かない。第1層は 20 kg ❌ 163.7 N·m・10 kg ✅ 85.2 N·m（z 0.6 と同じ側）。
# ⭐ 変えるもの（queue_1129_payload20.sh の 3 本から）: 起動行の `+reward_specs.target_z` 0.6 → 0.8 の 1 つだけ。run 名は _z06_ → _z08_。
#   XML・cfg・物理（CNOID_JOINT_LIMIT_TORQUE=1 を含む）・元 run の overrides と launch_env・seed は同じ。
#   ⚠️ 目標は可動範囲の余裕 15 % → 5 %（腕をほぼ伸ばしきる）。10 kg の対照が解けなければ、この条件は学習で解けないので 67-1 は読まない。
# ⭐ 起動から 60 秒後に確かめる: 種の行・PRETICK の行・「可動域をトルクで掛ける: 4 関節」の行・cfg・xml_name・target_z=0.8・launch_env の CNOID_JOINT_LIMIT_TORQUE・「は読まれない」の警告が無いこと。
# ⭐⭐ 事前登録した読み 67（12-02、投入前。結果を見てから変えない。全文は系譜 9-370）:
#   量: 読み 66 と同じ（完走後の自動再生の全話で、話の最後の 1 秒〔最後の 25 step〕の間、先端と目標 (0.8, 0, 0.8) の距離がずっと 35.5 mm 以内だったか。
#       あわせて最後の 1 秒に端〔±89.5° 以上〕にある関節と、腕の最も低い面の高さ）。
#   67-0（対照）: 10 kg の 1 本が、全話で最後の 1 秒ずっと 35.5 mm 以内。a でなければ 67-1 は読まない。
#   67-1 a: 20 kg の 2 本とも、どの話も最後の 1 秒のうちに 35.5 mm より離れる step がある（静力学の棄却が学習の結果と合った）
#        b: 1 話以上で最後の 1 秒ずっと 35.5 mm 以内。幾何では端も床も使えないはずなので、判定の前に機序（肩の指令トルク・端・床・荷物の質量）を見る。
#           駆動器が 150 N·m 以下で支えていたなら静力学の反証。
#   停止条件: 床・台座・触れる前の ⛔⛔ が出たら、判定の前に再生して見る。完走ごとに目視（目視記録.md）。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1202_payload_z08.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
# 元:新しい run:XML:cfg
PLAN="e2e_a1v_reach_phys_vp:e2e_a1v_reach_p20_fl_z08_lt_vp:e2e_a1v_phys_arm171:pusher_tripo_v3_reallen_pay20_fixlen
e2e_a1v_reach_phys_vp:e2e_a1v_reach_p10_fl_z08_lt_vp:e2e_a1v_phys_arm171:pusher_tripo_v3_reallen_pay10_fixlen
e2e_a1v_reach_phys_s2_ws_vp:e2e_a1v_reach_p20_fl_z08_lt_s2_vp:e2e_a1v_phys_arm171:pusher_tripo_v3_reallen_pay20_fixlen"
RUNS=$(echo "$PLAN" | cut -d: -f2 | tr '\n' ' ')

launch(){ local SRC=$1 RUN=$2 XML=$3 NCFG=$4
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔ $SRC の overrides か launch_env が無い。飛ばす"; return 0; fi
  if [ ! -f "assets/mujoco_envs/$XML.xml" ] || [ ! -f "design_opt/cfg/$NCFG.yml" ]; then log "⛔⛔ $XML.xml か $NCFG.yml が無い。飛ばす"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS SEED CFG PID W
  CFG=$(sed -n 's/^- cfg=//p' single_run/$SRC/.hydra/overrides.yaml | head -1)
  [ "$CFG" = pusher_tripo_v3_reallen ] || { log "⛔⛔ $SRC の cfg が想定外（$CFG）。飛ばす"; return 0; }
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | sed "s/^cfg=$CFG\$/cfg=$NCFG/; s/^xml_name=e2e_a1v_phys_arm171\$/xml_name=$XML/; s/^+reward_specs.target_z=0.15\$/+reward_specs.target_z=0.8/" | tr '\n' ' ')
  case " $ARGS " in *" +reward_specs.target_z=0.8 "*) ;; *) log "⛔⛔ $RUN: 起動行の target_z を 0.8 にできなかった（元の行が想定外）。飛ばす"; return 0;; esac
  SEED=$(sed -n 's/^- seed=//p' single_run/$SRC/.hydra/overrides.yaml | head -1)
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))") 
  ENVS="$ENVS CNOID_JOINT_LIMIT_TORQUE=1"
  local AV; AV=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  if [ "$AV" -lt 3 ]; then log "⛔⛔ ディスクの空き ${AV} GB（3 GB 未満）。$RUN 以降を起動せずに止まる"; return 1; fi
  mkdir -p "single_run/$RUN"
  nohup env USE_CHOREONOID=1 OMP_NUM_THREADS=1 $ENVS \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/choreonoid_train.py \
    $ARGS hydra.run.dir=single_run/$RUN > single_run/$RUN/stdout.log 2>&1 &
  PID=$!
  log "$RUN launched (PID $PID)  元 $SRC  seed $SEED  env: $ENVS  args: $ARGS"; sleep 60
  W=/tmp/cnoid_worker_${PID}_0.log
  local want="[$((1000*SEED+1)), $((1000*SEED+2)), $((1000*SEED+3)), $((1000*SEED+4))]" s p
  s=$(grep -ao 'ワーカーの乱数の種 \[[0-9, ]*\]' single_run/$RUN/stdout.log | head -1)
  case "$s" in *"$want"*) log "✅ $RUN: $s";; *) log "⛔⛔ $RUN: 種の行が期待（$want）と違う／無い: '$s'";; esac
  p=$(grep -ao 'tick の前にトルクを絞って速度の上限を守る: [0-9]* 関節' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
  if [ -n "$p" ]; then log "✅ $RUN: $p"; else log "⛔⛔ $RUN: PRETICK の行が無い（ワーカー 0 のログ $W と stdout のどちらにも）"; fi
  grep -q "^- cfg=$NCFG\$" single_run/$RUN/.hydra/overrides.yaml 2>/dev/null && log "✅ $RUN: cfg=$NCFG" || log "⛔⛔ $RUN: overrides に cfg=$NCFG が無い"
  grep -q "^- xml_name=$XML\$" single_run/$RUN/.hydra/overrides.yaml 2>/dev/null && log "✅ $RUN: xml_name=$XML" || log "⛔⛔ $RUN: overrides に xml_name=$XML が無い"
  grep -q "^- +reward_specs.target_z=0.8\$" single_run/$RUN/.hydra/overrides.yaml 2>/dev/null && log "✅ $RUN: target_z=0.8" || log "⛔⛔ $RUN: overrides に target_z=0.8 が無い"
  grep -q '"CNOID_JOINT_LIMIT_TORQUE": "1"' single_run/$RUN/launch_env.json 2>/dev/null && log "✅ $RUN: launch_env に CNOID_JOINT_LIMIT_TORQUE=1" || log "⛔⛔ $RUN: launch_env に CNOID_JOINT_LIMIT_TORQUE が無い"
  p=$(grep -ao '可動域をトルクで掛ける: [0-9]* 関節' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
  if [ -n "$p" ]; then log "✅ $RUN: $p"; else log "⛔⛔ $RUN: 「可動域をトルクで掛ける」の行が無い（ワーカー 0 のログ $W と stdout のどちらにも）"; fi
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の robot の指定が読まれていない警告がある"; fi
  return 0; }

log "=== 12-02 目標 z 0.8 の静力学の確かめ直し（系譜 9-370、読み 67）HEAD=$(git rev-parse --short HEAD)。3 本。枠が空くたびに始める"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1202_payload_z08.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1202_payload_z08.code.diff) 行を single_run/queue_1202_payload_z08.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$RUNS" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、3 本）"
while IFS=: read -r SRC RUN XML NCFG; do
  [ -n "$SRC" ] || continue
  launch "$SRC" "$RUN" "$XML" "$NCFG" || break
done <<< "$PLAN"
log "=== 3 本の起動が済んだ（または止まった）"
