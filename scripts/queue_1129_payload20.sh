#!/bin/bash
# 縦型の到達で腕の先端に荷物を持たせる学習 3 本: 荷物 20 kg × 2 seed（第1層の静力学が棄却する側）＋ 同じ条件の 10 kg の対照 1 本（系譜 9-370、読み 66）。
#   2026-11-29 朝に 20 kg の 2 本として作り（ユーザー「案Cは？どんくらいかかる？」→「いいよ」）、
#   11-29 夜に条件を作り直した（ユーザー「おすすめで」→「20kg に絞る」）。作り直す前の版は git の履歴（7488832a）。
#
# ⭐ なぜ作り直したか（系譜 9-370 の 11-29 夜の追記・Bug 115）:
#   ① 荷物 10 kg の根元重は先端のリンクを床に着けて、先端重は肘を +90° の端に置いて可動域の書き戻しに荷重を受けさせて、荷物を保っていた。
#      どちらも肩の静力学を試していない。
#   ② リンク長が動くと、目標をどこへ上げても腕を床へ着けられる形が設計の範囲にある。
# ⭐ 変えるもの（元 run の起動行から）: cfg（`pusher_tripo_v3_reallen_pay20_fixlen`・`_pay10_fixlen`。リンク長を外し荷物を入れる）・
#   目標の高さ `+reward_specs.target_z` 0.15 → 0.6・物理に `CNOID_JOINT_LIMIT_TORQUE=1`（可動域を角度の書き戻しでなくトルクで掛ける、Bug 85・115）。
#   形は基準の XML `e2e_a1v_phys_arm171`（0.4031 / 0.3308 / 0.2763 m）。この形で目標 z 0.6 に先端を置くと、可動域の内側では腕のどこも床に届かない（最も低い面 +0.14 m）。
#   ⚠️ 核の 47 本（書き戻しの物理）とは物理が 1 つ違う。この 3 本どうしだけで読む。
#   それ以外の起動行は元 run（`e2e_a1v_reach_phys_vp`〔seed 0〕・`e2e_a1v_reach_phys_s2_ws_vp`〔seed 1〕）の overrides と launch_env をそのまま読む。
# ⭐ 投入前の第1層（`diagnose_morphology.py --xml e2e_a1v_phys_arm171 --target 0.8 0 0.6 --payload {20,10} --fix-base`）:
#   20 kg ❌ 肩 `11_joint` に要るトルク 163.3 N·m ＞ 上限 150（荷物 18.3 kg 以下なら通る）。10 kg ✅ 84.8 N·m（余裕 43 %）。
# ⭐ 起動から 60 秒後に確かめる: 種の行・PRETICK の行・「可動域をトルクで掛ける: 4 関節」の行・cfg・xml_name・target_z=0.6・launch_env の CNOID_JOINT_LIMIT_TORQUE・「は読まれない」の警告が無いこと。
#   荷物が物理に入ったことは、完走後の自動再生の「実行時のリンクの質量」の行で見る（先端のリンク = カプセル + 20 / 10 kg）。
# ⭐ queue_1127e は 11-29 夜にユーザーの承認で止めた（荷物の 8 本の未起動の 3 本は起動しない）。走っている 2 本の後に、このキューが枠を取る。
#   9-362（queue_1127b）はこのキューの後ろ（b の待ちの条件にこのキューの名前が入っている）。
# ⭐⭐ 事前登録した読み 66（11-29 夜に投入前に書き直した。結果を見てから変えない。全文は系譜 9-370）:
#   量: 完走後の自動再生の全話で、話の最後の 1 秒（最後の 25 step）の間、先端と目標の距離がずっと 35.5 mm 以内だったか
#       （35.5 mm は荷物だけで計算した下界。自重を入れればさらに遠い）。あわせて最後の 1 秒に端（±89.5° 以上）にある関節と、腕の最も低い面の高さ。
#   66-0（対照）: 10 kg の 1 本が、全話で最後の 1 秒ずっと 35.5 mm 以内。a でなければ、この条件は学習で解けないので 66-1 は読まない。
#   66-1 a: 20 kg の 2 本とも、どの話も最後の 1 秒のうちに 35.5 mm より離れる step がある（静力学の棄却が学習の結果と合った）
#        b: 1 話以上で最後の 1 秒ずっと 35.5 mm 以内。判定の前に機序を見る。肩が可動域の端にあるなら「端（機械の止め）が受けた」で、静力学の反証に数えない。
#   停止条件: 床・台座・触れる前の ⛔⛔ が出たら、判定の前に再生して見る。完走ごとに目視（目視記録.md）。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1129_payload20.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
# 元:新しい run:XML:cfg
PLAN="e2e_a1v_reach_phys_vp:e2e_a1v_reach_p20_fl_z06_lt_vp:e2e_a1v_phys_arm171:pusher_tripo_v3_reallen_pay20_fixlen
e2e_a1v_reach_phys_vp:e2e_a1v_reach_p10_fl_z06_lt_vp:e2e_a1v_phys_arm171:pusher_tripo_v3_reallen_pay10_fixlen
e2e_a1v_reach_phys_s2_ws_vp:e2e_a1v_reach_p20_fl_z06_lt_s2_vp:e2e_a1v_phys_arm171:pusher_tripo_v3_reallen_pay20_fixlen"
RUNS=$(echo "$PLAN" | cut -d: -f2 | tr '\n' ' ')

launch(){ local SRC=$1 RUN=$2 XML=$3 NCFG=$4
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔ $SRC の overrides か launch_env が無い。飛ばす"; return 0; fi
  if [ ! -f "assets/mujoco_envs/$XML.xml" ] || [ ! -f "design_opt/cfg/$NCFG.yml" ]; then log "⛔⛔ $XML.xml か $NCFG.yml が無い。飛ばす"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS SEED CFG PID W
  CFG=$(sed -n 's/^- cfg=//p' single_run/$SRC/.hydra/overrides.yaml | head -1)
  [ "$CFG" = pusher_tripo_v3_reallen ] || { log "⛔⛔ $SRC の cfg が想定外（$CFG）。飛ばす"; return 0; }
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | sed "s/^cfg=$CFG\$/cfg=$NCFG/; s/^xml_name=e2e_a1v_phys_arm171\$/xml_name=$XML/; s/^+reward_specs.target_z=0.15\$/+reward_specs.target_z=0.6/" | tr '\n' ' ')
  case " $ARGS " in *" +reward_specs.target_z=0.6 "*) ;; *) log "⛔⛔ $RUN: 起動行の target_z を 0.6 にできなかった（元の行が想定外）。飛ばす"; return 0;; esac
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
  grep -q "^- +reward_specs.target_z=0.6\$" single_run/$RUN/.hydra/overrides.yaml 2>/dev/null && log "✅ $RUN: target_z=0.6" || log "⛔⛔ $RUN: overrides に target_z=0.6 が無い"
  grep -q '"CNOID_JOINT_LIMIT_TORQUE": "1"' single_run/$RUN/launch_env.json 2>/dev/null && log "✅ $RUN: launch_env に CNOID_JOINT_LIMIT_TORQUE=1" || log "⛔⛔ $RUN: launch_env に CNOID_JOINT_LIMIT_TORQUE が無い"
  p=$(grep -ao '可動域をトルクで掛ける: [0-9]* 関節' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
  if [ -n "$p" ]; then log "✅ $RUN: $p"; else log "⛔⛔ $RUN: 「可動域をトルクで掛ける」の行が無い（ワーカー 0 のログ $W と stdout のどちらにも）"; fi
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の robot の指定が読まれていない警告がある"; fi
  return 0; }

log "=== 11-29 夜に作り直した版: 荷物 20 kg × 2 ＋ 10 kg の対照 1（リンク長固定・目標 z 0.6・可動域をトルクで、系譜 9-370、読み 66）HEAD=$(git rev-parse --short HEAD)。3 本。queue_1127e が止まるのを待つ"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1129_payload20.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1129_payload20.code.diff) 行を single_run/queue_1129_payload20.code.diff に残した（空ならコミット済み）"
while pgrep -f "^bash scripts/queue_1127_armature_gear.sh" > /dev/null || pgrep -f "^bash scripts/queue_1127e_vertical_payload.sh" > /dev/null; do sleep 20; done
log "queue_1127e は起動を終えた。始める"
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
