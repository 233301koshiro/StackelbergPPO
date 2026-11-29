#!/bin/bash
# 縦型の到達で腕の先端に荷物 20 kg を持たせる学習 2 本（系譜 9-370、読み 66）。第1層の静力学（9-368）が学習の前に棄却する側。
#   2026-11-29、ユーザー「案Cは？どんくらいかかる？」→「いいよ」（荷物の 8 本〔queue_1127e〕のすぐ後に入れる）。
#
# ⭐ なぜ: 9-368 の静力学の棄却（肩に要るトルク 157.0 N·m ＞ 上限 150 N·m）が、学習の結果と合うかを確かめる。
#   9-366 の 8 本（0・10 kg）はどちらも通す側で、棄却される側の学習が無かった。
# ⭐ 変えるもの: cfg だけ（`pusher_tripo_v3_reallen_pay20`。元の cfg との差は robot の payload_mass の 1 行）。
#   形は基準の XML `e2e_a1v_phys_arm171`、設計空間は研究の本来の設定（リンク長も最適化）。静力学の判定は「この設計空間のどの形でも無理」なので、それをそのまま試す。
#   それ以外の起動行は元 run（`e2e_a1v_reach_phys_vp`〔seed 0〕・`e2e_a1v_reach_phys_s2_ws_vp`〔seed 1〕）の overrides と launch_env をそのまま読む。
# ⭐ 起動から 60 秒後に確かめる: 種の行・PRETICK の行（ワーカー 0）・cfg と xml_name・「robot=… は読まれない」の警告が無いこと。
#   荷物が物理に入ったことは、完走後の自動再生（record_arm_trace.py）の「実行時のリンクの質量」の行で見る（先端のリンク = カプセル + 20 kg）。
# ⭐ queue_1127e（荷物の 8 本）が全部を起動し終えてから始める。9-362（queue_1127b）はこのキューの後ろ（b の待ちの条件にこのキューを足す）。
# ⭐⭐ 事前登録した読み 66（投入前の 11-29 に書いた。結果を見てから変えない。全文は系譜 9-370）:
#   静力学の下界: 上限 150 N·m で荷物 20 kg を支えられるのは肩から水平 0.7645 m まで ⇒ 先端は目標（0.8 m）から 35.5 mm 以内に止まり続けられない。
#   量: 完走後の自動再生の全話で、話の最後の 1 秒（最後の 25 step、話 40 s = 1000 step）の間、先端と目標の距離がずっと 35.5 mm 以内だったか。
#   66-1 a: どの話も、最後の 1 秒のうちに 35.5 mm より離れる step がある（止め続けられない。静力学の棄却が学習の結果と合った）
#        b: 1 話以上で最後の 1 秒ずっと 35.5 mm 以内（学習が静力学の下界を破った。判定の前に再生して原因を見る:
#           荷物が物理に入っていない・後方延長〔ext_start、上限 0.2〕で肩の後ろに質量を回して釣り合わせた・接触で支えた・トルクの上限が効いていない）
#   66-2（記録だけ）: 最良のエピソード報酬、学習したギア比（肩は上限 150 に寄ると予測）、後方延長、最後の 1 秒の距離の最小・中央値、先端の高さ。
#        10 kg の 4 本（9-366）はリンク長を外した cfg（_fixlen）なので、報酬の順位は比べない。
#   言えること（a のとき）: 「静力学が学習の前に棄却した条件（この 1 つの荷物・2 seed）で、学習も目標で止め続けられなかった」。
#        棄却の境目（19.1 kg）の鋭さや、通す側の正しさは言えない。
#   停止条件: 床・台座・触れる前の ⛔⛔ が出たら、判定の前に再生して見る。完走ごとに目視（目視記録.md）。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1129_payload20.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
# 元:新しい run:XML:cfg
PLAN="e2e_a1v_reach_phys_vp:e2e_a1v_reach_p20_vp:e2e_a1v_phys_arm171:pusher_tripo_v3_reallen_pay20
e2e_a1v_reach_phys_s2_ws_vp:e2e_a1v_reach_p20_s2_vp:e2e_a1v_phys_arm171:pusher_tripo_v3_reallen_pay20"
RUNS=$(echo "$PLAN" | cut -d: -f2 | tr '\n' ' ')

launch(){ local SRC=$1 RUN=$2 XML=$3 NCFG=$4
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔ $SRC の overrides か launch_env が無い。飛ばす"; return 0; fi
  if [ ! -f "assets/mujoco_envs/$XML.xml" ] || [ ! -f "design_opt/cfg/$NCFG.yml" ]; then log "⛔⛔ $XML.xml か $NCFG.yml が無い。飛ばす"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS SEED CFG PID W
  CFG=$(sed -n 's/^- cfg=//p' single_run/$SRC/.hydra/overrides.yaml | head -1)
  [ "$CFG" = pusher_tripo_v3_reallen ] || { log "⛔⛔ $SRC の cfg が想定外（$CFG）。飛ばす"; return 0; }
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | sed "s/^cfg=$CFG\$/cfg=$NCFG/; s/^xml_name=e2e_a1v_phys_arm171\$/xml_name=$XML/" | tr '\n' ' ')
  SEED=$(sed -n 's/^- seed=//p' single_run/$SRC/.hydra/overrides.yaml | head -1)
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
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
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の robot の指定が読まれていない警告がある"; fi
  return 0; }

log "=== 11-29 縦型の到達＋先端の荷物 20 kg（系譜 9-370、読み 66）HEAD=$(git rev-parse --short HEAD)。2 本。queue_1127e の起動が終わるのを待つ"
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
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、2 本）"
while IFS=: read -r SRC RUN XML NCFG; do
  [ -n "$SRC" ] || continue
  launch "$SRC" "$RUN" "$XML" "$NCFG" || break
done <<< "$PLAN"
log "=== 2 本の起動が済んだ（または止まった）"
