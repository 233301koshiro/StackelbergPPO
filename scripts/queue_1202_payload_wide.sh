#!/bin/bash
# 読み 66（目標 z 0.6 の縦型の荷物、queue_1129_payload20.sh）を、縦の 3 関節の可動域を ±180° に広げた XML で取り直す 3 本（系譜 9-370、読み 68）。
#   12-02 ユーザー「1,2 のりょうほうじゃない？」（予備審査までは開示、その後に端が荷重を受けない条件で取り直す）→「おすすめで」（R2 の seed の後、E1 の前）。
# ⭐ なぜ: 読み 66 の 20 kg が 0.6 m で保てたのは、肩が可動域の端（+90°）に乗り、端のばね（Bug 85、上限の無い力）が 157 N·m を受けたから（66-1 b）。
#   実在の UR5e の肩に ±90° の止めは無い（可動域は宣言した値）。目標の 35.5 mm 以内の姿勢は |肩| 23〜108° なので、±110° より広げれば目標の近くで端を使えない（9-370 の調査）。
#   肘・手首も端に頼れないよう、縦の 3 関節とも ±180° にした（旋回は元から ±180°）。第1層の答えは変わらない（20 kg ❌ 163.3・10 kg ✅ 84.8 N·m、12-02 に確かめた）。
# ⭐ 変える変数: 読み 66 の 3 本の起動行から xml_name を e2e_a1v_phys_arm171 → e2e_a1v_phys_arm171_wr180 の 1 つだけ（XML の差は縦の 3 関節の range だけ）。
#   cfg・目標 z 0.6・物理（launch_env、CNOID_JOINT_LIMIT_TORQUE=1 を含む）・seed は元のまま読む。比べる相手は読み 66 の同じ名前の `_z06_lt_` の run。
# ⭐ 順番（12-02 ユーザー「おすすめで」）: 9-362 の seed（queue_1202_nxagv_seeds.sh）が 8 本を起動し終えて抜けてから始める。
#   E1 の残り（queue_1127d_box_offaxis.sh）はこのキューが抜けるまで待つ（そちらの待ちの条件に足した）。
#
# ⭐⭐ 事前登録した読み 68（投入前に書いた。結果を見てから変えない。全文は系譜 9-370「読み 68」）:
#   量: 読み 66・67 と同じ。完走後の自動再生の全話で、話の最後の 1 秒（最後の 25 step）の間、先端と目標 (0.8, 0, 0.6) の距離がずっと 35.5 mm 以内か。
#   68-0（対照）: 10 kg が全話で最後の 1 秒ずっと 35.5 mm 以内。a でなければ 68-1 は読まない。
#   68-1 a: 20 kg の 2 本とも、どの話も最後の 1 秒に 35.5 mm を越える step がある → 静力学の棄却が学習の結果と合った（読み 66 の b は端のせいだった）。
#   68-1 b: 1 話以上で保てた → 判定の前に機序（肩の指令トルク・端・床・台座・自己接触）を見る。駆動器が 150 N·m 以下で支えていたなら静力学の反証。
#   68-2（記録）: best・学習したギア比・最後の 1 秒の各関節の角度（端 ±180° に近いか）・反実仮想「可動域をトルク↔書き戻し」の行（端に頼っていなければ ≈ 0 %）。
#   予想（判定に使わない）: 68-0 a、68-1 a。
#   停止条件: 床・台座・触れる前の ⛔⛔ が出たら、判定の前に再生して見る。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1202_payload_wide.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
# 元:新しい run:XML:cfg
XML=e2e_a1v_phys_arm171_wr180
PLAN="e2e_a1v_reach_p20_fl_z06_lt_vp:e2e_a1v_reach_p20_fl_z06_lt_wr_vp
e2e_a1v_reach_p10_fl_z06_lt_vp:e2e_a1v_reach_p10_fl_z06_lt_wr_vp
e2e_a1v_reach_p20_fl_z06_lt_s2_vp:e2e_a1v_reach_p20_fl_z06_lt_wr_s2_vp"
RUNS=$(echo "$PLAN" | cut -d: -f2 | tr '\n' ' ')

launch(){ local SRC=$1 RUN=$2
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔ $SRC の overrides か launch_env が無い。飛ばす"; return 0; fi
  if [ ! -f "assets/mujoco_envs/$XML.xml" ]; then log "⛔⛔ $XML.xml が無い。飛ばす"; return 0; fi
  while [ "$(njobs)" -ge 2 ]; do sleep 15; done
  local ARGS ENVS SEED PID W
  grep -q '^- xml_name=e2e_a1v_phys_arm171$' single_run/$SRC/.hydra/overrides.yaml || { log "⛔⛔ $SRC の xml_name が想定外。飛ばす"; return 0; }
  ARGS=$(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | sed "s/^xml_name=e2e_a1v_phys_arm171\$/xml_name=$XML/" | tr '\n' ' ')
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
  local want="[$((1000*SEED+1)), $((1000*SEED+2)), $((1000*SEED+3)), $((1000*SEED+4))]" s p d
  s=$(grep -ao 'ワーカーの乱数の種 \[[0-9, ]*\]' single_run/$RUN/stdout.log | head -1)
  case "$s" in *"$want"*) log "✅ $RUN: $s";; *) log "⛔⛔ $RUN: 種の行が期待（$want）と違う／無い: '$s'";; esac
  p=$(grep -ao 'tick の前にトルクを絞って速度の上限を守る: [0-9]* 関節' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
  if [ -n "$p" ]; then log "✅ $RUN: $p"; else log "⛔⛔ $RUN: PRETICK の行が無い（ワーカー 0 のログ $W と stdout のどちらにも）"; fi
  grep -q "^- xml_name=$XML\$" single_run/$RUN/.hydra/overrides.yaml 2>/dev/null && log "✅ $RUN: xml_name=$XML" || log "⛔⛔ $RUN: overrides に xml_name=$XML が無い"
  d=$(diff <(grep -v '^- xml_name=' single_run/$SRC/.hydra/overrides.yaml) <(grep -v '^- xml_name=' single_run/$RUN/.hydra/overrides.yaml) | wc -l)
  [ "$d" -eq 0 ] && log "✅ $RUN: overrides は xml_name のほかは元（$SRC）と同じ" || log "⛔⛔ $RUN: overrides が xml_name のほかでも元と違う（diff $d 行）"
  cmp -s single_run/$SRC/launch_env.json single_run/$RUN/launch_env.json && log "✅ $RUN: launch_env.json は元と同じ（CNOID_JOINT_LIMIT_TORQUE=1 を含む）" || log "⛔⛔ $RUN: launch_env.json が元と違う"
  p=$(grep -ao '可動域をトルクで掛ける: [0-9]* 関節' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
  if [ -n "$p" ]; then log "✅ $RUN: $p"; else log "⛔⛔ $RUN: 「可動域をトルクで掛ける」の行が無い（ワーカー 0 のログ $W と stdout のどちらにも）"; fi
  p=$(grep -c 'range="-180.0 180.0"' assets/mujoco_envs/$XML.xml)
  if [ "${p:-0}" -eq 4 ]; then log "✅ $RUN: $XML.xml の 4 関節とも range ±180°（xml_robot が生成する XML でも 4 関節とも ±180° のままなのを 12-02 に確かめた）"; else log "⛔⛔ $RUN: $XML.xml の range ±180° が ${p:-0} 関節（期待 4）"; fi
  if grep -aq 'は読まれない' single_run/$RUN/stdout.log; then log "⛔⛔ $RUN: 起動行の robot の指定が読まれていない警告がある"; fi
  return 0; }

log "=== 12-02 読み 66 を可動域 ±180° で取り直す（系譜 9-370、読み 68）HEAD=$(git rev-parse --short HEAD)。3 本。9-362 の seed のキューの起動が終わるのを待つ"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1202_payload_wide.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1202_payload_wide.code.diff) 行を single_run/queue_1202_payload_wide.code.diff に残した（空ならコミット済み）"
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$RUNS" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、3 本）"
while pgrep -f "^bash scripts/queue_1202_nxagv_seeds.sh" > /dev/null; do sleep 60; done
log "9-362 の seed のキュー（queue_1202_nxagv_seeds.sh）は起動を終えた。始める"
while IFS=: read -r SRC RUN; do
  [ -n "$SRC" ] || continue
  launch "$SRC" "$RUN" || break
done <<< "$PLAN"
log "=== 3 本の起動が済んだ（または止まった）"
