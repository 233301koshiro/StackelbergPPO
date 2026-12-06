#!/bin/bash
# 9-362 の押し 6 本（中腕・長腕 × seed 0〜2、`*_vp_nxagv`）を、物理の刻み 0.002 s（CNOID_SUBSTEPS=5）で取り直す（Bug 129）。
#   12-04、ユーザー「1で」（取り直す）→「押しの 6 本すべて」。
# ⭐ なぜ: 長腕 seed 1・2 は、細い先端（半径 20・24 mm）が箱に 41〜107 mm 入ったまま押し、5 話中 1 話で箱が 1 step に 1.2〜1.9 m 弾き飛んだ。
#   学習中の評価にも跳びが入り、best（196.56・117.01）はその山だった。同じ best を刻み 0.002 s で再生すると跳びは消え、重なりも 0〜20 mm に減る。
#   跳ばない run の箱の移動はほぼ変わらない（長腕 seed 0 ±2 %、中腕は少し増える）。中腕も動くので、帯を比べる 6 本をそろえて取り直す（Bug 129「測った」）。
# ⭐ 表 4.3 のどの欄か: R2（到達と押しで形の順位が逆）の順位が、直した設計空間でも 3 seed の帯で保たれるか（読み 62、修論の数値の全面の取り直しを決める）。
# ⭐ 元 run から変えるのは 1 つ（物理の刻み）。報酬は同じ式にそろえる:
#   刻みを K 分割すると env.dt が 1/K になり、押しの報酬（箱の速さ Δx/dt）が K 倍になる（Bug 94。env.dt は直さないとユーザーが決めた）。
#   そこで `+reward_specs.exec_reward_scale=0.2` を足し、`ctrl_cost_coeff` を 0.2 → 1.0 にする。箱の速さ ×5×0.2 ＝ ×1、制御コスト 1.0×0.2 ＝ 0.2、
#   初期接触の罰 50 は倍率の外（pusher.py の実行の段階）。12-04 に再生で、刻み 5 分割の箱の速さの項がちょうど 5 倍（5 話とも 5.000）と確かめた。
#   ⚠️ ログの `fwd_cube` の列は倍率の前の値なので 5 倍で出る。`exec_R_eps` は元と同じ尺度。
# ⚠️ もう 1 つの違い: 自分のリンクどうしの初期接触の門をカプセルで測る（CNOID_SELF_CONTACT_CAPS=1）が、12-04 から学習の既定（Bug 128）なので、
#   元の 6 本（骨で測っていた）と違う。後方延長の無い設計空間なので差はカプセルの太さの分だけ。6 本そろって同じなので、帯どうしの比べ方には効かない。
#
# ⭐⭐ 事前登録した読み（12-04、投入前。結果を見てから変えない）: 読み 62-4・62-6 をそのまま、この 6 本の帯で読む（全文は系譜 9-362）。
#   62-4 押し: a 長腕の帯が中腕の帯より完全に上（重ならない）/ b 重なる / c 中腕が上。量は best のエピソード報酬の 3 seed の帯。
#   62-6 記録のみ: 新しい帯が元の帯（押し 中腕 [8.38, 8.63]・長腕 [25.15, 40.31]）と重なるか、学習したギア比。
#   追加の停止条件: 学習中の評価 exec_R_eps が跳ばない話の上限を大きく超える山（Bug 129 の型）や、箱が 1 step に 10 m/s を超える話が再生に出たら、判定の前に見る。
#   予想（判定に使わない）: 62-4 a。
set -u
cd /userdir/StackelbergPPO
Q=single_run/queue_1204_nxagv_push_sub5.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $Q; }
njobs(){ ps -eo comm,args | awk '$1=="choreonoid" && /choreonoid_train\.py/' | wc -l; }
NEW_ENV="CNOID_SUBSTEPS=5"
NEW_ARG="+reward_specs.exec_reward_scale=0.2"
# 元 → 新しい run。長腕の seed 1・2 を先に（Bug 129 の当事者）
PAIRS="tripo_pjp_long_phys_s2_ws_vp_nxagv:tripo_pjp_long_phys_s2_ws_vp_nxagv_sub5
tripo_pjp_long_phys_s3_vp_nxagv:tripo_pjp_long_phys_s3_vp_nxagv_sub5
tripo_pjp_long_phys_vp_nxagv:tripo_pjp_long_phys_vp_nxagv_sub5
tripo_pjp_mid_phys_vp_nxagv:tripo_pjp_mid_phys_vp_nxagv_sub5
tripo_pjp_mid_phys_s2_ws_vp_nxagv:tripo_pjp_mid_phys_s2_ws_vp_nxagv_sub5
tripo_pjp_mid_phys_s3_vp_nxagv:tripo_pjp_mid_phys_s3_vp_nxagv_sub5"
RUNS="tripo_pjp_long_phys_s2_ws_vp_nxagv_sub5 tripo_pjp_long_phys_s3_vp_nxagv_sub5 tripo_pjp_long_phys_vp_nxagv_sub5 tripo_pjp_mid_phys_vp_nxagv_sub5 tripo_pjp_mid_phys_s2_ws_vp_nxagv_sub5 tripo_pjp_mid_phys_s3_vp_nxagv_sub5"
# DRY=1 で起動行だけ出して抜ける（投入前の確かめ）
DRY=${DRY:-0}

mkargs(){ local SRC=$1
  sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | sed 's/^+reward_specs\.ctrl_cost_coeff=0\.2$/+reward_specs.ctrl_cost_coeff=1.0/' | tr '\n' ' '
  echo -n "$NEW_ARG"; }

launch(){ local SRC=$1 RUN=$2
  if [ -d "single_run/$RUN/log" ]; then log "$RUN は既にある。飛ばす"; return 0; fi
  if [ ! -f "single_run/$SRC/.hydra/overrides.yaml" ] || [ ! -f "single_run/$SRC/launch_env.json" ]; then log "⛔ $SRC の overrides か launch_env が無い。飛ばす"; return 0; fi
  local ARGS ENVS SEED PID W
  ARGS=$(mkargs $SRC)
  SEED=$(sed -n 's/^- seed=//p' single_run/$SRC/.hydra/overrides.yaml | head -1)
  ENVS=$(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('single_run/$SRC/launch_env.json')).items()))")
  # 起動行の差は ctrl_cost_coeff の 1 行と exec_reward_scale の 1 行だけ、を起動の前に確かめる
  local DIFF; DIFF=$(diff <(sed -n 's/^- //p' single_run/$SRC/.hydra/overrides.yaml | sort) <(echo "$ARGS" | tr ' ' '\n' | sed '/^$/d' | sort) | grep '^[<>]' | tr '\n' ' ')
  if [ "$DIFF" != "< +reward_specs.ctrl_cost_coeff=0.2 > +reward_specs.ctrl_cost_coeff=1.0 > +reward_specs.exec_reward_scale=0.2 " ]; then
    log "⛔⛔ $RUN: 起動行の差が想定外: '$DIFF'。飛ばす"; return 0; fi
  if [ "$DRY" = 1 ]; then log "[DRY] $RUN  元 $SRC  seed $SEED  env: $ENVS $NEW_ENV  args: $ARGS  差: $DIFF"; return 0; fi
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
  local want="[$((1000*SEED+1)), $((1000*SEED+2)), $((1000*SEED+3)), $((1000*SEED+4))]" s
  s=$(grep -ao 'ワーカーの乱数の種 \[[0-9, ]*\]' single_run/$RUN/stdout.log | head -1)
  case "$s" in *"$want"*) log "✅ $RUN: $s";; *) log "⛔⛔ $RUN: 種の行が期待（$want）と違う／無い: '$s'";; esac
  # 何に対して効いたか（⑤-3-2）: 刻みの分割の行・launch_env・起動行の 2 つ
  local sb; sb=$(grep -aoh '物理の刻み [0-9.]* s を [0-9]* 分割 → [0-9.]* s' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
  case "$sb" in *"5 分割 → 0.002 s"*) log "✅ $RUN: $sb";; *) log "⛔⛔ $RUN: 刻みの分割の行が無い／違う: '$sb'";; esac
  grep -q '"CNOID_SUBSTEPS": "5"' single_run/$RUN/launch_env.json 2>/dev/null && log "✅ $RUN: launch_env.json に CNOID_SUBSTEPS=5（再生も同じ刻みで走る）" || log "⛔⛔ $RUN: launch_env.json に CNOID_SUBSTEPS が無い"
  grep -q '"CNOID_SELF_CONTACT_CAPS": "1"' single_run/$RUN/launch_env.json 2>/dev/null && log "✅ $RUN: launch_env.json に CNOID_SELF_CONTACT_CAPS=1（門はカプセルで測る、Bug 128 の既定）" || log "⚠️ $RUN: launch_env.json に CNOID_SELF_CONTACT_CAPS=1 が無い"
  grep -q '^- +reward_specs.exec_reward_scale=0.2$' single_run/$RUN/.hydra/overrides.yaml 2>/dev/null && grep -q '^- +reward_specs.ctrl_cost_coeff=1.0$' single_run/$RUN/.hydra/overrides.yaml \
    && log "✅ $RUN: overrides に exec_reward_scale=0.2・ctrl_cost_coeff=1.0" || log "⛔⛔ $RUN: overrides に報酬のそろえ（exec_reward_scale=0.2・ctrl_cost_coeff=1.0）が無い"
  local np; np=$(grep -ac '^\[pipe\]' "$W" 2>/dev/null)
  [ "${np:-0}" -ge 3 ] && log "✅ $RUN: [pipe] の行 ${np} 本（ワーカー 0）" || log "⛔⛔ $RUN: ワーカー 0 のログに [pipe] の行が無い"
  # 12-06: 起動 60 s ではこの行がまだ stdout.log に出ておらず、6 本とも誤報になった（後で 6 本とも行はあった）。最大 5 分待つ
  local vg="" k; for k in 1 2 3 4 5 6 7 8 9 10; do
    vg=$(grep -aoh '速度の上限を減速比に反比例させる[^）]*）: [0-9]* 関節 \[[^]]*\]' "$W" single_run/$RUN/stdout.log 2>/dev/null | head -1)
    [ -n "$vg" ] && break; sleep 30; done
  [ -n "$vg" ] && log "✅ $RUN: $vg" || log "⛔⛔ $RUN: 「速度の上限を減速比に反比例させる」の行が 5 分待っても無い"
  return 0; }

if [ "$DRY" = 1 ]; then
  for P in $PAIRS; do launch "${P%%:*}" "${P##*:}"; done; exit 0
fi
log "=== 12-04 9-362 の押し 6 本を刻み 0.002 s で取り直す（Bug 129、読み 62-4・62-6）HEAD=$(git rev-parse --short HEAD)。${WAIT_FOR:-なし} の起動が終わるのを待つ"
git diff HEAD -- khrylib design_opt scripts/choreonoid_train.py > single_run/queue_1204_nxagv_push_sub5.code.diff
log "コードの未コミットの差分 $(wc -l < single_run/queue_1204_nxagv_push_sub5.code.diff) 行を single_run/queue_1204_nxagv_push_sub5.code.diff に残した（空ならコミット済み）"
# WAIT_FOR=<キューの script 名>（空白区切り）: そのキューが起動を終えて抜けるまで待つ
for WQ in ${WAIT_FOR:-}; do
  while pgrep -f "^bash scripts/$WQ" > /dev/null; do sleep 60; done
  log "$WQ は起動を終えた"
done
if ! pgrep -f "^bash scripts/watch_midrun.sh" > /dev/null; then
  nohup setsid bash scripts/watch_midrun.sh > /dev/null 2>&1 < /dev/null &
  log "学習中の見張り watch_midrun.sh を起動（PID $!）"
else
  log "学習中の見張り watch_midrun.sh は既に動いている"
fi
RUNS="$RUNS" nohup setsid bash scripts/queue_postrun_replay.sh > /dev/null 2>&1 < /dev/null &
log "完走後の自動再生 queue_postrun_replay.sh を起動（PID $!、6 本）"
for P in $PAIRS; do
  launch "${P%%:*}" "${P##*:}" || break
done
log "=== 6 本の起動が済んだ（または止まった）"
