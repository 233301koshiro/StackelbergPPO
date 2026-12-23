#!/bin/bash
# ⭐ Choreonoid の画面でデモを再生する（大きな発表用。2026-10-05）
#
#   bash scripts/demo_cnoid.sh <run> [エピソード数]
#   ⭐ 画面を出さずに撮るだけ: SNAP=<出力の接頭辞> [SNAP_STEPS=1,250] bash scripts/demo_cnoid.sh <run>（下の「撮るだけ」）
#   ⭐ 録画用: 立ち上がってから START_DELAY 秒（既定 10）カウントダウンしてから再生する。
#      形態が変わるたびに DESIGN_PAUSE 秒（既定 1）止める。例: START_DELAY=20 bash scripts/demo_cnoid.sh e2e_a1v_reach_phys_s2_ws
#   ⭐ ターミナルと Choreonoid のメッセージ欄に「第 N 話／形態変化 k 回目（リンク長）／実行に移ります
#      （描いた形 → 学習後）／実行中（先端と目標の距離・箱の移動）」を出す
#   run名からタスクと表示設定を自動判定する
#   ⭐ hockey（2026-10-09）: 制御コスト 0 の `hockey_bank9`（seed0、評価の動きで 3 話中 2 話ゴール（⚠️ 固定された 3 本のくじでの結果で、ゴール率ではない。系譜 9-237）。系譜 9-229）。
#     学習と同じ壁の反射・腕ブロックを有効にする。頭の話は当てにならない（Bug 47）ので既定で 3 話流す。ゴールした話を使うこと
#
# ⭐ 腕は**元のカラフルなメッシュ**で表示する（見た目だけ。物理はカプセルのまま。
#   khrylib/rl/envs/common/visual_mesh.py）。簡単なミーティングでは mp4（demo/color_*.mp4）を使う。
# ⭐ Reach 系では使わない箱を**見えなくし**（物理には残す）、目標の位置に**見た目だけの印**（オレンジの球）を浮かべる。
#
# ⚠️ 画面へ出す前に 1 回だけ、コンテナの中で `su ubuntu -s /bin/bash -c "DISPLAY=:1 xhost +SI:localuser:root"` を打つ
#   （コンテナの ubuntu はホストのデスクトップのユーザーと同じ uid 1000 なので通る。2026-10-05 確認）。
#   打っていないと `Authorization required` → Qt が core dump する。下で先に確かめて案内を出す。
# ⚠️ 学習と同時に走らせると重い（7/31 に GUI が落ちた記録がある）。発表の前に学習は止めておく。
set -eu
RUN=${1:?run名を指定: e2e_a1v_reach_phys_s2_ws など}
EPS=${2:-1}
# ⛔ 訂正（2026-10-09、系譜 9-237）: 「読み込み直後の 1〜2 話は当てにならない」は誤り。どの話も初期状態のくじ（関節と箱に ±0.1）で、
#   くじの種が run の seed で固定されているので毎回同じ順に出るだけ。頭を飛ばす理由は無いので WARMUP の既定は 0（話を飛ばすときだけ指定）
# ⭐ 9-236 以降の run は、物理の環境変数を run の launch_env.json から自動で読む（EXTRA は古い run 用）
# 既定は縦型 A1 のメッシュ。タスクごとに上書きする
VMESH=data/test/A1/meshes; VGLB=data/test/A1/3D/A1.glb; EXTRA=
# HIDE: 見えなくする物体（物理には残す）／MARK: 目標の印を出すか
# CAM: 最初のカメラ（視点x,y,z,注視点x,y,z）。発表中はマウスで自由に動かせる
case "$RUN" in
  # ⭐ 2026-12-23: 旋回して運ぶ課題（系譜 9-373・9-380。金曜のミーティングのデモ用）。荷物は cfg の robot.payload_mass から描き、
  #   仮想の仕切り・水の容器・吸盤の荷物とコンベアは run の reward_specs から eval_cnoid_viewer.py が描く（見た目だけ）。
  #   A（出発の先端）と B（目標）に印と字。目標の球から床まで細い柱
  *armA*)         HIDE=cube; MARK=1; CAM=-1.0,-2.2,2.4,0.45,0,0.4
                  EXTRA="VIEWER_AB=1 CNOID_TARGET_MARK_POLE=0.006" ;;
  *hockey*)       HIDE=; MARK=1; CAM=0.9,-2.0,2.2,0.9,0,0.2
                  VMESH=data/test/hockey/meshes; VGLB=data/test/hockey/3D/hockey.glb
                  EXTRA="HOCKEY_WALL_RESTITUTION=0.75 HOCKEY_ARM_BLOCK=1"
                  [ -n "${2:-}" ] || EPS=3 ;;
  *obspen_reach*|*obs_reach*)
                  HIDE=cube; MARK=1; CAM=1.5,-2.2,1.3,0.45,0,0.45 ;;
  *reach*)        HIDE=cube; MARK=1; CAM=1.5,-2.2,1.3,0.45,0,0.45 ;;
  *actuator_tp*|*target_pusher*|*tp*)
                  HIDE=; MARK=1; CAM=1.7,-3.4,1.7,1.0,0,0.35 ;;
  *pusher*)       HIDE=; MARK=0; CAM=1.6,-2.8,1.4,0.6,0,0.4 ;;
  # ⚠️ 2026-10-09（Bug 58・系譜 9-235）: hockey_bank9 は台座が 53° 倒れたまま学習した run。取り直し（hockey_bank9_scgc、台座固定）がそろったら差し替える。
  #   他の縦型デモの台座: reach 1.1°・target_pusher 4.2°・obstacle_avoid 8.8°・obstacle_reach 4.0°（pusher は gearonly で 0°）
  *) echo "対応していないrun名: $RUN"; exit 1 ;;
esac
cd "$(dirname "$0")/.."
TARGET=
if [ "$MARK" = 1 ]; then
  # ⭐ 目標は record_arm_trace.py（mp4 用）と同じ読み方。⚠️ TP の目標は cfg の雛形にあり、run の config.yaml には無い
  TARGET=$(python3 scripts/demo_target.py "single_run/$RUN")
  echo "目標の印: $TARGET"
fi
# ⭐⭐ 撮るだけ（2026-12-23、ユーザー「やり方をmdにのせてあなたが忘れたあとでも参照できるようにしてね」）:
#   SNAP=<出力の接頭辞> を付けると、画面を出さずに仮想の画面（xvfb-run）の上で再生し、指定の step の Choreonoid の画面を png に撮る。
#   ユーザーの画面には何も出ないので、xhost の許可も要らず、学習中でも回せる（12-23 に学習 2 本の横で 1 本 約 1 分）。
#   撮った png は Claude が Read で読めば見える。表示の設定（カメラ・隠す物・目標の印・荷物・仮想の物）は上のデモと同じ。
#     SNAP=out/cnoid/wall SNAP_STEPS=1,9,1000 bash scripts/demo_cnoid.sh e2e_a1v_armA90_p15_wall_fl_vp_nxag_z
#   出力: <接頭辞>_ep<話>_s<step>.png（窓全体 1600×1000）と <接頭辞>_ep<話>_s<step>_scene.png（3D の画面だけを切り抜いたもの）、
#         ログ <接頭辞>.log（メッセージ欄と同じ字）。SNAP_EPOCH で checkpoint を変える（既定 best）。SNAP_CAM で視点を変える
if [ -n "${SNAP:-}" ]; then
  mkdir -p "$(dirname "$SNAP")"
  timeout -k 10 600 xvfb-run -a -s "-screen 0 1600x1000x24" env FONTCONFIG_FILE="$PWD/config/fontconfig_ja.conf" \
    CNOID_HIDE_BODIES="$HIDE" CNOID_TARGET_MARK="$TARGET" VIEWER_CAMERA="${SNAP_CAM:-$CAM}" \
    VIEWER_RESTORE_DIR=single_run/$RUN VIEWER_EPOCH="${SNAP_EPOCH:-best}" VIEWER_FPS=1000 VIEWER_EPISODES=$EPS \
    VIEWER_SNAPSHOT="$SNAP" VIEWER_SNAPSHOT_STEPS="${SNAP_STEPS:-1,250,500,1000}" VIEWER_LOG="$SNAP.log" \
    CNOID_VISUAL_MESHES=$VMESH CNOID_VISUAL_GLB=$VGLB $EXTRA \
    USE_CHOREONOID=1 OMP_NUM_THREADS=1 \
    /choreonoid_ws/install/bin/choreonoid --python scripts/eval_cnoid_viewer.py > "$SNAP.stdout" 2>&1 && RC=0 || RC=$?   # set -e でも止まらずに終了コードを拾う
  echo "[撮る] Choreonoid の終了コード $RC（0 が正常。139 は Segmentation fault: 画面の字に日本語を渡していないか、Bug 140）"
  # 3D の画面（Scene）だけを切り抜く。窓の配置は Choreonoid の既定で、1600×1000 のとき Scene は (272, 112)〜(1032, 577)
  python3 - "$SNAP" <<'PY'
import glob, sys
from PIL import Image
for f in sorted(glob.glob(sys.argv[1] + '_ep*_s*.png')):
    if f.endswith('_scene.png'):
        continue
    Image.open(f).crop((272, 112, 1032, 577)).save(f[:-4] + '_scene.png')
    print('[撮る]', f, '→', f[:-4] + '_scene.png')
PY
  grep -E "デモ\]|⚠️|⛔" "$SNAP.log" | grep -v "形態変化 [0-9]* 回目" | tail -8
  exit $RC
fi
# ⭐ 画面につながるかを先に確かめる（2026-10-05。つながらないと Qt が core dump して分かりにくい）
export DISPLAY="${DISPLAY:-:1}"
if ! timeout 5 xhost >/dev/null 2>&1; then
  echo "⛔ 画面 $DISPLAY に表示する許可がありません（Authorization required）。次の 1 行を打ってから、もう一度実行してください:"
  echo "    su ubuntu -s /bin/bash -c \"DISPLAY=$DISPLAY xhost +SI:localuser:root\""
  echo "   （コンテナの ubuntu はホストのデスクトップのユーザーと同じ uid 1000 なので、コンテナの中から許可を足せる。"
  echo "    再起動・ログアウトで消える。取り消しは + を - に）"
  exit 1
fi
env FONTCONFIG_FILE="$PWD/config/fontconfig_ja.conf" \
  CNOID_HIDE_BODIES="$HIDE" CNOID_TARGET_MARK="$TARGET" VIEWER_CAMERA="$CAM" \
  VIEWER_START_DELAY="${START_DELAY:-10}" VIEWER_DESIGN_PAUSE="${DESIGN_PAUSE:-1}" \
  VIEWER_RESTORE_DIR=single_run/$RUN VIEWER_EPOCH=best VIEWER_FPS=25 VIEWER_EPISODES=$EPS VIEWER_WARMUP="${WARMUP:-0}" \
  CNOID_VISUAL_MESHES=$VMESH CNOID_VISUAL_GLB=$VGLB $EXTRA \
  USE_CHOREONOID=1 OMP_NUM_THREADS=1 \
  /choreonoid_ws/install/bin/choreonoid --python scripts/eval_cnoid_viewer.py &
# ⭐ Ctrl+C で止まるようにする（2026-10-05）。⛔ Choreonoid は Ctrl+C（SIGINT）を受け付けず、ターミナルを握ったまま
#   動き続けた（ユーザーが ^C を何度押しても戻らなかった）。裏で起動し、Ctrl+C を受けたらこのスクリプトが強制終了させる
CPID=$!
trap 'echo; echo "[デモ] 停止します"; kill -9 $CPID 2>/dev/null' INT TERM
wait $CPID 2>/dev/null || true
