#!/usr/bin/env bash
# run_tripo_pipeline.sh: Tripo3D GLB → MuJoCo XML まで一発で通す
#
# 使い方:
#   bash scripts/run_tripo_pipeline.sh <GLB> <OUT_DIR> <XML_NAME>
#
# 例:
#   bash scripts/run_tripo_pipeline.sh \
#     data/my_arm/arm.glb \
#     data/my_arm \
#     my_arm
#
# 出力:
#   <OUT_DIR>/meshes/link_0.stl, link_1.stl, ...  (link-local STL)
#   <OUT_DIR>/<XML_NAME>.urdf                       (Choreonoid 可視化用)
#   <OUT_DIR>/<XML_NAME>_topology.json              (Stackelberg 形式)
#   assets/mujoco_envs/<XML_NAME>.xml               (RL 学習用)
#
# オプション環境変数:
#   JOINT_COLOR="255 0 255"   マーカー色 RGB（未指定なら自動キャリブレーション --auto-color）
#   JOINT_TOL=40              色検出 tolerance（JOINT_COLOR 指定時のみ有効）
#   JOINTS=""                 手動関節 Z 位置（例: "-0.07 0.277"）
#   LINK_NAMES=""             リンク名（例: "upper_arm forearm hand"）
#   RANGES=""                 関節可動域（例: "-60 60 -90 90 -45 45"）
#   GEARS=""                  アクチュエータゲイン（例: "150 100 80"）
#   EXPECT_JOINTS=3           Step 0 の検査で期待する関節の数（既定: LINK_NAMES の数 − 1、無ければ 3）
#   SKIP_POSE_CHECK=1         Step 0 の検査（check_glb_pose.py）を飛ばす
#   REAL_LENGTH="upper_arm=0.40"  1 本のリンクの実寸（m）。全体をその倍率で拡大縮小し、骨格の比は絵のまま（予備審査 Q115、2026-12-14）

set -euo pipefail

GLB="${1:?第1引数に GLB ファイルパスを指定してください}"
OUT_DIR="${2:?第2引数に出力ディレクトリを指定してください}"
XML_NAME="${3:-tripo_arm}"

JOINT_COLOR="${JOINT_COLOR:-}"     # 空 = 自動キャリブレーション
JOINT_TOL="${JOINT_TOL:-40}"
JOINTS="${JOINTS:-}"
LINK_NAMES="${LINK_NAMES:-}"
RANGES="${RANGES:-}"
GEARS="${GEARS:-}"

echo "=========================================="
echo "  run_tripo_pipeline.sh"
echo "  GLB     : $GLB"
echo "  OUT_DIR : $OUT_DIR"
echo "  XML_NAME: $XML_NAME"
echo "=========================================="

# ----------------------------------------------------------------
# Step 0: M2 の後の検査（マーカーの数と関節の高さの広がり）。通らなければ M3 へ進めない
# ----------------------------------------------------------------
# ⭐ 2026-11-13: 修論 3.6 は「M2 の後にマーカーの数と関節の高さの広がりを検査し、通らなければ M3 へ進めない」と書くが、
#   このスクリプトは check_glb_pose.py を呼んでいなかった（ユーザー「見つけた食い違いは直して」）。
#   期待する関節の数は EXPECT_JOINTS（既定: LINK_NAMES があれば名前の数 − 1、無ければ 3）。
#   JOINTS（関節の高さを手で与える）を指定したときは色の検出を使わないので検査しない。SKIP_POSE_CHECK=1 で飛ばせる。
if [ -z "$JOINTS" ] && [ "${SKIP_POSE_CHECK:-0}" != "1" ]; then
  if [ -n "${EXPECT_JOINTS:-}" ]; then NJ="$EXPECT_JOINTS"
  elif [ -n "$LINK_NAMES" ]; then read -ra _N <<< "$LINK_NAMES"; NJ=$(( ${#_N[@]} - 1 ))
  else NJ=3; fi
  echo ""
  echo "[Step 0] M2 の後の検査（関節 ${NJ} 個を期待）"
  if ! python3 scripts/check_glb_pose.py "$GLB" --joints "$NJ"; then
    echo "ERROR: M2 の後の検査を通らなかった。M3 へ進まない（SKIP_POSE_CHECK=1 で飛ばせる）" >&2
    exit 1
  fi
fi

# ----------------------------------------------------------------
# Step 1: GLB → per-link STL (link-local) + Choreonoid URDF
# ----------------------------------------------------------------
echo ""
echo "[Step 1] GLB → STL + URDF"

STEP1_ARGS=(
  --glb        "$GLB"
  --out-dir    "$OUT_DIR/meshes"
  --urdf       "$OUT_DIR/${XML_NAME}.urdf"
  $(if [ -n "$JOINT_COLOR" ]; then echo "--joint-color $JOINT_COLOR --joint-tol $JOINT_TOL"; else echo "--auto-color"; fi)
)
[ -n "$JOINTS"     ] && STEP1_ARGS+=(--joints     $JOINTS)
[ -n "$LINK_NAMES" ] && STEP1_ARGS+=(--names       $LINK_NAMES)
# LINK_ROT="name1 deg1 [name2 deg2 ...]" 形式（例: LINK_ROT="hand 90"）
if [ -n "${LINK_ROT:-}" ]; then
  read -ra LR_VALS <<< "$LINK_ROT"
  for ((i=0; i<${#LR_VALS[@]}; i+=2)); do
    STEP1_ARGS+=(--link-rot "${LR_VALS[i]}" "${LR_VALS[i+1]}")
  done
fi

python3 scripts/glb_to_links.py "${STEP1_ARGS[@]}"

# ----------------------------------------------------------------
# Step 2: STL → topology.json (Stackelberg 形式)
# ----------------------------------------------------------------
echo ""
echo "[Step 2] STL → topology.json"

# mesh_to_params の parts は「可動リンクのみ」（各 part に関節が1つ対応する）。
# FIXED_BASE=1 のとき、最下段セグメント（固定台座）を Step 2 から除外する。
# LINK_NAMES 指定時は Step 1 の STL が <name>.stl で出力されるため、その順序を使う。
MP_NAMES=""
if [ -n "$LINK_NAMES" ]; then
  read -ra NAME_ARR <<< "$LINK_NAMES"
  START=0
  [ "${FIXED_BASE:-0}" = "1" ] && START=1
  PARTS=""
  for ((i=START; i<${#NAME_ARR[@]}; i++)); do
    PARTS+=" $OUT_DIR/meshes/${NAME_ARR[i]}.stl"
    MP_NAMES+=" ${NAME_ARR[i]}"
  done
else
  PARTS=$(ls "$OUT_DIR/meshes"/link_*.stl 2>/dev/null | sort) || true
  if [ "${FIXED_BASE:-0}" = "1" ]; then
    PARTS=$(echo "$PARTS" | tail -n +2)
  fi
fi
if [ -z "${PARTS// /}" ]; then
  echo "ERROR: $OUT_DIR/meshes に STL が見つかりません" >&2
  exit 1
fi

# ⚠️ Bug 34（2026-09-04）: 出力名を run 名で分ける。
# 以前は $OUT_DIR/topology.json 固定だったので、**同じスケッチを平面と縦型の両方で通すと
# 後の方が前を黙って上書きした**（B1・B2・A2 で実際に起きた）。XML は run 名なので残るが、
# 中間ファイルから作り直すと別物が出る。XML と中間の対応が壊れるのが危ない。
TOPO="$OUT_DIR/${XML_NAME}_topology.json"

STEP2_ARGS=(
  --parts    $PARTS
  --output   "$TOPO"
  --validate
)
# Bug 27（2026-09-02）: OBB 主軸長は分割境界のマーカー球を含んで 18〜20 % 過大。
# Step 1 が出す関節間距離で bone_offset を置き換える。
[ -f "$OUT_DIR/meshes/joints.json" ] && STEP2_ARGS+=(--joints-json "$OUT_DIR/meshes/joints.json")
# VERTICAL=1: 根元ヨー + 以降ピッチ、ボーンは +Z（tripo_arm_v3 と同じ構造）。
# 従来は軸を (0,0,1) 決め打ち・ボーンを +X 固定にしていたため、入力メッシュが縦型でも
# 必ず水平面内の平面アームになっていた（2026-09-02 是正）。
# ⚠️ 台座が可動リンクになるので FIXED_BASE=0 にすること。
[ "${VERTICAL:-0}" = "1" ] && STEP2_ARGS+=(--vertical)
# REAL_LENGTH="<リンク名>=<m>": 絵には寸法が無いので、利用者が 1 本の実寸を与えて全体の倍率を決める
# （2026-12-14、予備審査 Q115）。倍率は topology.json の length_scale に記録される。
[ -n "${REAL_LENGTH:-}" ] && STEP2_ARGS+=(--real-length "$REAL_LENGTH")
[ -n "$MP_NAMES" ] && STEP2_ARGS+=(--names $MP_NAMES)
[ -n "$GEARS"      ] && STEP2_ARGS+=(--gears $GEARS)

# --ranges は "lo hi lo hi ..." を "lo hi" "lo hi" ... に変換
if [ -n "$RANGES" ]; then
  R_ARGS=()
  read -ra R_VALS <<< "$RANGES"
  for ((i=0; i<${#R_VALS[@]}; i+=2)); do
    R_ARGS+=("${R_VALS[i]} ${R_VALS[i+1]}")
  done
  STEP2_ARGS+=(--ranges "${R_ARGS[@]}")
fi

python3 scripts/mesh_to_params.py "${STEP2_ARGS[@]}"

# ----------------------------------------------------------------
# Step 3: topology.json → MuJoCo XML
# ----------------------------------------------------------------
echo ""
echo "[Step 3] topology.json → MuJoCo XML"

python3 scripts/topology_to_xml.py \
  --topology "$TOPO" \
  --output   "assets/mujoco_envs/${XML_NAME}.xml" \
  --validate

# ----------------------------------------------------------------
# 完了メッセージ
# ----------------------------------------------------------------
echo ""
echo "=========================================="
echo "  完了！"
echo ""
echo "  Choreonoid 可視化:"
echo "    choreonoid --urdf $OUT_DIR/${XML_NAME}.urdf"
echo ""
echo "  RL 学習:"
echo "    choreonoid --no-window --python scripts/choreonoid_train.py \\"
echo "      cfg=pusher xml_name=${XML_NAME} \\"
echo "      max_epoch_num=200 num_threads=4 enable_wandb=false \\"
echo "      fix_skeleton=true +robot_param_scale=1 \\"
echo "      hydra.run.dir=single_run/${XML_NAME}_run"
echo "=========================================="
