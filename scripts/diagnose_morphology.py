#!/usr/bin/env python3
"""
diagnose_morphology.py: スケッチ由来の形態が、指定タスクに対してなぜ向く/向かないかを診断し、
専門知識のないユーザーにも読める言葉で助言を返す（第3章 M7、方針レビュー_2026-08-03.md ③⑦）。

判定器（良い/悪いのスコアを返す）から診断器（なぜ悪いか・次に何をすべきかを返す）への拡張。

3層構成:
  第1層（本スクリプト、学習不要・1秒）: XML の幾何だけで即答できる不適合
      - 目標に届かない / 対象に最初からめり込む / 目標が可動範囲の外（関節軸の想定違い）
  第2層（--run 指定時）: 学習後の収束形態から読む
      - gear が探索範囲の上限・下限に張り付くかを報告する（上限は張り付いた関節を候補に挙げるだけで、出力不足とは言わない。
        出力が足りていても張り付くことがある。理由は特定していない。系譜 9-360・9-382。
        下限は達成した形でも起きるので、単独では成否を言わない。修論 表 3.3・4.4.2.1）
  第3層（--run 指定時）: 行動トレースから読む
      - 一撃で吹き飛ばす / 押して止める / 静止保持 のどれに収束したか

使い方:
  # 第1層のみ（学習前に数秒で判定。Choreonoid 不要）
  python3 scripts/diagnose_morphology.py --xml tripo_arm_v2c_pj_short --task reach

  # 第1〜3層（学習済み run に対して。Choreonoid が必要）
  EVAL_RESTORE_DIR=single_run/tripo_pj_short USE_CHOREONOID=1 OMP_NUM_THREADS=1 \
    /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/diagnose_morphology.py
"""
import argparse
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import lsq_linear

# Choreonoid 経由（--python）で起動されると cwd がプロジェクト直下でも
# sys.path に入らないため、design_opt / khrylib を import できるようにする
sys.path.insert(0, os.getcwd())

ASSET_DIR = 'assets/mujoco_envs'

# 設計変数の探索範囲（design_opt/cfg/*.yml の geom_params / actuator_params と対応）
GEAR_LB, GEAR_UB = 20.0, 400.0
SIZE_LB, SIZE_UB = 0.03, 0.10
# ⭐ 9-329（軸6）: run の cfg でギア比・太さが設計変数でない（部品で固定）なら True。第2層の「範囲の端に張り付く」を判定しない
GEAR_FIXED = SIZE_FIXED = False
# 「境界に張り付いている」とみなす幅（探索範囲に対する割合）。
# 実測例: tripo_pj_short の size は 0.039/0.030/0.030（範囲 0.03〜0.10）で、
# これを「下限に張り付き」と読めるよう 20% を採る（5% では 0.039 を取りこぼした）
BOUND_TOL = 0.20


def parse_arm_xml(xml_path):
    """XML から腕の幾何とタスク対象の情報を取り出す（Choreonoid 不要）。"""
    root = ET.parse(xml_path).getroot()
    wb = root.find('worldbody')

    # 腕: worldbody の最初の body を根とし、子を辿ってカプセル長を集める
    arm_root = None
    cube = None
    for b in wb.findall('body'):
        if b.get('name') == 'cube':
            cube = b
        elif arm_root is None:
            arm_root = b
    if arm_root is None:
        raise ValueError('腕の body が見つかりません')

    base_pos = np.array([float(x) for x in arm_root.get('pos', '0 0 0').split()])

    lengths, radii, axes, offsets, dirs, ranges = [], [], [], [], [], []
    node = arm_root
    while True:
        child = node.find('body')
        if child is None:
            break
        # ⚠️ Bug 23: リンクの見た目の長さ（geom fromto）と、関節の取り付け位置（body pos）は
        # 別物である。運動学が決まるのは後者なので、両方を読んで突き合わせる。
        offsets.append(float(np.linalg.norm(
            np.array([float(x) for x in child.get('pos', '0 0 0').split()]))))
        g = child.find('geom')
        if g is not None and g.get('type') == 'capsule':
            ft = [float(x) for x in g.get('fromto').split()]
            vec = np.array(ft[3:6]) - np.array(ft[0:3])
            lengths.append(float(np.linalg.norm(vec)))
            dirs.append(vec / (np.linalg.norm(vec) + 1e-12))
            radii.append(float(g.get('size')))
        j = child.find('joint')
        if j is not None:
            axes.append(tuple(round(float(x)) for x in j.get('axis', '0 0 1').split()))
            rg = j.get('range')
            ranges.append(tuple(float(x) for x in rg.split()) if rg else None)
        node = child

    # ⭐ 9-144: 静的な障害物（関節を持たない worldbody 直下の body）。
    #   ⚠️ **判定器はこれまで柱の存在を一度も知らなかった**（`grep obstacle` で 0 件）。
    #   9-46 と同じ型（判定器が「無理」と言えないまま環境をいじる）を避けるために足した。
    obstacles = []
    for b in wb.findall('body'):
        if b is arm_root or b.get('name') == 'cube' or b.find('joint') is not None:
            continue
        g = b.find('geom')
        if g is None:
            continue
        bp = np.array([float(x) for x in b.get('pos', '0 0 0').split()])
        sz = [float(x) for x in g.get('size', '0').split()]
        typ = g.get('type', 'box')
        if typ == 'box' and len(sz) >= 3:
            half = np.array(sz[:3])
        elif typ in ('cylinder', 'capsule') and len(sz) >= 2:
            half = np.array([sz[0], sz[0], sz[1]])
        elif typ == 'sphere' and sz:
            half = np.array([sz[0]] * 3)
        else:
            continue
        obstacles.append(dict(name=b.get('name', '?'), pos=bp, half=half, type=typ))

    cube_info = None
    if cube is not None:
        cpos = np.array([float(x) for x in cube.get('pos', '0 0 0').split()])
        cg = cube.find("geom[@name='cube_geom']")
        half = float(cg.get('size').split()[0]) if cg is not None else 0.15
        cube_info = dict(pos=cpos, half=half)

    return dict(base_pos=base_pos, lengths=lengths, radii=radii, axes=axes,
                offsets=offsets, dirs=dirs, cube=cube_info, ranges=ranges,
                obstacles=obstacles)


def kinematic_reach(lengths, offsets):
    """関節の取り付け位置の連鎖から出る**実効リーチ**。

    第1層は長らくリンク長（geom）の総和だけでリーチを判定していたが、それは
    「各関節が前のリンクの先端にある」という**暗黙の仮定**に依存している。
    Bug 23 では生成器がこの仮定を破った XML を作り、診断は実効 0.504 m の腕に
    「総リーチ 0.802 m・余裕 0%」と答えた。仮定は明示して検算する。
    """
    if not lengths or not offsets:
        return sum(lengths)
    # offsets[i] = 「i 番目の子 body が親のどこに付いているか」。
    # 正常なら offsets[i+1] == lengths[i] になる。先端は offsets の連鎖 + 末端リンク。
    return sum(offsets[:len(lengths)]) + lengths[-1]


# ⭐⭐ Bug 50（2026-09-28）: **先端カプセルの半球キャップはリンク端より半径ぶん前に出る。**
#   第1層は長らくリンク長の連鎖だけで「届かない」と言っていたが、物理では
#   **半径ぶん遠くまで触れる**。`e2e_b1`（系譜 9-186）はこれで誤って棄却された
#   （判定 0.789 m・打点 0.850 m → 61 mm 不足。実際は 0.789 + 0.100 = 0.889 m で届いた）。
#
# ⛔⛔ **さらに悪いのは、その半径が設計変数であること**（`geom_params.size`）。
#   `body_params: {}` はリンク長を凍結するだけで太さは凍結しない。
#   ⚠️ 実測では両 run とも先端が**上限に張り付いていた**。
#
# ⭐⭐ **原則: 棄却するなら、設計空間の中で最も有利な値を使って棄却しなければならない。**
#   「棄却側だけが確実」（9-78）はそれを満たして初めて成り立つ。
#   ⚠️ 上限は cfg によって 0.08 と 0.10 がある（実測 8 本 / 24 本）。既定は広い方。
TIP_RADIUS_UB = 0.10   # design_opt/cfg/*.yml の geom_params.size.ub

# ⭐⭐⭐ Bug 51（2026-09-29）: **対象の初期位置は毎話 ±0.1 m 揺れる。**
#   `transit_execution()` が `reset_state(True)` を呼び、
#   `qpos = init_qpos + U(-0.1, +0.1, size=nq)` が **cube のスライド関節にも乗る**。
#   ⚠️ 著者は cube の**速度**ノイズだけ `qvel[cube_x_idx] = 0.0` で潰しており
#   （「Cube slide joints must start at rest regardless of add_noise」）、
#   ⛔ **同じ手当てが位置に対して行われていない。**
#   ⭐ 実測: 軌跡 4 本の cube 初期 x は 1.029 / 1.063 / 1.075 / 1.104（XML は 1.000）。
#
# ⭐⭐ **判定と助言で使うべき対象位置は逆である。**
#   ・**棄却**は「どの話でも届かない」を保証したいので、**最も有利（手前 = −noise）**で判定する
#   ・**助言**は「どの話でも届く」ようにしたいので、**最も不利（奥 = +noise）**で倍率を出す
#   ⛔ 両方を公称位置でやると、9-186 のように**話ごとに届いたり届かなかったりする形態**を
#     「通過」と答えてしまう。
CUBE_POS_NOISE = 0.10  # design_opt/envs/pusher.py reset_state(add_noise=True) の一様ノイズ幅

# ⭐ 系譜 9-339（2026-11-06）: 押しの助言は「最も奥の箱に触れる」だけでは足りない。
#   押せたかは「箱を 0.1 m 以上動かしたか」で判定している（修論 4.5.3・系譜 9-306）のに、
#   旧い倍率（短腕 2.11 倍）は触れる距離までしか含まず、奥の箱で 42〜45 / 50 に落ちた。
#   これは 9-11 の「余裕」ではなく、タスクの要求（押す距離）そのものなので助言にだけ足す。棄却には足さない。
#   `--push-stroke 0` で旧い倍率を再現する。
PUSH_STROKE = 0.10


def tip_radius(geo, ub=TIP_RADIUS_UB):
    """⭐ 判定に使う先端カプセルの半径。**設計空間の上限と実値の大きい方**。

    上限を使うと棄却が**厳しくなる側**（＝届くと見なす側）へ倒れる。
    棄却だけを保証する第1層では、これが安全な向きである。
    """
    radii = geo.get('radii') or []
    return max(float(radii[-1]) if radii else 0.0, float(ub))


def reach_annulus(lengths):
    """N リンク直列アームの到達可能な円環 (最小半径, 最大半径)。
    1本が他の総和より長いと中心付近に届かない穴ができる。"""
    total = sum(lengths)
    longest = max(lengths) if lengths else 0.0
    r_min = max(0.0, 2 * longest - total)
    return r_min, total


# bone_offset の探索範囲（cfg の body_params.offset、rel: true・±OFFSET_HALF）
OFFSET_HALF = 0.5
# ⭐ 9-329（軸6）: 長さの定数（届いたとみなす距離・障害物の横の余裕・動き出しの速さ・ホッケーの隙間）に掛ける縮尺。
#   run の cfg の `length_scale`（軸6 の pusher_ra15 は 0.2）か `--length-scale`。既定 1 ＝ 従来どおり（スケール表 J2）
LEN_SCALE = 1.0


def link_box(l, offset_half):
    """リンク 1 本の bone_offset の箱 (横の下限, 横の上限, 沿う向きの下限, 沿う向きの上限) [m]。

    offset_half が数なら初期値相対 ±offset_half（`rel: true`）。('rel_frac', 下, 上, 横) なら
    リンク長の倍率（9-150 の `rel_frac`、縦型の cfg は [0.5, 2.93, 0.5]。`xml_robot.py` と同じ箱）。
    ⛔ 2026-10-22（系譜 9-283 ⑤）: 以前は rel_frac を知らず ±0.5 m の箱を仮定し、長いリンクの上限を
    小さく見積もって、届く形態を棄却しえた（「棄却の側だけが確実」が崩れる）。"""
    if isinstance(offset_half, tuple) and offset_half[0] == 'bone_len':
        # ⭐ 9-329（軸6）: `bone_len`（向きを保って長さだけ、絶対値 [lb, ub]）。`only` のリンク（長さで見分ける）だけが動く
        _, lb, ub, only_lengths = offset_half
        e = 1e-9                  # lsq_linear は下限 < 上限を要求する（固定のリンク・横方向に極小の幅）
        if any(abs(l - x) < 1e-6 for x in only_lengths):
            return -e, e, lb, ub
        return -e, e, l - e, l + e
    if isinstance(offset_half, tuple):
        _, f_lo, f_up, f_lat = offset_half
        return -f_lat * l, f_lat * l, f_lo * l, f_up * l
    return -offset_half, offset_half, l - offset_half, l + offset_half


def design_shoulder_range(base_z, par, offset_half):
    """設計モードで肩が取りうる高さの範囲 (下限, 上限) [m]。柱（根元の関節軸に平行なリンク）の箱の、
    沿う向きの下限・上限の和を根元の高さに足す。柱が動かない箱（軸6 の `bone_len` で `only` に無い）では
    幅 0 の 1 点＝実際の肩の高さになる（2026-11-30、Bug 118 の残り（設計モードの肩の高さ））。"""
    return (base_z + sum(link_box(l, offset_half)[2] for l in par),
            base_z + sum(link_box(l, offset_half)[3] for l in par))


def link_max(l, offset_half):
    """リンク 1 本が設計で取りうる最大の長さ（箱の最も遠い角）。"""
    lat_lo, lat_hi, b_lo, b_hi = link_box(l, offset_half)
    return float(np.hypot(max(abs(b_lo), abs(b_hi)), max(abs(lat_lo), abs(lat_hi))))

# zonotope_chain_reach（9-91）の関節角格子の総点数の目安。多関節ほど1軸あたりの
# 分解能を落として予算に収める（steps ≈ ZONO_GRID_BUDGET ** (1/n)）。
# 実測: n=3, steps=15（3375点）で 1.4 秒（lsq_linear を素朴にループで呼んだ場合）。
ZONO_GRID_BUDGET = 4000
# ⭐ 2026-12-01（Bug 125）: B の「届く」の許容誤差 [m]。可動域の幅が 0 の関節だけの鎖では格子の余地 slack が 0 になり、
#   厳密に届く形でも lsq_linear の数値誤差（実測 1.7e-9 m まで）だけで棄却していた。1 µm は物理的に無視できる
REACH_TOL = 1e-6
ZONO_GRID_STEPS_MAX = 61  # 単関節などで無意味に細かくしない上限（frozen 版の既定と揃える）
# ⭐ 2026-12-01（Bug 126）: `chain3d_reach` の格子点の数の目安（3 関節なら 61 刻み、4 関節なら 31 刻み。粗くした分は余地に積む）
CHAIN3D_GRID_BUDGET = 1_000_000


def max_reach_after_design(lengths, offset_half=OFFSET_HALF):
    """リンク長が設計変数のとき、最適化で到達しうる最大リーチの「上限の目安」。

    offset は初期値相対 ±0.5 m（2成分）なので、単純には1リンクあたり
    sqrt((L+0.5)^2 + 0.5^2) まで伸ばせる計算になる。ただしこれは**過大評価**である:
    rrbot（初期 0.30 + 0.25 m）でこの式は 1.845 m を返すが、実測された最大リーチは
    1.44 m だった（目標 1.5 m に対し残距離 6.02 cm、実験系譜.md 4.3.2.1）。
    根ボディの offset が運動学的に不活性なこと等が効いていると見られるが、
    正確な上限は解析していない。したがって本関数の値は「これ以上は絶対に届かない」
    という上限としてのみ使い、「届く」の断定には使わない。"""
    return sum(link_max(l, offset_half) for l in lengths)


# ⭐ **機械可読の助言**（2026-09-27、指摘12 の連結子のため）。
#   ⚠️ **日本語の本文を正規表現で拾うのは脆い**ので、`scale_advice()` が呼ばれたら
#     その倍率をここに積む。`close_loop.py` がこれを読む。
#   ⭐ **表示は一切変えない**（`report()` は 'advice' を知らないので出力に出ない）。
ADVICE = []


def scale_advice(need):
    """必要倍率を返す。**判定を覆すのに必要な最小の変更**そのもの。

    Bug 22: 以前は `f'{need:.2f}'` で表示していたため**四捨五入で切り捨てられ**、
    助言どおりに直しても届かない形態が出た（必要 1.9846 倍 → 表示「1.98 倍以上」
    → 実際は 2 mm 足りず、同じ診断が再び却下した）。倍率は必ず**切り上げる**。
    この切り上げは維持する。

    ⚠️ 2026-09-07: **10% の余裕を上乗せする処理を撤去した。**
    導入時の理由は「下限ちょうどでは伸ばしきった特異姿勢でしか目標に触れられず、
    Reach では実質的に達成できない」だったが、実験で**否定された**。

      余裕 0%   −0.27 / −0.33      ← 最良
      余裕 5.3% −1.19 / −1.41
      余裕 10%  −1.66 / −3.42
      （各 2 seed・隣接条件も域が重ならない。実験系譜 9-11）

    到達タスクでは**余裕を広げるほど単調に悪化**し、別系統の縦型 3 点でも
    同じ傾向が再現した（9-29）。制御コストを 0 にしても差は残る（9-15）ので、
    ctrl コスト由来でもない。押しタスクでは腕が長いほど有利なので余裕は無害だが、
    **一律に上乗せする根拠は無い**。

    Wachter et al. (2018) / Ustun et al. (2019) の反実仮想説明・実行可能な救済が
    要請するのも「判定を覆すのに必要な**最小の**変更」であり、
    理論上の要件と実験結果がここで一致した（第2章 2.4）。
    """
    # ⚠️ 2026-11-30（Bug 118 の残り（ホッケー））: 0.01 刻みの値をそのまま渡すと、1.09 × 100 = 109.00000000000001 で
    #   1.10 に切り上がる（狙える向きの助言が 1.09 倍で通るのに 1.10 倍と答えた）。浮動小数点の誤差だけを許す
    _s = math.ceil(need * 100 - 1e-9) / 100
    ADVICE.append(_s)
    return _s
    ADVICE.append(_s)
    return _s


def planar_chain_reach(lengths, ranges_deg, d, dz, steps=61, floor_dz=None, d_hi=None, dz_hi=None):
    """B（9-72）: 可動域を入れた平面チェーンが点 (d, dz) に届くか。

    `d_hi`・`dz_hi` を渡すと、点ではなく長方形 [d, d_hi] × [dz, dz_hi] のどこかに届くかを見る
    （⭐ 2026-11-30、Bug 118 の残り（zxxz）: 押しで先端が箱の手前の面に触れうる位置は 1 点ではない）。
    渡さなければ従来どおりの点で、出力は前と同じ。

    零姿勢でチェーンは「上」(0, 1) を向き、関節 i は累積角 Σθ で回る
    （縦型アームはリンクが +Z、根元ピッチが ±90°）。

    ⚠️ **棄却の側だけが確実になるように作る。** 格子は連続な姿勢空間の標本でしかないので、
    「格子上で届かない」だけでは棄却できない。順運動学のリプシッツ定数
    （関節を δ 動かすと先端は高々 R·δ 動く）から**格子の隙間で届きうる余地**を見積もり、
    最小残距離がその余地を超えたときだけ「届かない」と言う。

    返り値: (判定できたか, 届くか, 最小残距離, 余地)
    """
    n = len(lengths)
    if n == 0 or n > 4:
        return False, True, 0.0, 0.0          # 想定外の構成では判定しない
    R = float(sum(lengths))
    if R <= 1e-9:
        return False, True, 0.0, 0.0
    grids = []
    for i in range(n):
        r = ranges_deg[i] if i < len(ranges_deg) and ranges_deg[i] else (-180.0, 180.0)
        grids.append(np.deg2rad(np.linspace(r[0], r[1], steps)))
    # 各関節の寄与は「その関節までの累積角」なので、順に積み上げる
    acc = grids[0]
    px = lengths[0] * np.sin(grids[0])
    py = lengths[0] * np.cos(grids[0])
    lo = py.copy()                    # ⭐ 各姿勢で関節・先端の最も低い高さ（床の判定用）
    for i in range(1, n):
        acc = acc[:, None] + grids[i][None, :]
        px = px[:, None] + lengths[i] * np.sin(acc)
        py = py[:, None] + lengths[i] * np.cos(acc)
        lo = np.minimum(lo[:, None], py)
        acc = acc.reshape(-1); px = px.reshape(-1); py = py.reshape(-1); lo = lo.reshape(-1)
    # 格子の隙間で届きうる余地: 1 関節あたり半刻み × リプシッツ定数 R、n 関節ぶん
    step_rad = max(float(np.deg2rad((ranges_deg[i][1] - ranges_deg[i][0]) if i < len(ranges_deg)
                                    and ranges_deg[i] else 360.0) / (steps - 1))
                   for i in range(n))
    slack = R * step_rad * n / 2.0
    if d_hi is None and dz_hi is None:
        dist = np.hypot(px - d, py - dz)
    else:
        # 長方形までの距離（内側なら 0）
        _dh = d if d_hi is None else d_hi
        _zh = dz if dz_hi is None else dz_hi
        dist = np.hypot(np.maximum(0.0, np.maximum(d - px, px - _dh)),
                        np.maximum(0.0, np.maximum(dz - py, py - _zh)))
    if floor_dz is not None:
        # ⭐⭐ 9-216: **途中の関節が床を割る姿勢は数えない**（9-214 で seed0 を落とした条件）。
        #   ⚠️ 棄却側の確実さ（9-78）を保つため、床も**余地 slack ぶん甘く**取る
        #     （格子点が床を僅かに割っても、隙間に床より上の姿勢がありうる）。
        dist = np.where(lo >= floor_dz - slack, dist, np.inf)
    dmin = float(dist.min())
    return True, dmin <= slack + REACH_TOL, dmin, slack     # Bug 125: 余地 0（可動域の幅 0）でも数値誤差で棄却しない


def obstacle_free_reach(lengths, radii, ranges_deg, d, dz, box, steps=None, floor_dz=None):
    """⭐ **柱を避けて目標に届く姿勢が存在するか**を、姿勢を 1 つ**目撃**して示す（9-144）。

    `planar_chain_reach` と同じ平面チェーンの規約（零姿勢は +Z、関節 i は累積角）。
    `box` は目標方向の平面へ射影した柱 `(d_lo, d_hi, z_lo, z_hi)`。

    ⚠️⚠️ **この関数は「棄却」を出さない。**
    標本は連続な姿勢空間の一部でしかないので、**見つからないことは存在しないことを意味しない**。
    ⭐ **第1層の「棄却側だけが確実」という保証（9-78）を壊さないため、
    見つかったときだけ確実なことを言う。**

    ⛔ Bug 83（2026-10-28）: 渡すのは**目標方向の鉛直面の中で振れるリンクだけ**（自分の関節軸に平行な根元の縦の
    リンクは除き、その長さは肩の高さとして `dz`・`box` から引いておく）。旧い作りは全リンクを渡して根元のヨー関節を
    ±180° のピッチとして数え、「到達」の許容も格子の余地（4 関節・刻み 15° で 644 mm）だったので、縦型アームで
    存在しない「避けて届く姿勢」を目撃していた（9-144 → 9-312）。
    ⭐ 到達姿勢は格子で探さず、**最後の 2 リンクを逆運動学で解いて作る**（先端は目標にちょうど届く）。
    関節角の格子に先端が 10 mm 以内で乗る姿勢は、届く姿勢の集合が細い（3 リンクなら 1 次元）ので、腕が長いほど
    ほとんど見つからない（3 倍に伸ばしても 0〜1 個だった）。前の n−2 関節は `steps` 刻みで走査する。
    `floor_dz` を渡すと、半径込みで床を割る姿勢を数えない。

    返り値: (判定したか, 到達姿勢の数, そのうち柱に触れない数, 最大の余裕[m])
    """
    n = len(lengths)
    if n < 2 or n > 4:
        return False, 0, 0, 0.0
    if steps is None:
        steps = {2: 1, 3: 721, 4: 121}[n]
    rng = [np.deg2rad(ranges_deg[i] if i < len(ranges_deg) and ranges_deg[i] else (-180.0, 180.0))
           for i in range(n)]
    # 前の n−2 関節の格子（累積角と、そこまでの関節の位置）
    if n > 2:
        g = [np.linspace(rng[i][0], rng[i][1], steps) for i in range(n - 2)]
        Q = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, n - 2)
    else:
        Q = np.zeros((1, 0))
    acc = np.zeros(len(Q))
    xs, ys = [np.zeros(len(Q))], [np.zeros(len(Q))]
    for i in range(n - 2):
        acc = acc + Q[:, i]
        xs.append(xs[-1] + lengths[i] * np.sin(acc))
        ys.append(ys[-1] + lengths[i] * np.cos(acc))
    a, b = float(lengths[-2]), float(lengths[-1])
    vx, vy = d - xs[-1], dz - ys[-1]
    r = np.hypot(vx, vy)
    can = (r <= a + b) & (r >= abs(a - b)) & (r > 1e-12)
    beta = np.arctan2(vx, vy)                      # P→目標の向き（累積角の規約）
    cg = np.clip((a * a + r * r - b * b) / (2 * a * np.maximum(r, 1e-12)), -1.0, 1.0)
    gam = np.arccos(cg)

    def wrap(x):
        return (x + np.pi) % (2 * np.pi) - np.pi
    sols = []
    for sgn in (1.0, -1.0):                        # 肘の 2 つの向き
        al = beta + sgn * gam                      # リンク n−1 の累積角
        ex, ey = xs[-1] + a * np.sin(al), ys[-1] + a * np.cos(al)
        de = np.arctan2(d - ex, dz - ey)           # リンク n の累積角
        q1, q2 = wrap(al - acc), wrap(de - al)
        okj = (can & (q1 >= rng[n - 2][0] - 1e-9) & (q1 <= rng[n - 2][1] + 1e-9)
               & (q2 >= rng[n - 1][0] - 1e-9) & (q2 <= rng[n - 1][1] + 1e-9))
        sols.append((okj, ex, ey))
    n_reach, n_free, best = 0, 0, 0.0
    d_lo, d_hi, z_lo, z_hi = box
    for okj, ex, ey in sols:
        m = int(okj.sum())
        if m == 0:
            continue
        n_reach += m
        pts = [(x[okj], y[okj]) for x, y in zip(xs, ys)] + [(ex[okj], ey[okj]), (np.full(m, d), np.full(m, dz))]
        free = np.ones(m, dtype=bool)
        margin = np.full(m, np.inf)
        for i in range(n):
            (ax, ay), (bx, by) = pts[i], pts[i + 1]
            rad = radii[i] if i < len(radii) else 0.0
            for t in np.linspace(0.0, 1.0, 15):
                qx = ax + (bx - ax) * t
                qy = ay + (by - ay) * t
                # 柱を半径ぶん膨らませて点と比べる
                inside = ((qx >= d_lo - rad) & (qx <= d_hi + rad) &
                          (qy >= z_lo - rad) & (qy <= z_hi + rad))
                free &= ~inside
                if floor_dz is not None:
                    free &= qy - rad >= floor_dz - 0.005
                out = np.maximum.reduce([d_lo - rad - qx, qx - (d_hi + rad),
                                         z_lo - rad - qy, qy - (z_hi + rad)])
                margin = np.minimum(margin, out)
        n_free += int(free.sum())
        if free.any():
            best = max(best, float(margin[free].max()))
    return True, n_reach, n_free, best


def zonotope_chain_reach(lengths, ranges_deg, d, dz, offset_half, budget=ZONO_GRID_BUDGET, d_hi=None, dz_hi=None):
    """B の設計モード版（9-91）: `planar_chain_reach` と対になる関数。

    `d_hi`・`dz_hi` を渡すと、点ではなく長方形 [d, d_hi] × [dz, dz_hi] のどこかに届くかを見る
    （⭐ 2026-11-30、Bug 118 の残り（設計モードの押しの B）: 凍結モードの `planar_chain_reach` と同じ。
    動かないリンクのある `bone_len`（軸6）では内側の穴ができ、最も手前の 1 点だけでは届く形を棄却しうる）。
    長方形の点も変数に足した箱制約つき最小二乗 `min ||A t − p||  s.t. t ∈ 箱, p ∈ 長方形` で厳密に解く。
    渡さなければ従来どおりの点で、出力は前と同じ。

    設計モードでは各リンクの bone_offset の (dx, dz) 成分が箱
    `[-offset_half, +offset_half] × [l-offset_half, l+offset_half]` の中で
    **独立に**動ける（`khrylib/robot/xml_robot.py` の `offset` type='xz'・`rel: true`。
    dz はリンクに沿った成分、dx は直交する成分。9-72/9-73 が dz だけを伸ばす近似を
    使っていたが、実際は dx も独立な自由度である）。

    関節角を固定すると、この2自由度×n本の生成子（各リンクにつき dx 方向・dz 方向の
    線分）のミンコフスキー和は**ゾノトープ**になる。ゾノトープは全生成子を
    上限・下限のどちらかに固定した 2^(2n) 個の角の凸包に一致するが、
    target への最短点は角ではなく辺・面の内部に来ることがあるため、
    角までの距離を使うと過大評価する（不健全）。

    正しい最短距離は**箱制約つき最小二乗**
    `min ||A t - target||^2  s.t. t ∈ box`（t は各リンクの (dx,dz) を並べた 2n 次元ベクトル、
    A の各列は「関節を固定したときのその生成子の向き」）として厳密に求まる
    （`scipy.optimize.lsq_linear`）。この最小化はリンク長方向には**連続最適化**なので、
    その方向の誤差は無い。誤差が残るのは依然として関節角を格子でしか走査できない点だけ
    であり、`planar_chain_reach` と同じ Lipschitz 定数の議論で slack を積む。

    格子点数は steps^n で増えるため、n が大きいほど1軸あたりの分解能を落として
    `budget` 点程度に収める（粗くした分は slack に反映されるので健全性は保たれる）。

    返り値: (判定できたか, 届くか, 最小残距離, 余地) — `planar_chain_reach` と同じ形式。
    """
    n = len(lengths)
    if n == 0 or n > 4:
        return False, True, 0.0, 0.0
    # Lipschitz 定数: 各生成子が取りうる最大の長さの総和（保守的な上限。
    # max_reach_after_design と同じ量 = 「これ以上速くは動けない」という緩めの上界でよい）
    R = max_reach_after_design(lengths, offset_half)
    if R <= 1e-9:
        return False, True, 0.0, 0.0

    steps = min(ZONO_GRID_STEPS_MAX, max(3, int(round(budget ** (1.0 / n)))))
    grids_deg = [(ranges_deg[i] if i < len(ranges_deg) and ranges_deg[i] else (-180.0, 180.0))
                 for i in range(n)]
    grids = [np.deg2rad(np.linspace(r[0], r[1], steps)) for r in grids_deg]

    # 各格子点における「各関節までの累積角」acc[i] = θ0+...+θi を一括で作る（n, M）
    mesh = np.meshgrid(*grids, indexing='ij')
    theta = np.stack([m.reshape(-1) for m in mesh], axis=0)
    acc = np.cumsum(theta, axis=0)
    cosA, sinA = np.cos(acc), np.sin(acc)

    # 生成子の箱: dx は [-h, h]、dz は [l-h, h+l]（9-73 と同じ「dz だけを伸ばす」箱の
    # 2次元版。dx0=0・dz0=l は零姿勢で直線に並ぶチェーンという前提で、既存の
    # max_reach_after_design と同じ前提を踏襲する）
    lo = np.empty(2 * n)
    hi = np.empty(2 * n)
    for i, l in enumerate(lengths):
        lo[2 * i], hi[2 * i], lo[2 * i + 1], hi[2 * i + 1] = link_box(l, offset_half)
    target = np.array([d, dz])
    rect = d_hi is not None or dz_hi is not None
    if rect:
        # 長方形の点 p も変数にする（A t − p を 0 へ）。lsq_linear は下限 < 上限を要求するので、幅 0 の辺には極小の幅を足す
        _e = 1e-9
        _dh = d if d_hi is None else float(d_hi)
        _zh = dz if dz_hi is None else float(dz_hi)
        lo = np.concatenate([lo, [d, dz]])
        hi = np.concatenate([hi, [max(_dh, d + _e), max(_zh, dz + _e)]])
        target = np.zeros(2)

    dmin = math.inf
    M = acc.shape[1]
    A = np.zeros((2, 2 * n + (2 if rect else 0)))
    if rect:
        A[:, 2 * n:] = -np.eye(2)
    for m in range(M):
        for i in range(n):
            c, s = cosA[i, m], sinA[i, m]
            A[:, 2 * i] = (c, -s)      # dx 方向の生成子
            A[:, 2 * i + 1] = (s, c)   # dz 方向の生成子
        res = lsq_linear(A, target, bounds=(lo, hi))
        dist = float(np.linalg.norm(A @ res.x - target))
        if dist < dmin:
            dmin = dist
            if dmin <= 1e-9:
                break  # 厳密に届く格子点が見つかった。棄却しないと確定してよい

    step_rad = max(float(np.deg2rad(r[1] - r[0]) / (steps - 1)) for r in grids_deg)
    slack = R * step_rad * n / 2.0
    return True, dmin <= slack + REACH_TOL, float(dmin), float(slack)     # Bug 125


def _rotmats(axis, angles):
    """軸 `axis` まわりに `angles`（rad の配列）だけ回す回転行列を並べる (len, 3, 3)（ロドリゲスの式）。"""
    a = np.asarray(axis, dtype=float)
    a = a / (np.linalg.norm(a) + 1e-12)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    t = np.asarray(angles, dtype=float)[:, None, None]
    return np.eye(3)[None] + np.sin(t) * K[None] + (1.0 - np.cos(t)) * (K @ K)[None]


def chain3d_reach(lengths, dirs, axes, ranges_deg, d, dz, d_hi=None, dz_hi=None, budget=CHAIN3D_GRID_BUDGET):
    """B の凍結モードで、振れる鎖が 1 つの平面の鎖にならないときの到達判定（⭐ 2026-12-01、Bug 126）。

    `planar_chain_reach` は振れるリンクが零姿勢で真上を向き、すべて同じ軸のまわりに回ると仮定する。
    振れる軸が x と y で混ざる配置（軸の枝刈りの z-z-x-y など）や、途中のねじれの関節が後ろの軸を回す配置では、
    腕が面から出るので、平面の鎖の届く範囲は実際より狭いことがある（＝届く形を棄却しうる）。
    ここでは肩（柱の上端）を原点に、各リンクの向き `dirs`・関節の軸 `axes`（どちらも自分のボディの系。
    ボディの姿勢は単位行列＝`parse_arm_xml` と同じ前提）で 3 次元の順運動学を角度の格子で解き、
    先端の (根元の軸からの水平の距離, 肩からの高さ) を目標の点 (d, dz)（`d_hi`・`dz_hi` なら長方形）と比べる。
    根元の旋回は自由とみなす（可動域が狭くても届く範囲を広く見る側なので、棄却の確実さは保たれる）。

    ⚠️ 棄却の側だけが確実: 関節 i を δ 回すと先端は高々 δ·ρ_i 動く（ρ_i は関節 i から先のリンク長の和）。
    (水平の距離, 高さ) への写像は 1-リプシッツなので、格子の半刻みの寄与を足した余地を超えたときだけ棄却する。

    返り値: (判定できたか, 届くか, 最小残距離, 余地) — `planar_chain_reach` と同じ形式。
    """
    n = len(lengths)
    if n == 0 or n > 5:
        return False, True, 0.0, 0.0
    rng = [ranges_deg[i] if i < len(ranges_deg) and ranges_deg[i] else (-180.0, 180.0) for i in range(n)]
    steps = min(ZONO_GRID_STEPS_MAX, max(5, int(budget ** (1.0 / n))))
    P = np.zeros((1, 3))
    Rm = np.eye(3)[None]
    slack = 0.0
    for i in range(n):
        lo_i, hi_i = float(rng[i][0]), float(rng[i][1])
        k = 1 if hi_i - lo_i <= 1e-12 else steps          # 可動域の幅 0 は 1 点で厳密
        g = np.deg2rad(np.linspace(lo_i, hi_i, k))
        if k > 1:
            slack += np.deg2rad(hi_i - lo_i) / (k - 1) / 2.0 * float(sum(lengths[i:]))
        Rm = np.einsum('mij,sjk->msik', Rm, _rotmats(axes[i], g)).reshape(-1, 3, 3)
        v = float(lengths[i]) * np.asarray(dirs[i], dtype=float)
        P = np.repeat(P, k, axis=0) + Rm @ v
    r = np.hypot(P[:, 0], P[:, 1])
    z = P[:, 2]
    if d_hi is None and dz_hi is None:
        dist = np.hypot(r - d, z - dz)
    else:
        _dh = d if d_hi is None else d_hi
        _zh = dz if dz_hi is None else dz_hi
        dist = np.hypot(np.maximum(0.0, np.maximum(d - r, r - _dh)),
                        np.maximum(0.0, np.maximum(dz - z, z - _zh)))
    dmin = float(dist.min())
    return True, dmin <= slack + REACH_TOL, dmin, float(slack)


def _either_side(fn, ranges):
    """⭐ 2026-12-01（Bug 126）: 平面の鎖の B を、面の両側で見る。

    根元が旋回できる腕は、根元を 180° 回して反対側へ倒れて届く（鎖の面の中で目標を −d に置くのと同じ）。
    旧は +d の側だけを見ていたので、可動域が左右非対称（例: 肩 −132〜−17°）の腕で届く目標を棄却しえた。
    反対側は可動域を左右反転した鎖と同じ（横の箱は左右対称なので設計モードも同じ）。
    根元の可動域が狭くて回れない腕でも両側を見るのは、届く範囲を広く見る側なので棄却の確実さは保たれる。
    可動域がすべて左右対称なら反対側は同じ値なので 1 回で済ませる（出力は旧と同じ）。
    返り値: `fn(ranges)` と同じ形式。届く側があればその側、無ければ余地を引いた残りが小さい側。"""
    r1 = fn(ranges)
    sym = all((not rg) or abs(float(rg[0]) + float(rg[1])) < 1e-9 for rg in ranges)
    if sym:
        return r1
    r2 = fn([_mirror_rng(rg) for rg in ranges])
    if not (r1[0] and r2[0]):
        return (False, True, 0.0, 0.0)
    if r1[1] or r2[1]:
        return r1 if r1[1] else r2
    return r1 if (r1[2] - r1[3]) <= (r2[2] - r2[3]) else r2


def _has_walls(xml_name):
    """XML に壁の body があるか（ホッケーかどうかの判別に使う）。"""
    if not xml_name:
        return False
    try:
        import xml.etree.ElementTree as _ET
        r = _ET.parse(os.path.join(ASSET_DIR, f'{xml_name}.xml')).getroot()
        wb = r.find('worldbody')
        return any((b.get('name') or '').startswith('wall_') for b in (wb.findall('body') if wb is not None else []))
    except Exception:
        return False


def shot_directions(puck, goal_x, goal_half_y, walls_y):
    """パックから**ゴールへ通る向き**を幾何で列挙する（9-178）。

    ⭐ 直接シュートと、左右の側壁で 1 回反射するシュート（鏡像法）を出す。
    ⚠️ **鏡像法は反射が弾性であることを前提にする。**9-177 で e=0.75 の反射を
    実装し、実走で反射解が 7 通りあることを確認済み（それ以前は 0 通りで、
    この前提自体が成り立っていなかった。9-80 の訂正と同じ轍を踏まないこと）。

    返り値: 単位ベクトルのリスト
    """
    px, py = float(puck[0]), float(puck[1])
    dirs = []
    for gy in (-goal_half_y, 0.0, goal_half_y):          # ゴール口の端と中央
        v = np.array([goal_x - px, gy - py], dtype=float)
        n = np.linalg.norm(v)
        if n > 1e-9:
            dirs.append(v / n)
        # 側壁での鏡像（ゴールを壁の向こうへ折り返して直線で狙う）
        for wy in walls_y:
            v2 = np.array([goal_x - px, (2.0 * wy - gy) - py], dtype=float)
            n2 = np.linalg.norm(v2)
            if n2 > 1e-9:
                dirs.append(v2 / n2)
    return dirs


def _mirror_rng(r):
    return None if not r else (-float(r[1]), -float(r[0]))


def strike_model(geo):
    """⭐ Bug 122（2026-11-30）: ホッケーの打点の判定で、腕をどの平面の鎖として数えるか。

    ⛔ 旧は腕の型によらず、全リンクを 1 つの鉛直面の鎖（零姿勢で上向き、肩の高さ 0）として数えていた。
      - 縦型（根元 z・残り y）: 根元の旋回を「面の中で倒れる関節」として数えるので、実際より自由が多く、
        棄却が甘い（`e2e_hockey_s035`・`_tiny`・`e2e_b1v` を通していた）。
      - 水平の平面の腕（全軸 z）: 水平に振れる腕を鉛直面の鎖として数えるので、根元の可動域が狭いと誤って棄却する
        （`tripo_arm_v2c_pj_mid_phys_arm171_fix1`、根元 0° 固定）。⇒ 棄却の側だけが確実（9-78）が破れていた。
    返り値の kind:
      'vert'  : 根元の軸が鉛直で根元のリンクが真上、2 本目以降は同じ水平軸（逆向き可）でリンクが真上。
                根元のリンクは肩の高さを上げるだけで、残りを鉛直面の鎖として解く。根元の向きは自由とみなす
                （根元の可動域を無視するのは甘い側なので、棄却の確実さは保たれる）。
      'horiz' : 全軸が鉛直で、零姿勢で全リンクが同じ水平の向き。水平の平面の鎖として解く（前 → 鎖の「上」、横 → 「右」）。
      'other' : それ以外（zxxz・ねじれのある型・pusher ほか）は従来どおり（全リンクを 1 つの鉛直面の鎖）。
    """
    L = list(geo.get('lengths') or [])
    ax = list(geo.get('axes') or [])
    dv = list(geo.get('dirs') or [])
    rg = (list(geo.get('ranges') or []) + [None] * len(L))[:len(L)]
    base = np.asarray(geo.get('base_pos', (0.0, 0.0, 0.0)), dtype=float)
    if not L or len(ax) != len(L) or len(dv) != len(L):
        return dict(kind='other')
    A = [np.asarray(a, dtype=float) / (np.linalg.norm(a) + 1e-12) for a in ax]
    D = [np.asarray(d, dtype=float) / (np.linalg.norm(d) + 1e-12) for d in dv]
    ez = np.array([0.0, 0.0, 1.0])
    if all(abs(abs(float(a @ ez)) - 1.0) < 1e-6 for a in A):
        if all(abs(float(d @ ez)) < 1e-6 for d in D) and all(float(D[0] @ d) > 0.99 for d in D):
            # 軸が −z の関節は角の向きが逆
            rng = [r if float(a @ ez) > 0 else _mirror_rng(r) for r, a in zip(rg, A)]
            fwd = D[0]
            return dict(kind='horiz', ranges=rng, base=base, fwd=fwd, lat=np.cross(ez, fwd))
        return dict(kind='other')
    if (len(L) >= 2 and abs(abs(float(A[0] @ ez)) - 1.0) < 1e-6 and float(D[0] @ ez) > 0.99
            and all(abs(float(a @ ez)) < 1e-6 and abs(float(a @ A[1])) > 0.99 for a in A[1:])
            and all(float(d @ ez) > 0.99 for d in D[1:])):
        rng = [r if float(a @ A[1]) > 0 else _mirror_rng(r) for r, a in zip(rg[1:], A[1:])]
        return dict(kind='vert', ranges=rng, base=base)
    return dict(kind='other')


def strikeable(lengths, ranges_deg, d_strike, puck, dirs, puck_z,
               floor_z=None, yaw_root=False, base_z=0.0, stop_at_first=False, model=None):
    """パックを `dirs` のどれかへ飛ばせる打点に届くか。

    打点 S = P − d_strike·û（先端は飛ばしたい向きの**反対側**に触れる）。
    ⚠️ **棄却の側だけが確実**になるよう、`planar_chain_reach` の
    「判定できたか」と余裕をそのまま使う（9-78 の設計）。

    返り値: (届く向きの数, 全向き数, 1 つでも届くのに要る最小の水平距離)
    `stop_at_first`: 届く向きが 1 つ見つかったら数えるのをやめる（倍率の二分探索用。届く向きの数と距離は途中までの値）
    """
    # ⭐⭐ 9-216: 2 つの前提を**別々のスイッチ**にした（効果を分けて測るため）。
    #   `yaw_root`: 根元の関節が鉛直軸なら、根元リンクは**倒れずに肩の高さを上げるだけ**。
    #     ⛔ 旧は平面内で倒れる関節として扱い、根元が床へ潜る姿勢まで数えていた。
    #   `floor_z`: **途中の関節が床を割る姿勢は数えない。**
    #   ⭐ Bug 122: `model`（`strike_model(geo)`）を渡すと、腕の型に合わせて数える。`lengths` は倍率を掛けた長さでよい
    #     （台座の位置は据え置き。`make_scaled_arm.py` と同じ）。
    kind = (model or {}).get('kind', 'other')
    if kind in ('vert', 'horiz'):
        bxy = np.asarray(model['base'][:2], dtype=float)
        if kind == 'vert':
            z0 = float(model['base'][2]) + float(lengths[0])
            Lc = list(lengths[1:])
            # 根元を回して背を向け、後ろへ倒れて届く姿勢もある（可動域を左右に反転した鎖）
            variants = [list(model['ranges']), [_mirror_rng(r) for r in model['ranges']]]
            fdz = None if floor_z is None else float(floor_z) - z0
        else:
            Lc = list(lengths)
            variants = [list(model['ranges'])]
            fdz = None
        ok, need = 0, float('inf')
        for u in dirs:
            S = np.asarray(puck[:2], dtype=float) - d_strike * np.asarray(u, dtype=float) - bxy
            if kind == 'vert':
                d, dz = float(np.hypot(S[0], S[1])), float(puck_z) - z0
            else:
                d, dz = float(S @ model['lat'][:2]), float(S @ model['fwd'][:2])
            hit = False
            for Rc in variants:
                done, reach, _dmin, _slack = planar_chain_reach(Lc, Rc, d, dz, steps=41, floor_dz=fdz)
                if (not done) or reach:
                    hit = True
                    break
            if hit:
                ok += 1
            need = min(need, float(np.hypot(S[0], S[1])))
            if stop_at_first and ok:
                break
        return ok, len(dirs), need
    L, Rg, z0 = list(lengths), list(ranges_deg or []), 0.0
    if yaw_root and len(L) > 1:
        z0 = float(base_z) + float(L[0])
        L, Rg = L[1:], Rg[1:]
    fdz = None if floor_z is None else float(floor_z) - z0
    ok = 0
    need = float('inf')
    for u in dirs:
        S = np.asarray(puck[:2], dtype=float) - d_strike * np.asarray(u, dtype=float)
        d = float(np.hypot(S[0], S[1]))
        done, reach, _dmin, _slack = planar_chain_reach(L, Rg, d, float(puck_z) - z0, steps=41,
                                                        floor_dz=fdz)
        if (not done) or reach:
            ok += 1
        need = min(need, d)
        if stop_at_first and ok:
            break
    return ok, len(dirs), need


def split_pillar(lengths, dirs, axes, ranges):
    """非平面の腕のリンクを「肩の高さを上げる柱」と「振れる鎖」に分ける。

    返り値: (par, perp, perp_rng, perp_parts, exact)
      par        : 柱のリンク長（根元から続く、自分の関節軸に平行なリンクだけ）
      perp       : 振れる鎖のリンク長。柱より先で自分の軸に平行なリンク（ねじれの関節）は前のリンクへ足してある
      perp_rng   : perp の各リンクの関節の可動域（足したねじれの関節の可動域は先端の位置に効かないので捨てる）
      perp_parts : perp の各要素を作った元のリンク長の組（設計モードで 1 本ずつ伸ばすため）
      exact      : 足したねじれのリンクがすべて「前のリンクと同じ向き」かつ「後ろに振れる関節が無い（先端側）」なら True（延長が厳密）
                   途中のねじれの関節は後ろの関節の軸を回すので、腕は面から出て届く範囲が平面の鎖より広がる。延長は厳密でない

    ⭐ 2026-11-30（Bug 118 の残り（zxxz））: 旧は「自分の軸に平行」なリンクを位置によらず柱に入れていた。
      `e2e_a1v_ax_zxxz` の先端のリンク（軸 z・向き z）が柱に入り、肩の高さが 0.516 m（正しくは 0.240 m）、
      先端のリンクが B の鎖から抜けて、可動域の判定がどの倍率でも棄却していた。
      ねじれの関節は自分のリンクを自分の向きのまわりに回すだけなので、先端の位置は動かない
      （リンクは前のリンクに固く付いている）。前のリンクと同じ向きなら長さの延長と同じ。
    """
    par, perp, perp_rng, perp_parts = [], [], [], []
    exact = True
    prev_dir = None
    merged_twist = False
    rngs = list(ranges or []) + [None] * len(lengths)
    for l, dv, ax, rg in zip(lengths, dirs, axes, rngs):
        a = np.array(ax, dtype=float)
        a = a / (np.linalg.norm(a) + 1e-12)
        twist = abs(float(np.dot(dv, a))) > 0.99
        if twist and not perp:
            par.append(l)
        elif twist:
            if prev_dir is None or float(np.dot(dv, prev_dir)) < 0.99:
                exact = False
            perp[-1] += l
            perp_parts[-1].append(l)
            merged_twist = True
        else:
            if merged_twist:
                exact = False          # 途中のねじれの関節の後ろに振れる関節がある
            perp.append(l); perp_rng.append(rg); perp_parts.append([l])
        prev_dir = np.asarray(dv, dtype=float)
    return par, perp, perp_rng, perp_parts, exact


def layer1(geo, task, target, length_frozen=True, spread_y=0.0, offset_half=OFFSET_HALF,
           tip_ub=TIP_RADIUS_UB, cube_noise=CUBE_POS_NOISE, push_stroke=PUSH_STROKE, fix_base=False):
    """第1層: 幾何だけで即答できる不適合。(所見リスト, 致命的か) を返す。

    fix_base: `+fix_base=true`（根元の柱の骨を設計変数から外す。`xml_robot.py` の base_fixed）。
      設計モードの非平面の腕で、柱の横のずれ（下の `_pillar_lat`）を 0 にするためだけに使う。
      既定 False は柱が横にずれうるとして見る（棄却の側に甘い＝確実な側）。"""
    findings = []
    fatal = False
    base = geo['base_pos']
    lengths = geo['lengths']
    r_min, r_now = reach_annulus(lengths)
    axes = geo['axes']
    planar = len(set(axes)) == 1  # 全関節が同一軸 = 単一平面内でしか動かない

    findings.append(('info', f'腕の構成: {len(lengths)}関節・設計図の総リーチ {r_now:.3f} m'
                             f'（各リンク {", ".join(f"{l:.3f}" for l in lengths)} m）'))

    # Bug 23: リンク長の総和は「各関節が前のリンクの先端にある」ときしか実効リーチと一致しない。
    # 一致しない XML は、リンクが重なるか離れるかしており、判定の前提が崩れている。
    r_kin = kinematic_reach(lengths, geo.get('offsets', []))
    if abs(r_kin - r_now) > 1e-4:
        fatal = True
        findings.append(('fatal',
            f'**この XML は壊れています**（リンク長と関節の取り付け位置が矛盾）。\n'
            f'      リンク長の総和は {r_now:.4f} m ですが、関節位置の連鎖から出る'
            f'**実効リーチは {r_kin:.4f} m** しかありません。\n'
            f'      → リンクが互いに重なっています。XML の `body pos` を各リンクの長さに合わせてください。\n'
            f'      　（この不一致を見逃すと、届かない腕を「届く」と判定します。Bug 23 の再発）'))
        r_now = r_kin      # 以降の判定は実効値で行う
    if length_frozen:
        r_max = r_now
        findings.append(('info', 'リンク長は固定されているため、この長さのまま判定します'))
    else:
        r_max = max_reach_after_design(lengths, offset_half)
        findings.append(('warn', f'リンク長が最適化対象のため、設計図の長さだけでは判定できません。\n'
                                 f'      理論上の上限は約 {r_max:.3f} m ですが、これは**過大評価**です'
                                 f'（rrbot では同じ計算が 1.845 m を返す一方、実測の最大リーチは 1.44 m でした）。\n'
                                 f'      → 以下の判定は「届かない」側だけが確実で、「届く」側は保証できません。'))
    if r_min > 1e-6:
        findings.append(('info', f'到達可能な範囲は半径 {r_min:.3f}〜{r_max:.3f} m のドーナツ状'
                                 f'（1本のリンクが長すぎて中心付近には届きません）'))

    # ⭐ 2026-11-30（Bug 118）: 倍率の助言は「距離 dist に届くのに要る最小の倍率」をこの関数で出す。
    #   平面の腕は届く範囲が倍率に比例するので dist / r_max。長さが固定の非平面の腕は下で置き換える
    #   （肩の高さを決める柱も一緒に伸びるので、高さの差が比例しない）。None は「伸ばしても届かない」。
    def _need_scale(dist):
        return dist / r_max

    def _adv(dist):
        _s = _need_scale(dist)
        return f'{scale_advice(_s):.2f}' if _s is not None else '—（10 倍に伸ばしても届かない）'

    # 非平面アームでは「リンク長の総和＝水平リーチ」が成り立たない。根元の関節軸に平行なリンクは、
    # その軸まわりの回転では水平に伸びず**肩の高さを上げるだけ**である
    # （tripo_arm_v3 の根元 0.202 m の鉛直支柱がこれ。総和 1.002 m に対し水平限界は 0.797 m）。
    # 判定は変えず警告に留める: 正確な水平リーチは関節可動域込みの順運動学が要り、本層の範囲外。
    # ⚠️ geom の fromto は**そのボディのローカル系**なので、世界座標の軸と比べても意味がない。
    # 各リンクを「自分自身の関節軸」と比べる: 軸に平行なリンクはその関節では振れない。
    # ⭐ Bug 118 の残り（zxxz）: 柱は根元から続く分だけ。先のねじれのリンクは前のリンクの延長（`split_pillar`）。
    if not planar and geo.get('dirs') and len(axes) == len(lengths):
        par, perp, perp_rng, perp_parts, twist_exact = split_pillar(
            lengths, geo['dirs'], axes, geo.get('ranges'))
        twist_merged = any(len(p) > 1 for p in perp_parts)
        # ⭐ 2026-12-01（Bug 126）: B の平面の鎖が厳密か。振れる関節（ねじれでない関節）の軸がすべて同じ向き（逆向き可）で、
        #   零姿勢のリンクが真上を向くときだけ、鎖は 1 つの鉛直面の中で動く。逆向きの軸の関節は角の向きが逆なので
        #   可動域を左右反転して渡す（`perp_rng_b`）。厳密でない（x と y が混ざる・真上を向かない・途中のねじれの関節が
        #   後ろの軸を回す）ときは、凍結モードは 3 次元の `chain3d_reach`、設計モードは B で棄却しない。
        #   旧は軸の向きを見ずに平面の鎖として解き、腕が面から出て届く形を棄却しえた（assets の XML には該当なし、
        #   軸の枝刈りの配置には z-z-x-y などがある）
        _post = list(zip(lengths[len(par):], list(geo['dirs'])[len(par):], list(axes)[len(par):],
                         (list(geo.get('ranges') or []) + [None] * len(lengths))[len(par):len(lengths)]))
        _swing = []
        for _l, _dv, _ax, _rg in _post:
            _a = np.asarray(_ax, dtype=float)
            _a = _a / (np.linalg.norm(_a) + 1e-12)
            if abs(float(np.dot(_dv, _a))) <= 0.99:
                _swing.append((_a, np.asarray(_dv, dtype=float)))
        _ez = np.array([0.0, 0.0, 1.0])
        perp_planar = bool(_swing) and all(abs(abs(float(_a @ _swing[0][0])) - 1.0) < 1e-6 and float(_dv @ _ez) > 0.99
                                           for _a, _dv in _swing)
        perp_rng_b = ([_r if float(_a @ _swing[0][0]) > 0 else _mirror_rng(_r) for _r, (_a, _dv) in zip(perp_rng, _swing)]
                      if perp_planar else list(perp_rng))
        # 凍結モードで 3 次元で解くのは、平面の鎖が厳密でないとき（ねじれの延長が厳密でないときも含む）
        use_3d = length_frozen and (not perp_planar or (twist_merged and not twist_exact))
        if par and perp:
            # ⚠️ **設計モードでは「寄与するリンクだけ」を伸ばす**（2026-09-11 修正、9-73）。
            #   旧実装は r_max に全リンクを伸ばした値を入れた直後、ここで**伸ばしていない**
            #   perp の合計から lim を出して min を取っていた。結果として
            #   **設計モードでも凍結モードと同じ判定になり**、「届かない側だけが確実」と
            #   表示しながら成長で救えるはずの形態を棄却していた（e2e_b1v で実測）。
            #   根元の鉛直リンクは伸ばしても水平到達に効かない（Bug 24 と同じ理由）ので、
            #   伸ばす対象は perp に限る。
            if length_frozen:
                l_h = sum(perp)
                shoulder_z = float(base[2]) + sum(par)
                grow_note = ''
            else:
                # 足したねじれのリンクも 1 本ずつ伸ばせるので、元のリンクごとに上限を取る（上界の側）
                l_h = sum(link_max(l, offset_half) for p in perp_parts for l in p)
                shoulder_z = float(base[2]) + sum(par)
                grow_note = (f'（水平に効くリンクだけを最大まで伸ばした場合。'
                             f'伸ばす前は {sum(perp):.3f} m）')

            def _pillar_lat(sc=1.0):
                # ⭐ 2026-12-01（Bug 124）: 設計モードの柱の横のずれ。柱の骨の横の成分（'xz' の x）は肩を根元の軸から
                #   水平にずらす。ずれは柱の関節（根元の軸）と一緒に回り、振れる鎖の面の中に入る（e2e_a1v は柱の軸 z・
                #   鎖の軸 y・ずれ x）。旧は水平の距離を根元から測ったままで、ずれで届く形を棄却しえた（A・B とも）。
                #   ずれの大きさは柱の箱の横の幅の和（倍率 sc で伸ばした柱なら sc 倍の箱）。面の外へずれる配置でも、
                #   要る水平の距離は [d − s, d + s] に入るので、この区間で見れば棄却の側は確実。
                #   凍結モードは 0。`+fix_base=true` は根元の柱（親が根のボディ＝par の 1 本目）の骨を適用しないので、
                #   2 本目より先の柱だけ（assets の柱はどれも 1 本で 0。Bug 125）。`bone_len` は横の幅が 0
                if length_frozen:
                    return 0.0
                _s = sum(max(abs(link_box(l * sc, offset_half)[0]), abs(link_box(l * sc, offset_half)[1]))
                         for l in (par[1:] if fix_base else par))
                return _s if _s > 1e-6 else 0.0

            def _sh_range(sc=1.0):
                # 設計モードで肩が取りうる高さの範囲（Bug 118 の残り（設計モードの肩の高さ））。
                #   ⭐ 2026-12-01（Bug 125）: `+fix_base=true` では根元の柱（par の 1 本目）の骨を適用しないので、その長さは
                #   設計図のまま（倍率 sc の探索では sc 倍）。旧は fix_base を見ず、柱が箱の中で伸び縮みするとして範囲で見ていた
                #   （棄却に甘い側）。xml_robot で確かめると、fix_base では柱の骨を動かすパラメータが無い（Bug 124）
                if fix_base:
                    return design_shoulder_range(float(base[2]) + par[0] * sc, [l * sc for l in par[1:]], offset_half)
                return design_shoulder_range(float(base[2]), [l * sc for l in par], offset_half)
            lat_s = _pillar_lat()
            msg = (f'この腕は非平面です（関節軸が複数種類）。**上の総リーチ {r_max:.3f} m は水平リーチではありません**。\n'
                   f'      根元の関節軸に平行なリンク {sum(par):.3f} m は肩の高さを上げるだけで、'
                   f'水平に伸びるのは残り {l_h:.3f} m です{grow_note}（肩の高さ {shoulder_z:.3f} m）。')
            if lat_s > 0:
                msg += (f'\n      柱（根元の関節軸に平行なリンク）の骨の横の成分で、肩は根元から水平に最大 {lat_s:.3f} m ずれえます'
                        f'（`+fix_base=true` なら根元の柱の分は 0）。水平到達限界と可動域の判定（B）にはこのずれを足します。')
            if target is not None and len(target) >= 3:
                if length_frozen:
                    dz_s = abs(float(target[2]) - shoulder_z)
                else:
                    # 設計モードでは par も伸縮でき肩の高さを選べるので、肩の高さの範囲のうち目標に最も近い高さで見る（最も有利な側）。
                    # ⭐ 2026-12-01（Bug 125）: 旧は「目標と同じ高さに置ける」（差 0）と仮定していた。柱の箱の範囲の外の目標
                    #   （fix_base で柱が動かないときは 1 点からの差）を、高さの差 0 として甘く見ていた。B は 11-30 から範囲で見ている
                    _sl0, _sh0 = _sh_range()
                    dz_s = max(0.0, _sl0 - float(target[2]), float(target[2]) - _sh0)
                lim = float(np.sqrt(max(0.0, l_h ** 2 - dz_s ** 2))) + lat_s   # Bug 124: 柱の横のずれ（凍結・fix_base は 0）
                msg += (f'\n      → 目標の高さ {float(target[2]):.3f} m での**水平到達限界は約 {lim:.3f} m**。'
                        f'以降の判定はこの値で行います。')
                # 総和で判定すると「届く」と誤答する（v3・目標 0.8 m がまさにこれ）。
                _r_tot = r_max
                r_max = min(r_max, lim)
                if length_frozen:
                    # ⭐ Bug 118: 腕全体を s 倍にすると（`make_scaled_arm.py` と同じ。根元の台の高さだけ据え置き）、
                    #   水平に伸びるリンクも肩の高さを決める柱も s 倍になる。高さの差 `target_z − 肩の高さ` は比例しないので、
                    #   旧の dist / r_max（一様比）は縦型の 0.5 倍で 4.34 倍と答えた（実際は 1.76 倍で届く）。
                    #   届く範囲を倍率の関数として書き、二分探索する。
                    _tz, _bz, _par, _lh = float(target[2]), float(base[2]), float(sum(par)), float(l_h)

                    def _r_at(sc):
                        _dz = _tz - (_bz + sc * _par)
                        return min(sc * _r_tot, float(np.sqrt(max(0.0, (sc * _lh) ** 2 - _dz ** 2))))

                    def _need_scale(dist):
                        if _r_at(1.0) >= dist:
                            return 1.0
                        _lo, _hi = 1.0, 10.0
                        if _r_at(_hi) < dist:
                            return None
                        for _ in range(40):
                            _mid = (_lo + _hi) / 2.0
                            if _r_at(_mid) >= dist:
                                _hi = _mid
                            else:
                                _lo = _mid
                        return _hi

                # ⭐ B（9-72）: 可動域を入れた到達判定。**棄却の側だけが確実**になるよう、
                #   格子の分解能から保証できるときだけ「届かない」と言う。
                #   A（全長）は「伸ばせば届くか」を見るが、**関節が曲がらなければ届かない**
                #   ことは見ていない。両者は独立で、どちらかに掛かれば棄却する。
                d_b = float(np.linalg.norm(target[:2] - base[:2]))
                box_b = None          # 押しだけ: 先端の中心が手前の面に触れうる長方形（水平の上端・高さの下端と上端）
                if task == 'pusher' and geo.get('cube') is not None:
                    # ⭐ Bug 50: 対象は手前の面まで。**さらに先端半径ぶん手前で触れる。**
                    # ⭐ Bug 51: これも棄却側の検査なので**最も有利な位置**で見る。
                    _half_b = float(geo['cube']['half'])
                    d_b -= _half_b + tip_radius(geo, tip_ub) + cube_noise
                    # ⭐ 2026-11-30（Bug 118 の残り（zxxz））: 「最も手前＝最も有利」は遠くて届かない腕の話で、
                    #   内側の穴で届かない腕（肘が曲がりきらない）では手前ほど不利になる。`e2e_a1v_ax_zxxz` は
                    #   最も手前の 0.65 m に届かず（残り 0.079 m）棄却されたが、名目の位置で触れる 0.794 m には
                    #   順運動学で 5 mm まで届く。触れうる位置の全体（箱が最も遠く・先端の半径が 0 のときまで、
                    #   面の高さの下端から上端まで）のどこにも届かないときだけ棄却する
                    #   ⭐ 同じ日（Bug 118 の残り（設計モードの押しの B））: 設計モードも同じ長方形で見る。
                    #   リンクを縮められる箱（rel_frac・±0.5 m）では穴ができにくいが、動かないリンクのある
                    #   `bone_len`（軸6）では穴ができ、最も手前の 1 点だけでは届く形を棄却しうる（2 本 0.5 m・肘 ±90° の
                    #   腕で、0.65 m は残り 0.057 m で棄却、0.75 m には届く）。高さは面の高さの下端〜上端から肩の高さを引いた区間（設計モードは肩の高さの範囲ごと。下の _sh_range）
                    box_b = (float(np.linalg.norm(target[:2] - base[:2])) - _half_b + cube_noise,
                             float(target[2]) - _half_b, float(target[2]) + _half_b)
                #   ⚠️ 9-91（旧。下の 2026-11-30 で置き換えた）: **設計モードでは、B が要求する高さも dz_s と同じく 0 とみなす。**
                #   par（肩の高さを決めるリンク）も設計変数なので、frozen 前提の
                #   `target[2] - shoulder_z`（実際の高さの差）をそのまま渡すと、
                #   「par を伸縮すれば埋まる差」を perp チェーンに埋めさせる余分な制約に
                #   なり、**健全性が壊れる**（本来届く形態を誤って棄却しうる）。
                #   dz_s=0（上の A の計算と同じ仮定 = 肩の高さは目標に一致させられる）
                #   に揃えれば、perp チェーンは水平量 d_b だけを満たせばよい。
                #   ⭐ 2026-11-30（Bug 118 の残り（設計モードの肩の高さ））: 「差 0 が最も有利」は穴の無い腕の話で、
                #   内側の穴のある腕では差 0 で穴に入り、実際の差では穴の外に出ることがある。また柱が動かない箱
                #   （軸6 の `bone_len` は上腕と前腕だけが動く）では差 0 にできない。そこで設計モードは、柱の長さが
                #   箱の中で動くときの肩の高さの範囲 [sh_lo, sh_hi] を出し、高さの差もその範囲の全体で見る
                #   （柱が動かなければ 1 点＝実際の差、動けば区間）。実現しうる差の全体を含むので棄却の側は確実。
                #   下の dz_b は凍結モードだけが使う。
                dz_b = (float(target[2]) - shoulder_z) if length_frozen else 0.0

                #   B（9-72・9-91）: 可動域込みの到達判定。凍結モードは平面チェーンを
                #   角度の格子で走査する `planar_chain_reach`。設計モードはリンクの
                #   (dx,dz) オフセットも独立に動けるため、固定した関節角ごとに
                #   到達可能点の集合が**ゾノトープ**になる（`zonotope_chain_reach`、9-91）。
                #   どちらも「棄却の側だけが確実」になるよう作ってある。
                def _chain_b(sc, _sh):
                    # 凍結モードの B。sc は腕全体の倍率、_sh は肩の高さ。押しは長方形、それ以外は点
                    _zl, _zh = (box_b[1], box_b[2]) if box_b is not None else (float(target[2]), None)
                    _dh = box_b[0] if box_b is not None else None
                    if use_3d:
                        # Bug 126: 振れる鎖が平面にならないときは、柱より先の全リンク（ねじれも含む）を 3 次元で解く
                        return chain3d_reach([l * sc for l, _, _, _ in _post], [p[1] for p in _post],
                                             [p[2] for p in _post], [p[3] for p in _post],
                                             d_b, _zl - _sh, d_hi=_dh, dz_hi=None if _zh is None else _zh - _sh)
                    _p = [l * sc for l in perp]
                    # Bug 126: 面の両側（根元を回して反対側へ倒れる姿勢）も見る
                    return _either_side(lambda _rg: planar_chain_reach(
                        _p, _rg, d_b, _zl - _sh, d_hi=_dh, dz_hi=None if _zh is None else _zh - _sh), perp_rng_b)

                def _zono_b(_p, sc=1.0):
                    # 設計モードの B。高さの差は肩の高さの範囲の全体。押しは長方形（面の高さの下端〜上端）、それ以外は高さの区間
                    if not perp_planar:
                        return False, True, 0.0, 0.0      # Bug 126: 平面の鎖にならない腕は設計モードの B で判定しない（下で警告）
                    _sl, _sh = _sh_range(sc)
                    _zl, _zh = (box_b[1], box_b[2]) if box_b is not None else (float(target[2]),) * 2
                    # Bug 124: 柱の横のずれ s で、要る水平の距離は [d − s, d + s]（s = 0 なら従来どおり）
                    _ls = _pillar_lat(sc)
                    _dhi = box_b[0] if box_b is not None else None
                    if _ls > 0:
                        _dhi = (d_b if _dhi is None else _dhi) + _ls
                    return _either_side(lambda _rg: zonotope_chain_reach(_p, _rg, d_b - _ls, _zl - _sh, offset_half,
                                                                         d_hi=_dhi, dz_hi=_zh - _sl), perp_rng_b)
                ok_b, reach_b, dmin_b, slack_b = (
                    _chain_b(1.0, shoulder_z)
                    if length_frozen else
                    _zono_b(list(perp)))
                if not length_frozen and not perp_planar:
                    findings.append(('warn',
                        '振れる関節の軸が 1 つの向きにそろっていない（x と y が混ざる、または零姿勢のリンクが真上を向かない）ので、'
                        '腕は 1 つの面の中で動きません。設計モードの可動域の判定（B）は平面の鎖の模型しか持たないので棄却しません'
                        '（凍結モードは 3 次元で解きます。Bug 126）'))
                # ⭐ Bug 118 の残り（zxxz）: ねじれのリンクを前のリンクへ足した延長が厳密でないとき
                #   （向きが前のリンクと違う、または設計モードで 2 本が別々に曲がりうる）は、
                #   棄却の側の保証が崩れるので B では棄却しない。
                # Bug 126: 凍結モードで延長が厳密でないときは上の `chain3d_reach` で厳密に解いたので、ここは設計モードだけ
                if ok_b and twist_merged and not use_3d and (not twist_exact or not length_frozen):
                    findings.append(('warn',
                        '先のねじれの関節のリンクを前のリンクの延長として扱いましたが、'
                        + ('向きが前のリンクと違うか、途中のねじれの関節が後ろの関節の軸を回して腕が面から出るので'
                           if not twist_exact else '設計モードでは 2 本が別々に曲がりうるので')
                        + '、可動域の判定（B）では棄却しません'))
                    ok_b = False
                if ok_b and not reach_b:
                    fatal = True
                    # ⭐ Bug 50 の副作用（2026-09-28）: この棄却は長らく「狙える向き」の棄却に
                    #   隠れており、**倍率の助言を出していなかった**。Bug 50 で前者が
                    #   （正しく）発火しなくなった結果、ホッケーの閉ループが閉じなくなった。
                    #   ⛔ 旧メッセージは「スケールでは直らない」と書いていたが**誤り**で、
                    #   実測では `e2e_hockey_s035` は **1.30 倍で通過する**。
                    #   ⚠️ **一様比（要求距離÷届く距離）では出せない。**高さの差 `dz_b` は
                    #   スケールしないので、比例関係が崩れる（実測で 1.44 倍と答えたが
                    #   実際には 1.30 倍で通った ＝ **11 % の過大**。9-11「余裕は単調に害」）。
                    #   ⭐ **同じ判定関数を倍率について二分探索する**のが唯一正しい。
                    def _reaches(sc):
                        _p = [l * sc for l in perp]
                        # ⭐ Bug 118: 柱（par）も sc 倍に伸びるので、肩の高さとの差も倍率で変わる（設計モードは柱の箱ごと）
                        _ok, _r, _, _ = (_chain_b(sc, float(base[2]) + sc * sum(par))
                                         if length_frozen else
                                         _zono_b(_p, sc))
                        return bool(_ok and _r)
                    _lo, _hi = 1.0, 4.0
                    if _reaches(_hi):
                        for _ in range(24):          # 4.0 まで 0.2 % の分解能
                            _mid = (_lo + _hi) / 2.0
                            if _reaches(_mid):
                                _hi = _mid
                            else:
                                _lo = _mid
                        _scale_b = scale_advice(_hi)
                    else:
                        _scale_b = None
                    _how = (f'腕全体を **{_scale_b:.2f} 倍**に伸ばすか、可動域（XML の '
                            f'`joint range`）を広げてください'
                            if _scale_b is not None else
                            '⛔ **4 倍まで伸ばしても届きません。**可動域（XML の '
                            '`joint range`）を広げるか、目標を動かしてください')
                    if _scale_b is not None:
                        ADVICE.append(_scale_b)
                    findings.append(('fatal',
                        f'**関節の可動域では目標に届きません**（残り {dmin_b:.3f} m、'
                        f'格子の余地 {slack_b:.3f} m）。\n'
                        f'      腕の長さの総和は足りていても、**関節が必要な角度まで曲がりません**。\n'
                        f'      → {_how}。'))
                elif ok_b:
                    findings.append(('info',
                        f'可動域を入れても目標に届く姿勢があります（残り {dmin_b:.3f} m）'))
            findings.append(('warn', msg))

    if task == 'reach':
        d = float(np.linalg.norm(target[:2] - base[:2]))
        dz = abs(float(target[2] - base[2]))
        findings.append(('info', f'目標までの水平距離: {d:.3f} m'))

        if d > r_max:
            fatal = True
            findings.append(('fatal',
                f'**腕が短すぎて目標に届きません**（届く範囲は {r_max:.3f} m まで、目標は {d:.3f} m 先）。\n'
                f'      → 腕全体を **{_adv(d)} 倍**に伸ばしてください。\n'
                f'      　（これが判定を覆すのに必要な最小の倍率です。'
                f'余裕を上乗せすると到達精度はむしろ単調に悪化します。実験系譜 9-11）'))
        elif d < r_min:
            fatal = True
            findings.append(('fatal',
                f'**目標が近すぎて届きません**（内側の穴 {r_min:.3f} m の中にあります）。\n'
                f'      → リンクの長さを揃えるか、対象を遠ざけてください。'))
        else:
            margin = (r_max - d) / r_max
            if length_frozen:
                findings.append(('ok', f'目標は可動範囲の内側です（余裕 {margin*100:.0f}%）'))
            else:
                findings.append(('warn', f'上限の概算では届く計算ですが（余裕 {margin*100:.0f}%）、'
                                         f'上記の通り概算は過大評価なので**確実ではありません**。'))
            if length_frozen and margin > 0.4:
                findings.append(('warn',
                    f'ただし腕が目標に対してかなり長めです（余裕 {margin*100:.0f}%）。\n'
                    f'      → 実測では**余裕が大きい形ほど到達の成績が下がりました**'
                    f'（余裕 10 % の中間 [−1.85, −1.64] 対 45 % の長腕 [−9.68, −9.67]、各 2 seed。系譜 9-294。'
                    f'差のほとんどは、伸ばした開始の姿勢から目標へ寄せる間の距離です）。\n'
                    f'      　⚠️ **機序は特定していません。**「慣性が増える」での説明は旧い物理で外れ（9-49）、'
                    f'今の物理では確かめていません'))
                # ⛔ 2026-10-29: 旧は撤回した旧い物理の梯子（9-11、余裕 0 / 5.3 / 10 %）と慣性の値（9-49）を表示していた

        # ⭐ 9-318（2026-10-29）: 平面アームの到達は全長と内側の穴だけで判定し、可動域は見ない（B は縦型だけ）。
        #   関節を固定した XML（make_fixed_joint_arm.py）でも出力が元と同じになり、可動域 0 を読んだかが分からなかったので、
        #   何を見て何を見ていないかを出力に出す（CLAUDE.md ⑤-3-2）。判定は変えない。
        if planar:
            rngs = geo.get('ranges') or []
            fixed = [i + 1 for i, rg in enumerate(rngs) if rg and abs(rg[1] - rg[0]) < 1e-6]
            findings.append(('info',
                '平面アームの到達は全長と内側の穴で判定しています（関節の可動域は見ていません）'))
            if fixed:
                findings.append(('warn',
                    f'関節 {", ".join(map(str, fixed))} の可動域が 0（固定）です。\n'
                    f'      上の判定はこの固定を考慮していません。固定した角度のまま届くかは別に確かめてください'))

        if planar and dz > 1e-3:
            fatal = True
            findings.append(('fatal',
                f'**目標の高さが腕の動く平面から {dz:.3f} m ずれています**。\n'
                f'      全関節が同じ軸を向いているため、腕は1つの平面内でしか動けません。\n'
                f'      → 関節の向きが想定と違う可能性があります。スケッチを描き直すか、目標の高さを合わせてください。'))

    elif task == 'hockey':
        # ⭐⭐ 9-178: **狙える向きに当てられるか**。Reach/Pusher に無い「経路の制約」。
        if geo['cube'] is None:
            findings.append(('warn', '打つ対象（cube）が XML に見つかりません'))
        else:
            cpos, half = geo['cube']['pos'], geo['cube']['half']
            r_tip = tip_radius(geo, tip_ub)     # ⭐ Bug 50: 上限と実値の大きい方
            d_strike = float(half) + r_tip
            goal_x, goal_half_y = 1.55, 0.15
            walls_y = (0.50, -0.50)                   # 側壁の内面
            ys = [cpos[1]] if spread_y <= 0 else list(np.linspace(cpos[1] - spread_y,
                                                                  cpos[1] + spread_y, 5))
            findings.append(('info',
                f'ゴール口は x={goal_x:.2f}・|y|≤{goal_half_y:.2f}、側壁の内面は y=±{walls_y[0]:.2f}。\n'
                f'      打点はパック中心から {d_strike:.3f} m'
                f'（パック半幅 {half:.3f} ＋ 先端半径 {r_tip:.3f}）'))
            worst_need, worst_y, n_blocked, blocked_ys = 0.0, None, 0, []
            _sm = strike_model(geo)          # ⭐ Bug 122: 腕の型に合わせて数える
            for y in ys:
                puck = np.array([cpos[0], y], dtype=float)
                dirs = shot_directions(puck, goal_x, goal_half_y, walls_y)
                # ⛔ 9-216: 旧は `geo.get('ranges_deg')` で、**そのキーは存在しない**（`parse_arm_xml` は `ranges`）。
                #   ホッケーの打点判定は可動域を一度も読まず、全関節 ±180° として扱っていた。
                ok, tot, need = strikeable(lengths, geo.get('ranges') or [],
                                           d_strike, puck, dirs, float(cpos[2]), model=_sm)
                if ok == 0:
                    n_blocked += 1
                    blocked_ys.append(y)
                    if need > worst_need:
                        worst_need, worst_y = need, y
                else:
                    findings.append(('info',
                        f'パック y={y:+.2f}: 狙える {tot} 通りのうち **{ok} 通り**に当てられます'))
            if n_blocked:
                fatal = True
                # ⭐ 2026-11-30（Bug 118 の残り（ホッケー））: 倍率の助言は**この判定そのもの**を倍率について二分探索する。
                #   ⛔ 旧は `_adv(worst_need)` で、打点の距離を上の非平面の水平到達限界（目標の高さでの値）で割っていた。
                #   この判定は 4 本を 1 つの平面の鎖として見ており、腕の扱いが助言と違った（判定自体の数え方は Bug 122 で腕の型に合わせた）。`e2e_hockey_s035`（±0.25）は
                #   この判定だけなら 1.05 倍で通るのに 1.56 倍と答え、最後の助言（最大値）を押し上げていた
                #   （伸ばした XML は B の 1.29 倍で全体が通る）。`make_scaled_arm.py` はリンク長と取り付け位置だけを伸ばし、
                #   パックの位置・先端の半径は動かさないので、リンク長に倍率を掛けるのと伸ばした XML を読み直すのは同じ。
                #   助言は 0.01 刻みに切り上げるので、倍率は 0.01 刻みの整数で扱う（下の探し方）。
                #   棄却された位置を先に試すので、届かない倍率は 1 か所目で打ち切る
                _rng_h = geo.get('ranges') or []
                _ys_h = sorted(ys, key=lambda _y: 0 if _y in blocked_ys else 1)

                def _strike_all(k):
                    _L = [l * k / 100.0 for l in lengths]
                    for _y in _ys_h:
                        _pk = np.array([cpos[0], _y], dtype=float)
                        _ok, _, _ = strikeable(_L, _rng_h, d_strike, _pk,
                                               shot_directions(_pk, goal_x, goal_half_y, walls_y), float(cpos[2]),
                                               stop_at_first=True, model=_sm)
                        if _ok == 0:
                            return False
                    return True
                #   ⚠️ 通る倍率は区間で、伸ばしすぎると打てなくなる（可動域で肘が曲がりきらず、内側の穴も倍率とともに広がる。
                #   `rrbot_arm2` は 1.16〜2.15 倍だけ通る。Bug 122 の前は 1.21〜2.19 倍）。上端だけ見て「無い」とは言えないので、下から 0.05 刻みで最初に
                #   通る倍率を探し、手前との間を 0.01 刻みで詰める。上限は B と同じ 4 倍。幅 0.05 未満の窓は見落としうるが、
                #   助言が出ないだけで棄却は変わらない
                _lo, _hi = 100, None          # 1.00 倍は棄却済み
                for _k in range(105, 401, 5):
                    if _strike_all(_k):
                        _hi = _k
                        break
                    _lo = _k
                if _hi is not None:
                    while _hi - _lo > 1:
                        _mid = (_lo + _hi) // 2
                        if _strike_all(_mid):
                            _hi = _mid
                        else:
                            _lo = _mid
                    _how_h = f'腕全体を **{scale_advice(_hi / 100.0):.2f} 倍**に伸ばすと、どの位置でも狙える向きが 1 つ以上できます'
                else:
                    _how_h = ('⛔ **4 倍まで伸ばしても、狙える向きが 1 つも無い位置が残ります**'
                              '（伸ばすと内側の穴も広がるので、伸ばすほど打てるとは限りません）')
                _how_model = {
                    'vert': (f'この判定は根元のリンク {lengths[0]:.3f} m を肩の高さ {float(base[2]) + lengths[0]:.3f} m の柱とし、'
                             f'残り {sum(lengths[1:]):.3f} m を鉛直面の鎖として見ます。可動域込み'),
                    'horiz': f'この判定は腕を水平の平面の鎖として見ます。長さの総和 {sum(lengths):.3f} m、可動域込み',
                }.get(_sm['kind'], f'この判定は腕を 1 つの平面の鎖として見ます。長さの総和 {sum(lengths):.3f} m、可動域込み')
                findings.append(('fatal',
                    f'**この形態では、パックを狙える向きへ打ち出せません**'
                    f'（{n_blocked}/{len(ys)} の位置で、ゴールへ通る向きが 1 つも作れない）。\n'
                    f'      打点は最も近いものでも **{worst_need:.3f} m** 先です（パック y={worst_y:+.2f}。'
                    f'{_how_model}）。\n'
                    f'      → {_how_h}。\n'
                    f'      　（届くだけでは足りません。**飛ばしたい向きの反対側に回り込む**必要があります）'))

    elif task == 'pusher':
        if geo['cube'] is None:
            findings.append(('warn', '押す対象（cube）が XML に見つかりません'))
        else:
            cpos, half = geo['cube']['pos'], geo['cube']['half']
            # ⭐⭐ Bug 50: 先端カプセルの半径ぶん手前で触れる（hockey の d_strike と同じ考え方）。
            r_tip = tip_radius(geo, tip_ub)
            near = float(np.linalg.norm(cpos[:2] - base[:2])) - half - r_tip
            # ⭐⭐⭐ Bug 51: 対象は毎話 ±CUBE_POS_NOISE 揺れる。**棄却は最も有利な位置で、
            #   助言は最も不利な位置で**（上の定数のコメント）。
            near_reject = near - cube_noise      # 手前に来た話でも届かないなら確実に棄却
            near_advise = near + cube_noise + push_stroke   # 奥に来た話でも push_stroke 押し込める倍率を返す（9-339）
            findings.append(('info',
                f'打点までの距離: {near:.3f} m'
                f'（対象の手前の面 − 先端半径 {r_tip:.3f}）\n'
                f'      ⚠️ **対象は毎話 ±{cube_noise:.2f} m 揺れる**（Bug 51）ので、'
                f'実際の打点は **{near_reject:.3f}〜{near + cube_noise:.3f} m**'
                f'（助言はさらに箱を {push_stroke:.2f} m 押し込むぶんを足す。9-339）'))
            if near_reject > r_max:
                fatal = True
                findings.append(('fatal',
                    f'**腕が短すぎて対象に触れません**'
                    f'（届く範囲 {r_max:.3f} m、最も手前に来た話でも {near_reject:.3f} m 先）。\n'
                    f'      → 腕全体を **{_adv(near_advise)} 倍**に伸ばしてください'
                    f'（⭐ **最も奥に来た話でも箱を {push_stroke:.2f} m 押し込める倍率**）。\n'
                    f'      　（これが判定を覆すのに必要な最小の倍率です。'
                    f'余裕を上乗せすると到達精度はむしろ単調に悪化します。実験系譜 9-11）'))
            elif r_max > near + 2 * half:
                findings.append(('warn',
                    f'静止状態で腕の先端が対象にめり込む可能性があります'
                    f'（腕 {r_max:.3f} m > 対象の奥の面 {near + 2*half:.3f} m）。\n'
                    f'      → 学習の起動時に `arm_safe_init=true` を付けて、腕を対象から逸らした姿勢で始めてください。'))
            else:
                findings.append(('ok', '対象に届き、かつ初期状態でめり込みません'))

            # 9-46: タスクが対象に分布を持たせる場合（Shot の cube_y_noise）、
            # 判定すべきは中央の一点ではなく**分布の最遠点**である。
            # 既定 0.0 なので、指定しない限り既存の判定は一切動かない。
            if spread_y > 1e-9:
                far = float(np.linalg.norm(
                    np.array([cpos[0] - base[0], cpos[1] + spread_y - base[1]]))) - half
                findings.append(('info',
                    f'このタスクは対象を y 方向に ±{spread_y:.2f} m ばらつかせます'
                    f'（分布の幅 {2*spread_y:.2f} m）。**判定は分布の最遠点で行います**。\n'
                    f'      中央 {near:.3f} m（伸展率 {near/r_max*100:.0f}%）'
                    f' → 端 {far:.3f} m（伸展率 {far/r_max*100:.0f}%）'))
                # 届く範囲に収まる最大のばらつき: |[dx, s]| - half <= r_max
                dx = float(cpos[0] - base[0])
                s_ok = float(np.sqrt(max(0.0, (r_max + half) ** 2 - dx ** 2)))
                if far > r_max:
                    fatal = True
                    findings.append(('fatal',
                        f'**対象が端に来たとき腕が届きません**'
                        f'（届く範囲 {r_max:.3f} m、端の対象は {far:.3f} m 先）。\n'
                        f'      中央だけなら届くので、**この形態はこのタスクには使えません**。\n'
                        f'      → 腕を **{_adv(far)} 倍**に伸ばすか、'
                        f'対象のばらつきを **±{s_ok:.2f} m 以下**に狭めてください。'))
                elif far / r_max > 0.9:
                    findings.append(('warn',
                        f'端では腕をほぼ伸ばしきります（伸展率 {far/r_max*100:.0f}%）。\n'
                        f'      到達はしますが、**伸びきった姿勢で速度を出せるかは本層では判定できません**。\n'
                        f'      　（打つ・弾く系のタスクでは実測が要ります。実験系譜 9-46）'))
                else:
                    findings.append(('ok',
                        f'対象が端に来ても余裕があります（伸展率 {far/r_max*100:.0f}%）'))

    # ⭐⭐ 9-144: 静的な障害物（柱・壁）を避けて届く姿勢があるか。
    #   ⛔ **これまで判定器は柱の存在を一度も知らなかった**（`grep obstacle` で 0 件）。
    #   ⚠️ 9-46 と同じ型（判定器が「無理」と言えないまま環境をいじる）を避けるために足した。
    #   ⚠️⚠️ **ここでは `fatal` を立てない。**格子は標本なので「見つからない」は
    #     「存在しない」ではなく、**棄却側だけが確実という保証（9-78）を壊さないため**。
    obstacles = geo.get('obstacles') or []
    if obstacles and not fatal:
        tgt = np.asarray(target, dtype=float)
        d_t = float(np.linalg.norm(tgt[:2] - base[:2]))
        dz_t = float(tgt[2] - base[2])
        rng_deg = [r if r else (-180.0, 180.0) for r in (geo.get('ranges') or [])]
        # ⛔ Bug 83: 自分の関節軸に平行なリンク（縦型の根元の柱。ヨー関節）は面の中で振れず、肩の高さを上げるだけ。
        #   B（`planar_chain_reach`）と同じ規則で外し、その長さを肩の高さへ回す
        #   ⭐ Bug 118 の残り（zxxz）: 柱は根元から続く分だけ。先のねじれのリンクは前のリンクの延長（`split_pillar`）
        o_len, o_rad, o_rng, par_h = [], [], [], 0.0
        _ax = geo.get('axes') or []
        _dirs = geo.get('dirs') or []
        if len(_ax) == len(lengths) and len(_dirs) == len(lengths):
            _par, o_len, _prng, _parts, _ = split_pillar(lengths, _dirs, _ax, geo.get('ranges'))
            par_h = float(sum(_par))
            o_rng = [r if r else (-180.0, 180.0) for r in _prng]
            # 半径は延長の元になったリンクのうち太い方（障害物との隙間を小さめに見ない側）
            _i, o_rad = len(_par), []
            for p in _parts:
                o_rad.append(max(geo['radii'][_i:_i + len(p)] or [0.0]))
                _i += len(p)
        else:
            for i, l in enumerate(lengths):
                o_len.append(l)
                o_rad.append(geo['radii'][i] if i < len(geo['radii']) else 0.0)
                o_rng.append(rng_deg[i] if i < len(rng_deg) else (-180.0, 180.0))
        floor_rel = -float(base[2]) - par_h
        for ob in obstacles:
            op, oh = np.asarray(ob['pos'], float), np.asarray(ob['half'], float)
            # 目標方向の鉛直平面へ射影する。⚠️ 柱が目標方向から横に外れていれば無関係
            u = (tgt[:2] - base[:2])
            nu = float(np.linalg.norm(u))
            if nu < 1e-9:
                continue
            u = u / nu
            rel = op[:2] - base[:2]
            d_o = float(rel @ u)                 # 目標方向の距離
            lat = float(abs(rel[1] * u[0] - rel[0] * u[1]))   # 横ずれ
            lat_half = float(np.linalg.norm(oh[:2]))
            if lat - lat_half > max(geo['radii'] + [0.0]) + 0.05 * LEN_SCALE:
                findings.append(('ok',
                    f'障害物 `{ob["name"]}` は目標方向から {lat:.2f} m 横にあり、'
                    f'腕の通り道から外れています'))
                continue
            box = (d_o - lat_half, d_o + lat_half,
                   float(op[2] - oh[2] - base[2]) - par_h, float(op[2] + oh[2] - base[2]) - par_h)
            okf, n_reach, n_free, best = obstacle_free_reach(
                o_len, o_rad, o_rng, d_t, dz_t - par_h, box, floor_dz=floor_rel)
            if not okf:
                continue
            if n_reach == 0:
                findings.append(('warn',
                    f'障害物 `{ob["name"]}` の判定: **到達姿勢が格子上に見つからない**ため'
                    f'回避可否を判定できません'))
            elif n_free > 0:
                findings.append(('ok',
                    f'⭐ **障害物 `{ob["name"]}` を避けて目標に届く姿勢があります**'
                    f'（到達姿勢 {n_reach} 個のうち {n_free} 個が柱に触れない。'
                    f'最大の余裕 {best*1000:.0f} mm）'))
            else:
                findings.append(('warn',
                    f'⛔ **障害物 `{ob["name"]}` を避けて届く姿勢が見つかりません**'
                    f'（到達姿勢 {n_reach} 個すべてが柱と干渉）。\n'
                    f'      ⚠️ **これは棄却ではありません。**格子は姿勢空間の標本なので、\n'
                    f'      **「見つからない」は「存在しない」を意味しません**（第1層は棄却側だけが確実。9-78）。\n'
                    f'      → 柱の高さ・太さを見直すか、目標を動かすか、刻みを細かくして再確認してください。'))
    return findings, fatal


# ---------------------------------------------------------------------------
# ⭐ 9-368（2026-11-28、重大な指摘_20261127 の ③④、ユーザー「第一層のギア比棄却を開発する」）:
#   第1層の静力学 — 関節トルクの上限（この実験系では ギア比 = 上限トルク [N·m]）で、目標でタスクの荷重を支えられるか。
#   長さの棄却と同じく「設計空間のどの形でも支えられないときだけ棄却」（11-26 の第1層の定義）。
#   ⭐ トルクを 2 つに分ける（11-28 ユーザー決定「荷重だけで判定」）:
#     ① タスクの荷重（先端の荷物の重さ・ばねで引き戻される箱を押す力）: タスクが決めた点（目標・箱の面）に掛かる。
#        位置が形によらない関節（根元の関節・台座を固定したときの肩）では、どの形でも同じトルクになる → 棄却の側が確実。
#     ② リンクの自重: 形で変わる。長さが固定の設定（かつ後方延長が設計変数でない）だけ、逆運動学の全解について入れる。
#        長さも最適化する設定では、描いた形の値を参考に出すだけ。
#   ⚠️ 残る仮定（出力にも書く）: 腕の一部を関節の後ろへ回して自重で釣り合わせる形は考えない。ばねの箱は押す面の 1 点で押す
#     （箱をつかむ・挟むは考えない）。
#   ⚠️ 水平の押しは、箱が床と擦れない（Bug 108）ので静力学で要るトルクが無く、この検査は何も棄却しない。
# ---------------------------------------------------------------------------
G0 = 9.81
STATIC_MU = 0.5          # Choreonoid（AIST）の材質の表の既定の摩擦。XML の geom の friction は変換器が読まない。CNOID_FRICTION で全体を変える
STATIC_GEAR_UB = 150.0   # --xml だけで回すときの既定の上限（今の実在の cfg の上限 150 = UR5e、9-129）
STATIC_PIPE_RHO = 2700.0  # CNOID_PIPE_WALL のときの材料の密度（mujoco_env_choreonoid.py の _PIPE_RHO と同じ既定）
STATIC_NPHI = 3600       # 逆運動学の 1 つの自由度（最後のリンクの向き）の刻みの数


def _vec(s, n=3):
    return np.array([float(x) for x in (s or ' '.join(['0'] * n)).split()], dtype=float)


def parse_statics_chain(xml_path):
    """静力学に要る腕の連鎖を XML から読む（parse_arm_xml と同じ辿り方。Choreonoid 不要）。

    返す: dict(base, joints=[dict(name, pos, axis, range, child_pos, cap_s, cap_e, radius, density)], gears={関節名: gear}, ok, why)
      pos・axis は根の座標でゼロ姿勢のとき（この repo の XML は body に回転を持たない）。
    """
    root = ET.parse(xml_path).getroot()
    dg = root.find('default/geom')
    rho_def = float(dg.get('density', 1000.0)) if dg is not None else 1000.0
    wb = root.find('worldbody')
    arm_root = next((b for b in wb.findall('body') if b.get('name') != 'cube'), None)   # parse_arm_xml と同じ（最初の body）
    if arm_root is None:
        return dict(base=np.zeros(3), joints=[], gears={}, ok=False, why='腕の body が見つからない')
    gears = {m.get('joint'): float(m.get('gear', 1.0)) for m in root.findall('actuator/motor')}
    out = dict(base=_vec(arm_root.get('pos')), joints=[], gears=gears, ok=True, why='')
    node, origin = arm_root, _vec(arm_root.get('pos'))
    while True:
        child = node.find('body')
        if child is None:
            break
        if child.get('quat') or child.get('euler') or child.get('axisangle'):
            out.update(ok=False, why=f'body `{child.get("name")}` が回転を持つ（この検査はゼロ姿勢で回転の無い連鎖だけを扱う）')
            return out
        origin = origin + _vec(child.get('pos'))
        j = child.find('joint')
        g = child.find('geom')
        if j is None or g is None or g.get('type') != 'capsule':
            node = child
            continue
        ft = _vec(g.get('fromto'), 6)
        nxt = child.find('body')
        rg = j.get('range')
        out['joints'].append(dict(
            name=j.get('name'), pos=origin.copy(), axis=_vec(j.get('axis', '0 0 1')) / np.linalg.norm(_vec(j.get('axis', '0 0 1'))),
            range=np.radians([float(x) for x in rg.split()]) if rg else np.array([-np.pi, np.pi]),
            child_pos=_vec(nxt.get('pos')) if nxt is not None else ft[3:6].copy(),   # 最後のリンクは骨の先（= 先端・荷物の位置）
            cap_s=ft[0:3], cap_e=ft[3:6], radius=float(g.get('size').split()[0]),
            density=float(g.get('density', rho_def))))
        node = child
    return out


def _radius_interval(jt, size_spec):
    """設計空間でのカプセル半径の範囲。size_spec: None（設計変数でない）/ dict(lb, ub, bone_frac, rel)。"""
    r = jt['radius']
    if not size_spec:
        return r, r
    fr = size_spec.get('bone_frac')
    if fr is not None:
        L = float(np.linalg.norm(jt['cap_e'] - jt['cap_s']))
        return float(fr[0]) * L, float(fr[1]) * L
    lb, ub = float(size_spec.get('lb', r)), float(size_spec.get('ub', r))
    if size_spec.get('rel'):
        lb, ub = r + lb, r + ub
    return max(lb, 1e-4), max(ub, 1e-4)


def _capsule_mass(jt, r, pipe_wall=0.0, pipe_rho=STATIC_PIPE_RHO):
    L = float(np.linalg.norm(jt['cap_e'] - jt['cap_s']))
    rho = (pipe_rho * (1.0 - (1.0 - pipe_wall / r) ** 2) if pipe_wall < r else pipe_rho) if pipe_wall > 0 else jt['density']
    return rho * (math.pi * r * r * L + 4.0 / 3.0 * math.pi * r ** 3)


def _rot(axis, ang):
    """軸 axis まわりに ang [rad] 回す回転行列（ロドリゲス）。ang は配列でもよい → (..., 3, 3)。"""
    a = np.asarray(axis, float)
    ang = np.asarray(ang, float)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(ang)[..., None, None], np.cos(ang)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def _yaw_solutions(a0, p_rot, a_s_local, p_s, T, n=7200):
    """根元の関節（軸 a0、位置 p_rot）をいくつ回すと、肩の関節の軸 a_s が肩→目標の向きと直交する（＝目標が腕の面に入る）か。"""
    psi = np.linspace(-np.pi, np.pi, n, endpoint=False)
    R = _rot(a0, psi)
    a_s = R @ a_s_local
    ps = p_rot + (R @ (p_s - p_rot)[:, None])[..., 0]
    f = np.einsum('ni,ni->n', a_s, T[None, :] - ps)
    sols = []
    for i in range(n):
        f0, f1 = f[i], f[(i + 1) % n]
        if f0 == 0 or f0 * f1 < 0:
            t = f0 / (f0 - f1) if f0 != f1 else 0.0
            sols.append(float(psi[i] + t * (2 * np.pi / n)))
    if np.all(np.abs(f) < 1e-12):    # 目標が根元の軸の上（どの向きでも面に入る）
        sols = list(psi[::max(1, n // 72)])
    return sols


def _planar_ik(vecs_xz, theta0, rngs, tx, tz, nphi=STATIC_NPHI):
    """面の中の連鎖（2 本か 3 本）で、先端が (tx, tz) に来る関節角の全解を返す。角は +z から +x へ測る。可動域の外は捨てる。

    vecs_xz: 各リンクのゼロ姿勢での骨の長さ（運動学の長さ）、theta0: ゼロ姿勢での骨の向き（その body の座標で）。
    返す: (N, n) の関節角。nphi の刻みに由来する取りこぼしの幅（rad）も返す。
    3 本のときは最後のリンクの向きを nphi で刻み、あわせて**各関節を可動域の端に置いた解を厳密に解いて足す**
    （2026-11-30、Bug 120: 刻みだけだと、刻みより狭い可動域 — 固定した関節の 0〜0 など — に当たらず、届くのに解が無いと答えていた）。
    """
    L = np.asarray(vecs_xz, float)
    n = len(L)
    if n not in (2, 3):
        return np.zeros((0, n)), None

    def _two(La, Lb, wx, wz):
        """2 本の鎖で (wx, wz) に届く (1 本目の絶対角, 2 本目の絶対角) の組。"""
        c = (wx * wx + wz * wz - La ** 2 - Lb ** 2) / (2 * La * Lb)
        if abs(c) > 1 + 1e-12:
            return []
        c = min(1.0, max(-1.0, c))
        out = []
        for sg in (1.0, -1.0):
            b = sg * np.arccos(c)                      # 2 本目の絶対角 − 1 本目の絶対角
            a1 = np.arctan2(wx, wz) - np.arctan2(Lb * np.sin(b), La + Lb * np.cos(b))
            out.append((a1, a1 + b))
        return out

    def _rigid(La, Lb, d):
        """2 本を相対角 d で固めたときの、まとめた骨の長さと、1 本目の向きからのずれ。"""
        x, z = Lb * np.sin(d), La + Lb * np.cos(d)
        return float(np.hypot(x, z)), float(np.arctan2(x, z))

    cands = []                                         # 各リンクの絶対角の組
    if n == 2:
        cands += [list(p) for p in _two(L[0], L[1], tx, tz)]
    else:
        for phi in np.linspace(-np.pi, np.pi, nphi, endpoint=False):
            cands += [[a1, a2, phi] for a1, a2 in _two(L[0], L[1], tx - L[2] * np.sin(phi), tz - L[2] * np.cos(phi))]
        for i in range(3):
            for qb in sorted(set(float(v) for v in rngs[i])):
                if i == 0:                             # 1 本目の向きが決まる → 残り 2 本で届かせる
                    a1 = qb + theta0[0]
                    cands += [[a1, a2, a3] for a2, a3 in _two(L[1], L[2], tx - L[0] * np.sin(a1), tz - L[0] * np.cos(a1))]
                elif i == 1:                           # 1・2 本目を固める
                    d = qb + theta0[1] - theta0[0]
                    M, mu = _rigid(L[0], L[1], d)
                    cands += [[am - mu, am - mu + d, a3] for am, a3 in _two(M, L[2], tx, tz)]
                else:                                  # 2・3 本目を固める
                    d = qb + theta0[2] - theta0[1]
                    M, mu = _rigid(L[1], L[2], d)
                    cands += [[a1, am - mu, am - mu + d] for a1, am in _two(L[0], M, tx, tz)]
    sols = []
    for absang in cands:
        # 絶対角（骨の向き）→ 関節角: q_i = (abs_i − θ0_i) − (abs_{i−1} − θ0_{i−1})
        q, prev = [], 0.0
        for i in range(n):
            cur = absang[i] - theta0[i]
            q.append(cur - prev)
            prev = cur
        q = (np.array(q) + np.pi) % (2 * np.pi) - np.pi
        if all(rngs[i][0] - 1e-9 <= q[i] <= rngs[i][1] + 1e-9 for i in range(n)):
            sols.append(q)
    step = (2 * np.pi / nphi) if n == 3 else 0.0
    return (np.array(sols) if sols else np.zeros((0, n))), step


def layer1_statics(chain, task, target, *, length_frozen, fix_base, gear_ub, gear_fixed=False, size_spec=None,
                   ext_free=False, offset_type=None, payload=0.0, spring=None, mu=STATIC_MU,
                   pipe_wall=0.0, pipe_rho=STATIC_PIPE_RHO, nphi=STATIC_NPHI):
    """第1層の静力学（9-368）。(所見リスト, 致命的か, 詳細 dict) を返す。

    spring: None か dict(k, axis('x'|'y'), target(2,), cube_pos(3,), half, noise)。payload: 先端の荷物 [kg]（到達）。
    gear_fixed: ギア比が設計変数でない（軸6）なら XML の gear を各関節の上限に使う。
    """
    F, fatal, info = [], False, {}
    if not chain.get('ok', True):
        F.append(('info', f'静力学の検査は対象外です: {chain["why"]}'))
        return F, False, info
    J = chain['joints']
    if not J:
        F.append(('info', '静力学の検査は対象外です（関節つきのカプセルの連鎖が見つからない）'))
        return F, False, info
    lim = np.array([chain['gears'].get(j['name'], gear_ub) if gear_fixed else gear_ub for j in J], float)
    lim_txt = ('XML の gear（' + '・'.join(f'{l:g}' for l in lim) + ' N·m）') if gear_fixed else f'ギア比の上限 {gear_ub:g} N·m'
    loads = []
    if payload > 0 and task == 'reach':
        loads.append(f'先端の荷物 {payload:g} kg')
    if spring and spring.get('k', 0) > 0:
        loads.append(f'ばねの箱 k {spring["k"]:g} N/m（{spring["axis"]} 向き）')
    zdown = np.array([0.0, 0.0, -1.0])

    # --- 位置が形によらない関節を決める ---------------------------------------------------
    j0 = J[0]
    p0, a0 = j0['pos'], j0['axis']
    lv0 = j0['child_pos']
    pillar = (len(J) >= 2 and np.linalg.norm(lv0) > 1e-9 and abs(float(np.dot(lv0 / np.linalg.norm(lv0), a0))) > 0.99)
    a_s_loc = J[1]['axis'] if len(J) >= 2 else None
    planar_sub = bool(pillar and all(abs(float(np.dot(j['axis'], a_s_loc))) > 0.999 for j in J[1:])
                      and all(abs(float(np.dot(j['child_pos'], a_s_loc))) < 1e-6 for j in J[1:]))
    if planar_sub and not length_frozen and offset_type is not None:
        # 長さも最適化するときは、骨のずれが肩の軸に直交する面の中に留まるか（'xz' なら面の法線は y）
        normal = {'xz': np.array([0, 1.0, 0]), 'xy': np.array([0, 0, 1.0])}.get(offset_type)
        planar_sub = normal is not None and abs(float(np.dot(normal, a_s_loc))) > 0.999
    shoulder_fixed = planar_sub and (length_frozen or fix_base)
    p_s = p0 + lv0 if pillar else None

    T = np.asarray(target, float) if target is not None else None
    detail = []                                  # (関節名, 要るトルクの下界, 上限, 説明)

    # --- ① タスクの荷重: 荷物（到達） -------------------------------------------------------
    payload_ok = payload > 0 and task == 'reach' and T is not None
    pay_arm = None
    if payload_ok:
        Wp = payload * G0
        # 根元の関節: 荷物の重さのモーメント（鉛直の軸なら 0）
        tau0 = abs(float(np.dot(a0, np.cross(T - p0, Wp * zdown))))
        if shoulder_fixed:
            sols = _yaw_solutions(a0, p0, a_s_loc, p_s, T)
            if sols:
                vals = []
                for psi in sols:
                    a_s = _rot(a0, psi) @ a_s_loc
                    ps = p0 + _rot(a0, psi) @ (p_s - p0)
                    vals.append(abs(float(np.dot(a_s, np.cross(T - ps, Wp * zdown)))))
                tau_s = min(vals)
                pay_arm = tau_s / Wp
                detail.append((J[1]['name'], tau_s, lim[1], f'荷物 {payload:g} kg × g × 肩から目標までの水平距離 {pay_arm:.3f} m'))
        if tau0 > 1e-9:
            detail.append((j0['name'], tau0, lim[0], f'荷物の重さの、根元の関節まわりのモーメント'))

    # --- ① タスクの荷重: ばねの箱（根元の関節だけ。押す点は箱の面の上、腕のどこで押してもよい） ---------------
    spring_res = None
    if spring and spring.get('k', 0) > 0:
        ax = 0 if spring['axis'] == 'x' else 1
        cpos, half = np.asarray(spring['cube_pos'], float), float(spring['half'])
        tgt = np.asarray(spring['target'], float)
        n_dir = np.zeros(3); n_dir[ax] = 1.0
        init = float(cpos[ax])
        # 押す面: 目標にいる箱の、ばねに逆らって押す側の面（n_dir の負の側）。面の上の点を格子で振る
        oth = 1 - ax
        g = np.linspace(-half, half, 61)
        zs = np.linspace(cpos[2] - half, cpos[2] + half, 21)
        C = np.zeros((len(g) * len(zs), 3))
        k_ = 0
        for u in g:
            for z in zs:
                c = np.zeros(3)
                c[ax] = tgt[ax] - half
                c[oth] = tgt[oth] + u
                c[2] = z
                C[k_] = c; k_ += 1
        r = C - p0
        A = np.einsum('i,ni->n', a0, np.cross(r, n_dir[None, :]))          # 押す向きの力 1 N あたりのモーメント
        P = np.cross(a0[None, :], r)                                        # a0 × r の、面の中の成分が摩擦で打ち消せる量
        Pt = np.linalg.norm(P - np.outer(P @ n_dir, n_dir), axis=1)
        per_N = np.maximum(0.0, np.abs(A) - mu * Pt)                       # 1 N あたりの最小の |τ|（摩擦の向きを最も有利に）
        best_per_N = float(per_N.min())
        worst_per_N = float((np.abs(A) + mu * Pt).max())
        noise = float(spring.get('noise', 0.0))
        us = np.linspace(-noise, noise, 201) if noise > 0 else np.array([0.0])
        disp = tgt[ax] - (init + us)                                        # 目標までのばねの伸び（自然長は各話の初期位置）
        Fn = spring['k'] * np.maximum(disp, 0.0)
        tau_min = Fn * best_per_N                                           # 各話の、最も有利な押し方での要るトルク
        frac_fail = float(np.mean(tau_min > lim[0] + 1e-9))
        spring_res = dict(tau_min_ep=tau_min, frac_fail=frac_fail, best_per_N=best_per_N, worst_per_N=worst_per_N,
                          disp=disp, Fn=Fn)
        info['spring'] = spring_res

    # --- ② リンクの自重（長さが固定・後方延長が設計変数でない・面の中の連鎖が 2〜3 本のときだけ） -----------------
    exact = None
    if (length_frozen and not ext_free and planar_sub and T is not None and task == 'reach'
            and abs(float(np.dot(a0, zdown))) > 0.999 and abs(float(np.dot(a_s_loc, zdown))) < 1e-6 and len(J) - 1 in (2, 3)):
        sols_psi = _yaw_solutions(a0, p0, a_s_loc, p_s, T)
        Jp = J[1:]
        e_z = np.array([0.0, 0.0, 1.0])
        e_x = np.cross(a_s_loc, e_z)
        Lk = [float(np.linalg.norm(j['child_pos'])) for j in Jp]
        th0 = [float(np.arctan2(np.dot(j['child_pos'], e_x), np.dot(j['child_pos'], e_z))) for j in Jp]
        rngs = [j['range'] for j in Jp]
        m_lo, m_hi = [], []
        for j in Jp:
            r_lo, r_hi = _radius_interval(j, size_spec)
            m_lo.append(_capsule_mass(j, r_lo, pipe_wall, pipe_rho)); m_hi.append(_capsule_mass(j, r_hi, pipe_wall, pipe_rho))
        m_lo, m_hi = np.array(m_lo), np.array(m_hi)
        best = None
        for psi in sols_psi:
            R = _rot(a0, psi)
            ps = p0 + R @ (p_s - p0)
            a_s = R @ a_s_loc
            ex_w = np.cross(a_s, e_z)                              # 回した後の面の水平の向き
            tx, tz = float(np.dot(T - ps, ex_w)), float(T[2] - ps[2])
            Q, step = _planar_ik(Lk, th0, rngs, tx, tz, nphi)
            if len(Q) == 0:
                continue
            # 各リンクの絶対角・関節の位置・カプセルの重心（面の座標）
            cum = np.cumsum(Q, axis=1)
            jx = np.zeros((len(Q), len(Jp) + 1))
            cx = np.zeros((len(Q), len(Jp)))
            for i, j in enumerate(Jp):
                a = cum[:, i]
                v = j['child_pos']
                vx, vz = float(np.dot(v, e_x)), float(np.dot(v, e_z))
                jx[:, i + 1] = jx[:, i] + vx * np.cos(a) + vz * np.sin(a)
                cm = (j['cap_s'] + j['cap_e']) / 2.0
                cmx, cmz = float(np.dot(cm, e_x)), float(np.dot(cm, e_z))
                cx[:, i] = jx[:, i] + cmx * np.cos(a) + cmz * np.sin(a)
            # 関節 i の要るトルク = Σ_{k≥i} m_k g (重心の水平位置 − 関節の水平位置) ＋ 荷物 g (先端 − 関節)
            lo_all, hi_all = [], []
            for i in range(len(Jp)):
                dxs = cx[:, i:] - jx[:, i:i + 1]
                base_t = (payload * G0 * (jx[:, -1] - jx[:, i])) if payload > 0 else np.zeros(len(Q))
                t_lo = base_t + G0 * np.sum(np.where(dxs > 0, m_lo[i:], m_hi[i:]) * dxs, axis=1)
                t_hi = base_t + G0 * np.sum(np.where(dxs > 0, m_hi[i:], m_lo[i:]) * dxs, axis=1)
                lo_all.append(t_lo); hi_all.append(t_hi)
            lo_all, hi_all = np.array(lo_all).T, np.array(hi_all).T          # (N, n)
            minabs = np.where((lo_all <= 0) & (hi_all >= 0), 0.0, np.minimum(np.abs(lo_all), np.abs(hi_all)))
            ratio = (minabs / lim[1:][None, :]).max(axis=1)
            k = int(np.argmin(ratio))
            # 刻みの取りこぼし: 最後のリンクの向きを step/2 動かしたときのトルクの変化の上限
            Mtot = payload + float(m_hi.sum())
            slack = G0 * Mtot * float(sum(Lk)) * (step / 2.0 if step else 0.0) * 3.0
            cand = dict(ratio=float(ratio[k]), q=Q[k], tau=minabs[k], slack=slack, n=len(Q), psi=psi)
            if best is None or cand['ratio'] < best['ratio']:
                best = cand
        exact = best
        info['exact'] = exact

    # --- 所見をまとめる -------------------------------------------------------------------
    head = f'静力学（{lim_txt}）: 目標でタスクの荷重を支えられるか'
    # 2026-11-30: リンクの自重を見る逆運動学を回したが、目標に届く姿勢が 1 つも無かった（第1層の幾何は棄却の側だけが確実なので起こる。Bug 119）。
    #   旧はこの場合も「荷重がありません」と答えていたが、自重は荷重であり、判定できなかっただけ
    ik_none = 'exact' in info and exact is None
    if not loads and ik_none:
        F.append(('warn', f'{head}。\n      静力学の逆運動学は、可動域の中で目標に届く姿勢を見つけられませんでした。\n'
                          f'      **リンクの自重の静力学は判定していません**（第1層の幾何は棄却の側だけが確実なので、通っても届く姿勢があるとは限りません）'))
        return F, False, info
    if not loads and exact is None:
        F.append(('info', f'{head}。\n      この課題には静力学で効くタスクの荷重がありません（先端の荷物もばねも無い）。'
                          f'{"箱は床と擦れないので（Bug 108）、押しに要る力も静力学では 0 です。" if task == "pusher" else ""}'
                          f'\n      → **ギア比による棄却は掛かりません**（出力が足りるかは動きの速さで決まり、静力学では判定できない）'))
        return F, False, info
    F.append(('info', f'{head}（{"・".join(loads) if loads else "荷重はリンクの自重だけ"}）'))

    def _payload_max(tau_need, jidx_global, lim_j):
        """支えられる荷物の上限の目安。荷物の項だけが線形に増える関節（肩）で出す。律速が肩でなければ出さない。"""
        if not pay_arm or jidx_global != 1:
            return None
        link_part = tau_need - payload * G0 * pay_arm
        return max(0.0, (lim_j - max(0.0, link_part)) / (G0 * pay_arm))

    # 荷物（と、長さが固定ならリンクの自重）
    if exact is not None:
        jl = int(np.argmax(exact['tau'] / lim[1:]))
        tau_need, lim_j, jn = float(exact['tau'][jl]), float(lim[1 + jl]), J[1 + jl]['name']
        over = (tau_need - lim_j) > exact['slack']
        how = (f'逆運動学の全解 {exact["n"]} 個のうち最も楽な姿勢で、リンクの自重（太さは設計空間で最も有利な値）'
               f'{"と荷物" if payload_ok else ""}を入れて計算（刻みの取りこぼしの幅 {exact["slack"]:.2f} N·m）')
        m_max = _payload_max(tau_need, 1 + jl, lim_j) if payload_ok else None
    elif payload_ok and shoulder_fixed and detail and detail[0][0] == J[1]['name']:
        jn, tau_need, lim_j = detail[0][0], float(detail[0][1]), float(detail[0][2])
        over = tau_need > lim_j + 1e-9
        why_nolink = ('逆運動学が目標に届く姿勢を見つけなかったので' if ik_none
                      else 'リンクの長さも最適化されるので')
        how = (f'{detail[0][3]}。どの形でも同じ値（{why_nolink}、リンクの自重は入れていない。'
               f'腕の一部を肩の後ろへ回して自重で釣り合わせる形は考えない）')
        m_max = _payload_max(tau_need, 1, lim_j)
    else:
        jn = None
        if payload_ok:
            why = ('台座が設計変数で、肩の位置が形によって動く（`+fix_base=true` で固定できる）' if planar_sub and not (length_frozen or fix_base)
                   else '肩より先が 1 つの面の中で動く連鎖ではないか、目標が腕の面に入らない')
            F.append(('warn', f'荷物を支えるトルクは判定できません: {why}。'))
    if jn is not None:
        info['payload'] = dict(joint=jn, tau=tau_need, lim=lim_j, over=over, m_max=m_max)
        what = '荷物' if payload_ok else '腕の自重'
        if over:
            fatal = True
            adv = [f'関節 `{jn}` の駆動器を、上限 **{math.ceil(tau_need)} N·m 以上**のものに替える']
            if m_max is not None:
                adv.append(f'荷物を **{m_max:.1f} kg 以下**にする')
            adv.append('目標を根元へ近づける')
            adv = [f'{"①②③"[i]} {a}' for i, a in enumerate(adv)]
            F.append(('fatal',
                f'**関節のトルクが足りず、目標で{what}を支えられません**（関節 `{jn}`: 要るトルク {tau_need:.1f} N·m ＞ 上限 {lim_j:g} N·m）。\n'
                f'      {how}。\n'
                + (f'      ⚠️ 荷物のトルクの腕の長さは目標の位置で決まるので、**リンクを短くしても直りません**。\n' if payload_ok else '')
                + '      → 次のどれかで直ります: ' + '　'.join(adv)))
        else:
            F.append(('ok', f'目標で{what}を支えられます（関節 `{jn}`: 要るトルク {tau_need:.1f} N·m ≤ 上限 {lim_j:g} N·m、'
                            f'余裕 {(1 - tau_need / lim_j) * 100:.0f} %）。\n      {how}'
                            + (f'\n      支えられる荷物の上限の目安: {m_max:.1f} kg' if m_max is not None else '')))
        # 参考: 長さも最適化する設定では、描いた形（XML の長さ・太さ）でリンクの自重がいくら上乗せになるか
        if payload_ok and exact is None and not length_frozen:
            _f, _x, _i = layer1_statics(chain, task, target, length_frozen=True, fix_base=True, gear_ub=gear_ub,
                                         gear_fixed=gear_fixed, size_spec=None, ext_free=False, payload=payload,
                                         pipe_wall=pipe_wall, pipe_rho=pipe_rho, nphi=nphi)
            if _i.get('payload'):
                d = _i['payload']
                F.append(('info', f'参考（判定に使わない）: 描いた形（XML の長さ・太さ）なら、リンクの自重を入れて関節 `{d["joint"]}` に '
                                  f'{d["tau"]:.1f} N·m（荷物だけの値より {d["tau"] - tau_need:+.1f} N·m）'))

    # ばねの箱
    if spring_res is not None:
        s = spring_res
        tmin, tmax = float(s['tau_min_ep'].min()), float(s['tau_min_ep'].max())
        nz = float(spring.get('noise', 0.0))
        base = (f'根元の関節 `{j0["name"]}` が、目標で箱をばねに逆らって押し続けるのに要るトルク: '
                f'各話の最も有利な押し方で {tmin:.0f}〜{tmax:.0f} N·m（上限 {lim[0]:g}）。\n'
                f'      ばねの伸びは {s["disp"].min():.2f}〜{s["disp"].max():.2f} m（自然長は各話の初期位置。箱の初期位置は ±{nz:.2f} m ずれる）。'
                f'押す点は箱の面の上のどこでもよく、摩擦 {mu:g} が最も有利な向きに働くとした下界で、どの形でも同じ値。\n'
                f'      ⚠️ 押す面の 1 点で押すとした（箱をつかむ・挟むは考えない）')
        k_all = lim[0] / (float(s['disp'].max()) * s['best_per_N']) if s['best_per_N'] > 0 else float('inf')
        info['spring_k_all'] = k_all
        if s['frac_fail'] >= 1.0:
            fatal = True
            F.append(('fatal', f'**関節のトルクが足りず、どの話でも目標で箱を保てません**。\n      {base}\n'
                               f'      → 関節 `{j0["name"]}` の駆動器を上限 **{math.ceil(tmax)} N·m 以上**に替えるか、'
                               f'ばねを **k {k_all:.0f} N/m 以下**にしてください（どの話でも保てる値）。'))
        elif s['frac_fail'] > 0:
            F.append(('warn', f'**話の {s["frac_fail"] * 100:.0f} % では、上限で目標に箱を保てません**（箱の初期位置が目標から遠い話）。\n'
                              f'      {base}\n'
                              f'      ⚠️ 棄却はしません（最も有利な話では保てるため。Bug 51 と同じく、棄却は最も有利な位置で判定する）。\n'
                              f'      → どの話でも保つには、駆動器を上限 **{math.ceil(tmax)} N·m 以上**にするか、ばねを **k {k_all:.0f} N/m 以下**にしてください。'))
        else:
            F.append(('ok', f'どの話でも、上限を超えずに目標で箱を保つ押し方があります。\n      {base}'))
    return F, fatal, info


def layer2(bodies, task):
    """第2層: 学習後の収束形態から読む。"""
    findings = []
    gears, sizes = [], []
    for b in bodies[1:]:
        g = None
        for j in b.joints:
            if j.actuator:
                g = float(j.actuator.gear)
        if g is not None:
            gears.append(g)
        g0 = b.geoms[0] if b.geoms else None
        if g0 is not None and getattr(g0, 'size', None) is not None:
            sizes.append(float(np.asarray(g0.size, dtype=float).flatten()[0]))

    def at(vals, bound, span):
        return vals and all(abs(v - bound) <= span * BOUND_TOL for v in vals)

    gspan, ssz = GEAR_UB - GEAR_LB, SIZE_UB - SIZE_LB
    findings.append(('info', f'収束したギア比: {", ".join(f"{g:.0f}" if g >= 10 else f"{g:.2f}" for g in gears)}'))
    findings.append(('info', f'収束したリンク太さ: {", ".join(f"{s:.3f}" for s in sizes)} m'))
    if GEAR_FIXED and SIZE_FIXED:
        findings.append(('info', 'ギア比も太さも設計変数ではない（部品で固定、軸6）ので、範囲の端に張り付くかは判定しません。'))
        return findings

    if at(gears, GEAR_LB, gspan) and at(sizes, SIZE_LB, ssz):
        # ⚠️ この署名は単独では成否を判定できない（タスクを問わず warn に留める）。
        # Reach では、到達できない tripo_pj_short とサブミリで到達する tripo_pj_mid が
        # **同じ署名**を示した（2026-08-03）。タスクを達成したうえで最小の駆動力を選んだ形でも
        # 下限に張り付く（修論 4.4.2.1）。
        # ⛔ 2026-11-18 まで押しでは 'fatal'（この形ではできない）を出していたが、取り下げた主張の残りで、
        # 今の物理の押しの run には支えが無く（系譜 9-353 の 8）、「総合判定は第1層のみ」（修論 3.12.1）とも食い違った。
        findings.append(('warn',
            'ギア比も太さも下限に張り付いています（省エネ設計に収束）。\n'
            '      タスクを達成したうえで最小の駆動力を選んだ形でも、こうなることがあります。\n'
            '      → この署名だけでは成否を判定できません。第1層（届くか）と第3層（実際に達成したか）で確認してください。'))
    elif at(gears, GEAR_UB, gspan):
        findings.append(('warn',
            'ギア比が選べる範囲の上限に張り付いています（候補）。\n'
            '      出力が足りていても上限に張り付くことがあります（理由は特定していません。系譜 9-360・9-382）。\n'
            '      → この署名だけでは出力不足かどうかは分かりません。出力不足とは言わず、張り付いた関節を候補として挙げます。'))
    elif at(gears, GEAR_LB, gspan):
        findings.append(('info',
            'ギア比が下限に張り付いています。Reach のように「そっと正確に止める」タスクでは正常な収束です\n'
            '      （強すぎるとブレて狙いを外すため、弱い方が有利）。'))
    else:
        # 9-10 の検証で判明: この肯定判定は**単独では誤る**。tripo_pjp_short は
        # 対象に触れられていない（実測 −0.0）のに内部解へ収束しており、ここが ✅ になった。
        # 「与えられた形の中では設計が飽和していない」ことしか意味しないので、そう書く。
        findings.append(('ok',
            'ギア比が範囲の内側で収束しています（設計の飽和は起きていません）。\n'
            '      → ただしこれは**タスクを達成できたという意味ではありません**。'
            '届かない形でも内部解に収束することがあります。\n'
            '      　成否は第1層（届くか）と第3層（実際に動かせたか）で確認してください。'))
    return findings


def layer3(trace, task):
    """第3層: 行動トレースから戦略を分類する。"""
    findings = []
    if task == 'pusher' and trace.get('cube_x'):
        xs = trace['cube_x']
        moved = xs[-1] - xs[0]
        peak = trace.get('peak_v', 0.0)
        start = trace.get('move_start')
        if abs(moved) < 1e-3:
            findings.append(('warn', '対象がまったく動いていません（触れられていない可能性）'))
        elif peak > 5.0 * LEN_SCALE:
            findings.append(('info',
                f'**一撃で吹き飛ばす戦略**に収束しました（最大 {peak:.1f} m/s、{moved:.2f} m 移動）。\n'
                f'      狙った位置に止めたい場合は、Pusher ではなく Target-Pusher タスクを選んでください。'))
        else:
            findings.append(('info',
                f'穏やかに押す戦略に収束しました（最大 {peak:.1f} m/s、{moved:.2f} m 移動）。'))
        if start is not None:
            findings.append(('info', f'動き出しは {start} ステップ目（それ以前は振りかぶり）'))
    elif task == 'reach' and trace.get('dist'):
        d = trace['dist']
        final_mm = d[-1] * 1000
        conv = trace.get('conv_step')
        if conv is None:
            findings.append(('fatal',
                f'**目標にまったく到達できていません**（最後まで {final_mm:.0f} mm 離れたまま）。\n'
                f'      第1層で指摘した幾何的な問題が、実際の動きにもそのまま現れています。'))
        elif final_mm < 5:
            findings.append(('info',
                f'**目標で静止し続ける戦略**に収束しました'
                f'（最終誤差 {final_mm:.1f} mm、{conv} ステップで到達）。'))
        else:
            findings.append(('warn',
                f'目標付近には行きますが、{final_mm:.0f} mm ずれた位置で止まっています'
                f'（{conv} ステップで 10 mm 以内には入りました）。'))
    findings += _joint_usage(trace)
    return findings


# 使われていないと見なす閾値。可動域の何割しか動かなかったら報告するか。
UNUSED_FRAC = 0.10


def _joint_usage(trace):
    """各関節が可動域のどれだけを使ったかを報告する（2026-09-02 追加）。

    **動機**: 第1層は「腕を N 倍に伸ばせ」という反実仮想的な助言を返せるが、
    第2層・第3層は「何が起きたか」を報告できるだけで、
    「設計をどう変えれば結果が変わるか」を出せていなかった（3.12.5 節）。
    関節の使用率は、その穴を**設計を減らす方向**で部分的に埋める。
    使われていない関節が分かれば「固定してよい」と言えるからである。

    ⚠️ **断定はしない。** 「動いていない」と「動く必要がない」は違い、
    学習が不十分で動かせていないだけの可能性がある。第3層は学習の帰結を見る
    確率的な層なので、断定する権限を持たない（5.5.1 節「確率的な層は
    断定してはならない」）。したがって報告は警告に留め、成否の判断はしない。

    検証は第1層の助言と同じ閉ループで行う。すなわち提案どおり関節を固定した
    形態を作って再学習し、性能が落ちないことを確認する（4.4.2 節と同じ手順）。
    """
    use = trace.get('joint_use')
    if not use:
        return []
    findings = []
    detail = '、'.join(f'関節{i+1} {u*100:.0f}%' for i, u in enumerate(use))
    idle = [i for i, u in enumerate(use) if u < UNUSED_FRAC]
    if idle:
        names = '・'.join(f'関節{i+1}' for i in idle)
        findings.append(('warn',
            f'**{names} がほとんど動いていません**（{detail}）。\n'
            f'      → その関節を固定すれば、質量と制御の自由度を減らせる可能性があります。\n'
            f'      　（ただし「動かせていないだけ」の可能性もあります。'
            f'固定した形で学習し直して確かめてください）'))
    else:
        findings.append(('info',
            f'すべての関節が可動域を使っています（{detail}）。'))
    return findings


def _has_unreached(groups):
    """第3層が「達成できていない」旨を報告しているか。

    総合判定を出す権限は第1層のみだが（5.5.1）、第3層が未達を報告しているのに
    総合判定が「幾何的な障害はありません」だけだと**読み手には矛盾に見える**。
    判定は変えず、第3層の報告があることだけを添えるための判定子。
    """
    for title, findings in groups:
        if not title.startswith('第3層'):
            continue
        for level, _ in findings:
            if level == 'fatal':
                return True
    return False


ICON = {'fatal': '❌', 'warn': '⚠️ ', 'ok': '✅', 'info': '  '}


def statics_after_scale(xml_path, scale, task, target, **kw):
    """倍率の助言どおりに腕全体を伸ばした形へ、第1層の静力学を掛け直す（2026-11-30、ユーザー「直そう」）。

    ⭐ なぜ要るか: 倍率の助言は幾何（届くか）だけから出す。伸ばすとリンクの自重とそのモーメントの腕が増えるので、
      届かせる倍率に伸ばした形が、目標で荷重を支えられなくなることがある。そのとき助言は
      「届くことと支えることが両立しない」＝腕全体を伸ばす直し方は無い、と言わなければならない。
      例: 縦型 `e2e_a1v_phys_arm171` の 0.5 倍は目標 (0.8, 0, 0.6) に届かず 1.76 倍の助言が出る（Bug 118 の後）。伸ばした形は
      荷物 18 kg なら肩 147.9 N·m で支えられ、19 kg なら約 155.7 N·m で支えられない。元の短い形では荷物だけのトルク
      149.1 N·m しか数えないので、この掛け直しが無いと 19 kg を見逃す（`--self-check` で固定）。
    伸ばし方は `make_scaled_arm.py` と同じ関数（ファイルは一時ディレクトリにだけ作る）。返り値は `layer1_statics` と同じ。
    """
    import tempfile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_scaled_arm import scale_xml_text
    text, _, _ = scale_xml_text(open(xml_path, encoding='utf-8').read(), float(scale))
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'scaled.xml')
        with open(p, 'w', encoding='utf-8') as f:
            f.write(text)
        chain = parse_statics_chain(p)
    return layer1_statics(chain, task, target, **kw)


def joint_scale(xml_path, task, target, s0, **l1kw):
    """個々の棄却の倍率の最大 s0 から、第1層の幾何のすべてを**同時に**通る最小の倍率を探す（2026-11-30）。

    ⭐ なぜ要るか: 個々の倍率は、その判定を覆す最小の倍率なので、全体の最小はその最大 s0 以上。
      ただし通る倍率が区間の判定がある（ホッケーの狙える向き: 伸ばしすぎると根元の近くに打てない範囲が広がる。
      `rrbot_arm2` は 1.16〜2.15 倍〔Bug 122 の前は 1.21〜2.19 倍〕。Bug 118 の残り（ホッケー））ので、s0 で別の判定がまた棄却しうる。
      s0 で通ればそれが答え。通らなければ上へ 0.05 刻みで最初に通る倍率を探し、0.01 刻みで詰める（上限 4 倍）。
    倍率では直らない棄却（目標の高さが腕の面から外れている等）があれば、4 倍まで探しても通らない。
    伸ばし方は `statics_after_scale` と同じ。返り値: (倍率 または None, s0 で通ったか, s0 で残る棄却の 1 行目のリスト)。
    ADVICE は呼ぶ前の状態に戻す。
    """
    import tempfile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_scaled_arm import scale_xml_text
    src = open(xml_path, encoding='utf-8').read()
    tgt = np.array(target, dtype=float)

    def _run(k):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'scaled.xml')
            with open(p, 'w', encoding='utf-8') as f:
                f.write(scale_xml_text(src, k / 100.0)[0])
            g = parse_arm_xml(p)
        sv = list(ADVICE)
        try:
            return layer1(g, task, tgt, **l1kw)
        finally:
            ADVICE[:] = sv

    def _fatal(k):
        return _run(k)[1]

    k0 = int(round(s0 * 100))
    F0, f0 = _run(k0)
    if not f0:
        return k0 / 100.0, True, []
    remain = [m.splitlines()[0].replace('**', '') for kd, m in F0 if kd == 'fatal']
    lo, hi = k0, None
    for k in range(k0 + 5, 401, 5):
        if not _fatal(k):
            hi = k
            break
        lo = k
    if hi is None:
        return None, False, remain
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _fatal(mid):
            lo = mid
        else:
            hi = mid
    return hi / 100.0, False, remain


def scaled_statics_findings(scale, F, fatal, info):
    """`statics_after_scale` の結果を、助言を受けての所見 1 つにする。(所見, 両立しないか)。"""
    # ⛔ 2026-11-30（Bug 119）: 旧は `k in info` で、逆運動学が姿勢を 1 つも見つけないと `info['exact'] = None` が入り、
    #   「確かめた」扱いで 'ok' の所見を探して IndexError で落ちていた（`e2e_b1v` の到達、1.21 倍）
    checked = any(info.get(k) is not None for k in ('exact', 'payload', 'spring'))
    if not fatal and not checked and 'exact' in info:
        return ('warn', f'届かせる倍率 {scale:.2f} 倍に伸ばした形で、静力学の逆運動学は目標に届く姿勢を見つけられませんでした。\n'
                        f'      **伸ばした形の静力学は判定していません**（第1層の幾何は棄却の側だけが確実なので、'
                        f'通っても届く姿勢があるとは限りません）'), False
    if fatal:
        first = next((m for k, m in F if k == 'fatal'), '').splitlines()[0]
        return ('fatal', f'**届かせる倍率 {scale:.2f} 倍に腕全体を伸ばすと、目標で荷重を支えられません**（伸ばした形の静力学: {first}）。\n'
                         f'      伸ばすとリンクの自重とそのモーメントの腕が増えるためです。\n'
                         f'      → **腕全体を伸ばす直し方では、届くことと支えることが両立しません。**'
                         f'目標を根元へ近づける・荷物を軽くする・駆動器を替える、のどれかと組み合わせてください'), True
    if checked:
        first = next((m for k, m in F if k == 'ok'), '').splitlines()[0]
        return ('ok', f'届かせる倍率 {scale:.2f} 倍に伸ばした形でも、静力学は通ります（{first}）'), False
    return ('info', f'届かせる倍率 {scale:.2f} 倍に伸ばした形にも、静力学で効く荷重はありません'
                    f'（関節の軸が鉛直の水平の腕などで、自重が関節のトルクにならない）'), False


def report(title, groups):
    print(f'\n{"="*72}\n  診断レポート: {title}\n{"="*72}')
    for name, findings in groups:
        if not findings:
            continue
        print(f'\n【{name}】')
        for kind, msg in findings:
            print(f'  {ICON[kind]} {msg}')


def self_check():
    """⭐ Bug 50 の回帰テスト（`--self-check`）。**新しいファイルを作らない。**

    第1層の到達判定が**先端カプセルの半径**を勘定しているかを固定する。
    ⛔ 修正前は半径を **0 として扱っており**（XML の実値 0.0693 すら使っていなかった）、
    `e2e_b1` を「0.7891 m では打点 0.850 m に届かない」と誤って棄却した。
    ⭐ 実際の実効到達は 0.7891 ＋ 設計上限 0.100 ＝ **0.8891 m** で、実走で押せた（系譜 9-186）。
    """
    import copy as _copy, os as _os
    geo = parse_arm_xml(_os.path.join(
        _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
        ASSET_DIR, 'e2e_b1.xml'))
    tgt = np.array(list(map(float, geo['cube']['pos'])), dtype=float)

    # ① ヘルパーは「設計上限と実値の大きい方」を返す
    assert abs(tip_radius(geo, 0.10) - 0.10) < 1e-9, tip_radius(geo, 0.10)
    assert abs(tip_radius(geo, 0.0) - 0.0693) < 1e-4, tip_radius(geo, 0.0)

    # ② 打点は「対象の手前の面 − 先端半径」まで下がっている（Bug 50 の本体）
    reach = kinematic_reach(geo['lengths'], geo['offsets'])
    near = float(np.linalg.norm(tgt[:2] - np.array(geo['base_pos'])[:2])) \
        - float(geo['cube']['half']) - tip_radius(geo, 0.10)
    assert abs(reach - 0.7891) < 1e-3, reach
    assert abs(near - 0.750) < 1e-3, near          # 0.850 − 0.100。修正前は 0.850 だった
    assert reach > near, '⛔ e2e_b1 は届くはず（系譜 9-186 で実走が押した）'

    ADVICE.clear()
    _, fatal_ok = layer1(geo, 'pusher', tgt, length_frozen=True, tip_ub=0.10)
    assert not fatal_ok, '⛔ 届く形態を棄却している。Bug 50 の修正が効いていない'

    # ③ **本当に届かない形態はまだ棄却する**（修正が棄却を殺していないこと）
    short = _copy.deepcopy(geo)
    short['lengths'] = [l * 0.6 for l in geo['lengths']]
    short['offsets'] = [o * 0.6 for o in geo['offsets']]
    ADVICE.clear()
    _, fatal_short = layer1(short, 'pusher', tgt, length_frozen=True, tip_ub=0.10)
    assert fatal_short, '⛔ 0.6 倍でも棄却されない。判定が緩みすぎている'
    assert ADVICE, '⛔ 棄却したのに倍率の助言が無い（閉ループが閉じない）'

    # ④ ⭐ 9-368: 第1層の静力学（ギア比による棄却）。確かめの値は系譜 9-366（荷物）・9-354（ばねの箱）
    ch = parse_statics_chain(_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                                           ASSET_DIR, 'e2e_a1v_phys_arm171.xml'))
    kw = dict(fix_base=True, gear_ub=150.0, offset_type='xz')
    res = {}
    for frozen in (True, False):
        for mp in (10.0, 20.0):
            _, fat, inf = layer1_statics(ch, 'reach', [0.8, 0.0, 0.15], length_frozen=frozen, payload=mp, **kw)
            res[(frozen, mp)] = (fat, inf['payload']['tau'])
    assert not res[(False, 10.0)][0] and not res[(True, 10.0)][0], '⛔ 荷物 10 kg を棄却している（肩 78.5〜85.6 N·m < 150）'
    assert res[(False, 20.0)][0] and res[(True, 20.0)][0], '⛔ 荷物 20 kg を棄却しない（肩 157 N·m > 150）'
    assert abs(res[(False, 20.0)][1] - 20 * G0 * 0.8) < 1e-6, res[(False, 20.0)]      # 荷重だけ: m g × 水平距離 0.8 m
    assert abs(res[(True, 10.0)][1] - 85.62) < 0.05, res[(True, 10.0)]                # 自重込み（probe_vertical_payload.py と一致）
    sp = lambda k, nz: layer1_statics(ch, 'pusher', None, length_frozen=False, **kw,
                                      spring=dict(k=k, axis='y', target=[1.0, 0.30], cube_pos=[1.0, 0.0, 0.2], half=0.15, noise=nz))
    _, f900, i900 = sp(900.0, 0.0)
    _, f350, _ = sp(350.0, 0.0)
    assert f900 and abs(float(i900['spring']['tau_min_ep'].min()) - 209.25) < 0.01, '⛔ k 900 の下界が 9-354 の 209 N·m と合わない'
    assert not f350, '⛔ k 350（81〜129 N·m）を棄却している'
    _, f900n, i900n = sp(900.0, 0.1)
    assert not f900n and 0.85 < i900n['spring']['frac_fail'] < 1.0, '⛔ 箱の初期位置のずれ ±0.1 m で、保てない話の割合が想定（約 92 %）と違う'
    _, fp, _ = layer1_statics(parse_statics_chain(_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                              ASSET_DIR, 'e2e_b1.xml')), 'pusher', None, length_frozen=True, fix_base=False, gear_ub=150.0)
    assert not fp, '⛔ 荷重の無い水平の押しを静力学で棄却している'

    # ⑤ ⭐ 2026-11-30: 倍率の助言どおりに伸ばした形へ静力学を掛け直す（届くことと支えることが両立しない例を見逃さない）
    import tempfile as _tf
    _saved_advice = list(ADVICE)                  # 下の表示が ③ の助言を使うので、終わったら戻す
    sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from make_scaled_arm import scale_xml_text
    _src = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), ASSET_DIR, 'e2e_a1v_phys_arm171.xml')
    _tgt = np.array([0.8, 0.0, 0.6])
    with _tf.TemporaryDirectory() as _td:
        _half = _os.path.join(_td, 'half.xml')
        open(_half, 'w', encoding='utf-8').write(scale_xml_text(open(_src, encoding='utf-8').read(), 0.5)[0])
        ADVICE.clear()
        _, _fh = layer1(parse_arm_xml(_half), 'reach', _tgt, True)
        assert _fh and abs(max(ADVICE) - 1.76) < 1e-9, ('⛔ 縦型の 0.5 倍の助言が 1.76 倍でない（Bug 118: 柱も伸びる）', ADVICE)
        # Bug 118: 助言の倍率で伸ばすと通り、0.01 小さいと通らない（最小で十分）
        for _sc, _want in ((max(ADVICE), False), (round(max(ADVICE) - 0.01, 2), True)):
            _p = _os.path.join(_td, f'h{_sc}.xml')
            open(_p, 'w', encoding='utf-8').write(scale_xml_text(open(_half, encoding='utf-8').read(), _sc)[0])
            _sv = list(ADVICE)
            _, _f = layer1(parse_arm_xml(_p), 'reach', _tgt, True)
            ADVICE[:] = _sv
            assert _f == _want, (f'⛔ {_sc} 倍で伸ばした形の判定が {"棄却" if _f else "通過"}（Bug 118 の再発）')
        _k = dict(length_frozen=True, fix_base=True, gear_ub=150.0)
        _, _f0, _ = layer1_statics(parse_statics_chain(_half), 'reach', _tgt, payload=19.0, **_k)
        assert not _f0, '⛔ 短い形のまま（荷物だけ 149.1 N·m）で 19 kg を棄却している。この検査の前提が変わった'
        _r = {}
        for _mp in (18.0, 19.0):
            _F, _fat, _inf = statics_after_scale(_half, max(ADVICE), 'reach', _tgt, payload=_mp, **_k)
            _r[_mp] = (scaled_statics_findings(max(ADVICE), _F, _fat, _inf)[1], float(_inf['payload']['tau']))
        assert not _r[18.0][0] and abs(_r[18.0][1] - 147.87) < 0.05, ('⛔ 18 kg は 1.76 倍で両立するはず（肩 147.9 N·m）', _r)
        assert _r[19.0][0] and _r[19.0][1] > 150.0, ('⛔ 19 kg は 1.76 倍で両立しないはず', _r)
        # 水平の腕は自重が関節のトルクにならないので、伸ばしても何も言わない
        _F, _fat, _inf = statics_after_scale(_os.path.join(_os.path.dirname(_src), 'e2e_b1.xml'), 1.99, 'pusher', None,
                                             length_frozen=True, fix_base=False, gear_ub=150.0)
        assert scaled_statics_findings(1.99, _F, _fat, _inf)[0][0] == 'info', '⛔ 水平の腕を伸ばした形に静力学の所見を出している'
        # Bug 119: 伸ばした形で逆運動学が姿勢を見つけないとき（e2e_b1v の 1.21 倍）は、落ちずに「判定していない」と言う
        _F, _fat, _inf = statics_after_scale(_os.path.join(_os.path.dirname(_src), 'e2e_b1v.xml'), 1.21, 'reach', [0.8, 0.0, 0.15], **_k)
        assert _inf.get('exact', 0) is None and scaled_statics_findings(1.21, _F, _fat, _inf)[0][0] == 'warn', \
            '⛔ 逆運動学が姿勢を見つけない伸ばした形の扱いが違う（Bug 119）'
    ADVICE[:] = _saved_advice

    # ⑥ ⭐ 2026-11-30（Bug 118 の残り（zxxz））: 先端のねじれの関節のリンクは柱ではなく前のリンクの延長。
    #   `e2e_a1v_ax_zxxz`（軸 z・x・x・z）は MuJoCo の順運動学で目標 (0.8, 0, 0.15) に 5.4 mm まで届き、肩の高さは 0.2395 m。
    #   旧の分け方（自分の軸に平行なら位置によらず柱）は肩 0.516 m・先端のリンクを鎖から外し、到達を棄却していた
    _zx = parse_arm_xml(_os.path.join(_os.path.dirname(_src), 'e2e_a1v_ax_zxxz.xml'))
    _par, _perp, _, _parts, _ex = split_pillar(_zx['lengths'], _zx['dirs'], _zx['axes'], _zx['ranges'])
    assert abs(sum(_par) - 0.2195) < 1e-6 and len(_perp) == 2 and abs(_perp[1] - (0.3308 + 0.2763)) < 1e-6 and _ex, \
        ('⛔ zxxz の柱と鎖の分け方が違う（柱は根元の 0.2195 m だけ、先端の 0.2763 m は 0.3308 m の延長）', _par, _perp)
    _sv = list(ADVICE)
    _, _fz = layer1(_zx, 'reach', np.array([0.8, 0.0, 0.15]), True)
    ADVICE[:] = _sv
    assert not _fz, '⛔ zxxz の到達（順運動学で届く）を棄却している（Bug 118 の残り（zxxz） の再発）'
    #   押し: 最も手前（0.65 m）は肘が曲がりきらず届かないが、名目の位置で触れる 0.794 m には順運動学で 5 mm まで届く
    _sv = list(ADVICE)
    _Fp, _fzp = layer1(_zx, 'pusher', np.array(list(map(float, _zx['cube']['pos']))), True)
    ADVICE[:] = _sv
    assert not _fzp, '⛔ zxxz の押し（名目の位置で触れられる）を棄却している（B が最も手前の 1 点しか見ていない、Bug 118 の残り（zxxz））'
    print('✅ ねじれの関節と押しの触れうる位置（Bug 118 の残り（zxxz））: zxxz は柱 0.2195 m・先端のリンクを前の延長にして、'
          '到達（順運動学で 5.4 mm）と押し（名目の位置で 5 mm）を通す')

    # ⑦ ⭐ 2026-11-30（Bug 118 の残り（ホッケー））: 狙える向きの助言は、その判定そのものを倍率で二分探索する。
    #   `e2e_hockey_s035`（パック ±0.25）は狙える向きだけなら 1.05 倍、可動域（B）を含めた全体は 1.29 倍で通る。
    #   旧は非平面の水平到達限界で割って 1.56 倍と答え、最後の助言（最大値）が 1.56 倍になっていた
    _hk = _os.path.join(_os.path.dirname(_src), 'e2e_hockey_s035.xml')

    def _hk_judge(path):
        _g = parse_arm_xml(path)
        _c = np.array(list(map(float, _g['cube']['pos'])), dtype=float)
        _d, _rr = float(_g['cube']['half']) + tip_radius(_g), float(np.linalg.norm(_c[:2]))
        _c[:2] *= (_rr - _d) / _rr            # main() と同じ: 目標は打点（パック中心より d_strike 手前）
        _sv = list(ADVICE)
        ADVICE.clear()
        _F, _f = layer1(_g, 'hockey', _c, True, spread_y=0.25)
        _adv_h = list(ADVICE)
        ADVICE[:] = _sv
        return _F, _f, _adv_h
    _F, _f, _adv_h = _hk_judge(_hk)
    _strike_msg = next((m for k, m in _F if k == 'fatal' and '狙える向き' in m), '')
    #   ⭐ Bug 122（11-30 夜）: 縦型の腕は根元を柱として数えるようになり、狙える向きは 1.05 → 1.41 倍、全体も 1.29 → 1.41 倍
    assert _f and '**1.41 倍**' in _strike_msg and max(_adv_h) == 1.41, \
        ('⛔ e2e_hockey_s035 の助言が 狙える向き 1.41 倍・全体 1.41 倍 でない（Bug 118 の残り（ホッケー）・Bug 122 の再発）', _adv_h)
    with _tf.TemporaryDirectory() as _td:
        for _sc, _want in ((1.41, False), (1.40, True)):
            _p = _os.path.join(_td, f'hk{_sc}.xml')
            open(_p, 'w', encoding='utf-8').write(scale_xml_text(open(_hk, encoding='utf-8').read(), _sc)[0])
            assert _hk_judge(_p)[1] == _want, f'⛔ e2e_hockey_s035 を {_sc} 倍に伸ばした形の判定が {"棄却" if not _want else "通過"}（助言が最小で十分でない）'
    print('✅ ホッケーの倍率の助言（Bug 118 の残り（ホッケー）・Bug 122）: e2e_hockey_s035（±0.25）は狙える向き・全体とも 1.41 倍'
          '（1.41 倍に伸ばすと通り 1.40 倍では棄却）')

    # ⑦-2 ⭐ Bug 122（11-30 夜）: 狙える向きは腕の型に合わせて数える。既知の失敗 3 つ:
    #   縦型の s035（ずれ 0）は根元を面の中で倒せる関節と数えて 3/9 で通していた（正しくは 0/9 で棄却）。
    #   水平の fix1（根元 0° 固定）は鉛直面の鎖と数えて棄却していた（正しくは 9/9）。学習したホッケーの easy は 9/9 のまま
    def _strike_count(name, spread):
        _g = parse_arm_xml(_os.path.join(_os.path.dirname(_src), name + '.xml'))
        _c = np.array(list(map(float, _g['cube']['pos'])), dtype=float)
        _dk = float(_g['cube']['half']) + tip_radius(_g)
        _sm = strike_model(_g)
        _ys = [_c[1]] if spread <= 0 else list(np.linspace(_c[1] - spread, _c[1] + spread, 5))
        _out = []
        for _y in _ys:
            _pk = np.array([_c[0], _y], dtype=float)
            _out.append(strikeable(_g['lengths'], _g.get('ranges') or [], _dk, _pk,
                                   shot_directions(_pk, 1.55, 0.15, (0.50, -0.50)), float(_c[2]), model=_sm)[0])
        return _sm['kind'], _out
    _k1, _n1 = _strike_count('e2e_hockey_s035', 0.0)
    assert _k1 == 'vert' and _n1 == [0], ('⛔ 縦型の s035（ずれ 0）を通している（根元を面の中で倒れる関節と数えた、Bug 122 の再発）', _k1, _n1)
    _k2, _n2 = _strike_count('tripo_arm_v2c_pj_mid_phys_arm171_fix1', 0.0)
    assert _k2 == 'horiz' and _n2 == [9], ('⛔ 水平の fix1 を棄却している（水平の腕を鉛直面の鎖と数えた、Bug 122 の再発）', _k2, _n2)
    _k3, _n3 = _strike_count('e2e_hockey_easy', 0.25)
    assert _k3 == 'vert' and _n3 == [9] * 5, ('⛔ 学習したホッケーの easy（±0.25）が 9/9 でない', _k3, _n3)
    print('✅ 狙える向きの腕の型（Bug 122）: 縦型 s035 はずれ 0 で 0/9（棄却）、水平 fix1 は 9/9（通す）、easy（±0.25）は 5 位置とも 9/9')

    # ⑧ ⭐ 2026-11-30（Bug 120）: 静力学の逆運動学は、刻みより狭い可動域（固定した関節の 0〜0）でも解を見つける。
    #   `e2e_a1v_fix4`（関節 4 を 0〜0 に固定）は幾何で届く（残り 0.010 m）のに、旧は姿勢 0 個で「荷重がありません」と答えていた。
    #   姿勢が見つからないとき（e2e_b1v。幾何でも棄却される）は「荷重が無い」ではなく「判定していない」と言う
    _k = dict(length_frozen=True, fix_base=True, gear_ub=150.0)
    _t8 = np.array([0.8, 0.0, 0.15])
    _F8, _f8, _i8 = layer1_statics(parse_statics_chain(_os.path.join(_os.path.dirname(_src), 'e2e_a1v_fix4.xml')), 'reach', _t8, **_k)
    assert _i8.get('exact') is not None and not _f8 and any(k == 'ok' and '自重' in m for k, m in _F8), \
        ('⛔ e2e_a1v_fix4 で静力学の逆運動学が姿勢を見つけない（Bug 120 の再発: 固定した関節の可動域を刻みが拾わない）', _F8)
    _n8 = int(_i8['exact']['n'])
    _F8, _f8, _i8 = layer1_statics(parse_statics_chain(_os.path.join(_os.path.dirname(_src), 'e2e_b1v.xml')), 'reach', _t8, **_k)
    assert 'exact' in _i8 and _i8['exact'] is None and _F8[-1][0] == 'warn' and '判定していません' in _F8[-1][1], \
        ('⛔ 姿勢が見つからないのに「判定していない」と言わない（Bug 120）', _F8)
    # ⑨ ⭐ 2026-11-30: 個々の倍率の最大で第1層の幾何をすべて同時に通るかを、伸ばした XML で確かめる（joint_scale）。
    #   `rrbot_arm2` のホッケー（パック 1 点）は狙える向きの通る倍率が区間で、下から始めれば最小の 1.16 倍（Bug 122 で水平の平面の鎖として数えるようになり 1.21 → 1.16）、
    #   区間より上の 2.5 倍から始めれば 4 倍まで通らない。目標の高さが面から外れる `rrbot_arm_box` の到達は倍率では直らない
    _ra2 = _os.path.join(_os.path.dirname(_src), 'rrbot_arm2.xml')
    _g9 = parse_arm_xml(_ra2)
    _c9 = np.array(list(map(float, _g9['cube']['pos'])), dtype=float)
    _d9, _r9 = float(_g9['cube']['half']) + tip_radius(_g9), float(np.linalg.norm(_c9[:2]))
    _c9[:2] *= (_r9 - _d9) / _r9
    _j_lo = joint_scale(_ra2, 'hockey', _c9, 1.0, length_frozen=True)
    _j_hi = joint_scale(_ra2, 'hockey', _c9, 2.5, length_frozen=True)
    assert _j_lo[:2] == (1.16, False) and _j_hi[0] is None, ('⛔ joint_scale が区間の下から最小を、上から「無い」を返さない', _j_lo, _j_hi)
    _j_box = joint_scale(_os.path.join(_os.path.dirname(_src), 'rrbot_arm_box.xml'), 'reach', [0.8, 0.0, 0.15], 1.46, length_frozen=True)
    assert _j_box[0] is None and any('目標の高さ' in r for r in _j_box[2]), ('⛔ 倍率では直らない棄却を名指ししない', _j_box)
    print('✅ 倍率の助言の組み合わせ（joint_scale）: rrbot_arm2 のホッケーは 1.0 倍から 1.16 倍・2.5 倍からは無し、'
          'rrbot_arm_box の到達は目標の高さが残って無し')

    # ⑩ ⭐ 2026-11-30（Bug 118 の残り（設計モードの押しの B））: 設計モードの B も、押しで触れうる長方形のどこにも届かないときだけ棄却する。
    #   2 本 0.5 m・肘 ±90° の腕は内側に半径 0.707 m の穴を持つ。リンクが動かない箱（軸6 の bone_len で動かないリンク）では、
    #   最も手前の 0.65 m は届かない（旧はこの 1 点で棄却）が、0.65〜0.85 m の長方形には届く。動かない箱の答えは凍結モードと一致する
    _fx, _L10, _R10 = ('bone_len', 0.1, 0.2, []), [0.5, 0.5], [(-90.0, 90.0), (-90.0, 90.0)]
    _pt = zonotope_chain_reach(_L10, _R10, 0.65, 0.0, _fx)
    assert _pt[0] and not _pt[1], ('⛔ この検査の前提（最も手前の 1 点には届かない）が崩れた', _pt)
    for _args, _want in (((0.65, -0.05, 0.85, 0.05), True), ((0.30, -0.05, 0.45, 0.05), False), ((1.2, -0.05, 1.3, 0.05), False)):
        _z = zonotope_chain_reach(_L10, _R10, _args[0], _args[1], _fx, d_hi=_args[2], dz_hi=_args[3])
        _q = planar_chain_reach(_L10, _R10, _args[0], _args[1], d_hi=_args[2], dz_hi=_args[3])
        assert _z[0] and _z[1] == _want and _q[1] == _want and abs(_z[2] - _q[2]) < 1e-6, \
            (f'⛔ 設計モードの B の長方形 {_args} が {"届く" if _want else "届かない"} にならないか、凍結モードと合わない', _z, _q)
    print('✅ 設計モードの押しの B（Bug 118 の残り）: 内側の穴のある腕は最も手前の 1 点では棄却、触れうる長方形では通す'
          '（穴の中だけ・遠すぎは棄却、動かない箱では凍結モードと一致）')

    # ⑪ ⭐ 2026-11-30（Bug 118 の残り（設計モードの肩の高さ））: 設計モードの B は高さの差を 0 とみなさず、肩の高さの範囲で見る。
    #   同じ腕（穴の半径 0.707 m）を高さ 0.4 m の柱に載せ、高さ 0 の目標を水平 0.65 m に置く。差 0 なら穴の中で棄却（旧）、
    #   実際の差 −0.4 m なら肩からの距離 0.763 m で届く。柱が動かない箱では範囲は 1 点で凍結モードと一致、動く箱では区間で通す
    _sl, _sh = design_shoulder_range(0.0, [0.4], ('bone_len', 0.1, 0.2, []))
    assert abs(_sl - 0.4) < 1e-6 and abs(_sh - 0.4) < 1e-6, ('⛔ 動かない柱の肩の高さが 1 点にならない', _sl, _sh)
    _old = zonotope_chain_reach(_L10, _R10, 0.65, 0.0, _fx)
    _new = zonotope_chain_reach(_L10, _R10, 0.65, 0.0 - _sh, _fx, dz_hi=0.0 - _sl)
    _q = planar_chain_reach(_L10, _R10, 0.65, -0.4)
    assert _old[0] and not _old[1] and _new[0] and _new[1] and _q[1] and abs(_new[2] - _q[2]) < 1e-6, \
        ('⛔ 動かない柱で、差 0 では棄却・実際の差では届く、にならない', _old, _new, _q)
    _sl, _sh = design_shoulder_range(0.0, [0.4], ('bone_len', 0.1, 0.6, [0.4]))
    _mv = zonotope_chain_reach(_L10, _R10, 0.65, 0.0 - _sh, _fx, dz_hi=0.0 - _sl)
    assert abs(_sl - 0.1) < 1e-6 and abs(_sh - 0.6) < 1e-6 and _mv[0] and _mv[1], ('⛔ 動く柱の肩の高さの区間で通らない', _sl, _sh, _mv)
    print('✅ 設計モードの肩の高さ（Bug 118 の残り）: 動かない柱では差 0 で棄却していた目標に実際の差で届く（凍結モードと一致）、'
          '動く柱は肩の高さの区間 0.1〜0.6 m で通す')

    # ⑫ ⭐ 2026-12-01（Bug 124）: 設計モードの柱の横のずれ。e2e_a1v を rel_frac [0.5, 2.93, 0.5]（縦型の cfg）で見る。
    #   柱 0.2195 m の横の箱 ±0.1098 m で肩が水平にずれる（xml_robot で柱の offset_x を上限にすると肩 body 11 が x へ 0.1098 m 動く。
    #   `+fix_base=true` では柱を横に動かすパラメータが無い）。旧はずれを数えず、A は 3.003 m・B は鎖の横の箱だけで見ていた。
    #   A: 水平 3.06 m は旧で棄却（3.003 m まで）、ずれ込み 3.112 m では通す。3.2 m と fix_base では棄却のまま
    #   B: 鎖の関節を ±0.2° に絞る（ほぼ真上）と、水平に効くのは横の箱だけ（鎖 0.505 m＋柱 0.110 m）。0.55 m は旧で棄却（残り 0.033 m）
    _a1 = parse_arm_xml(_os.path.join(_os.path.dirname(_src), 'e2e_a1v.xml'))
    _rf = ('rel_frac', 0.5, 2.93, 0.5)
    _a1b = dict(_a1, ranges=[_a1['ranges'][0]] + [(-0.2, 0.2)] * 3)
    _sv = list(ADVICE)
    for _g12, _t12, _fb12, _want12 in ((_a1, [3.06, 0, 0.15], False, False), (_a1, [3.06, 0, 0.15], True, True),
                                       (_a1, [3.2, 0, 0.15], False, True),
                                       (_a1b, [0.55, 0, 1.5], False, False), (_a1b, [0.55, 0, 1.5], True, True),
                                       (_a1b, [0.70, 0, 1.5], False, True)):
        _F12, _f12 = layer1(_g12, 'reach', np.array(_t12, dtype=float), False, offset_half=_rf, fix_base=_fb12)
        assert bool(_f12) == _want12, (f'⛔ 柱の横のずれ（Bug 124）: 目標 {_t12}・fix_base={_fb12} で '
                                       f'{"棄却" if _want12 else "通過"} にならない', [m for k, m in _F12 if k == 'fatal'])
    ADVICE[:] = _sv
    print('✅ 設計モードの柱の横のずれ（Bug 124）: e2e_a1v（rel_frac）で、全長 3.06 m・可動域 0.55 m をずれ ±0.110 m で通す'
          '（旧と fix_base は棄却）、ずれを足しても遠い 3.2 m・0.70 m は棄却')

    # ⑬ ⭐ 2026-12-01（Bug 125）: ① fix_base では根元の柱が設計図のまま＝肩の高さは 1 点。目標 (1.5, 0, 3.0) は肩 (0, 0.2395) から
    #   3.142 m で、鎖の上限 3.003 m を越える（本当に届かない）。旧は A で高さの差 0・B で柱の範囲（肩 0.13〜0.66 m）として通していた。
    #   fix_base でなければ柱が伸びて届きうるので通す。② 柱 2 本（合成）で fix_base なら 2 本目の横の幅だけ（0.060 m）がずれに残る。
    #   ③ 可動域の幅 0 の鎖は余地 0 で、厳密に届く点を数値誤差（1.2e-10 m）で棄却していた
    _sv = list(ADVICE)
    _F13, _f13 = layer1(_a1, 'reach', np.array([1.5, 0.0, 3.0]), False, offset_half=_rf, fix_base=True)
    assert _f13, ('⛔ fix_base の肩の高さ（Bug 125）: 届かない高い目標を通している', [m for k, m in _F13 if k == 'fatal'])
    _F13, _f13 = layer1(_a1, 'reach', np.array([1.5, 0.0, 3.0]), False, offset_half=_rf, fix_base=False)
    assert not _f13, ('⛔ fix_base でない設計モードで、柱が伸びれば届く高い目標を棄却している', [m for k, m in _F13 if k == 'fatal'])
    _g2p = dict(_a1, lengths=[0.1, 0.1195] + _a1['lengths'][1:], axes=[(0, 0, 1), (0, 0, 1)] + _a1['axes'][1:],
                dirs=[_a1['dirs'][0]] * 2 + _a1['dirs'][1:], ranges=[_a1['ranges'][0]] * 2 + _a1['ranges'][1:], offsets=None)
    for _fb13, _w13 in ((True, '0.060'), (False, '0.110')):
        _F13, _ = layer1(_g2p, 'reach', np.array([0.8, 0.0, 0.15]), False, offset_half=_rf, fix_base=_fb13)
        assert any(f'最大 {_w13} m ずれえます' in m for k, m in _F13), \
            (f'⛔ 柱 2 本で fix_base={_fb13} のずれが {_w13} m にならない（Bug 125）', [m for k, m in _F13 if 'ずれ' in m])
    ADVICE[:] = _sv
    _z13 = zonotope_chain_reach([0.4031, 0.3308, 0.2763], [(0.0, 0.0)] * 3, 0.5, 1.2, _rf)
    assert _z13[0] and _z13[1] and _z13[3] == 0.0, ('⛔ 余地 0 の鎖で厳密に届く点を棄却している（Bug 125）', _z13)
    print('✅ fix_base の肩の高さ・余地 0（Bug 125）: fix_base では肩 1 点で届かない高い目標を棄却（旧は通した）・柱が動けば通す、'
          f'柱 2 本は fix_base で 2 本目の横 0.060 m だけ、余地 0 の鎖は残り {_z13[2]:.1e} m で通す')

    # ⑭ ⭐ 2026-12-01（Bug 126）: B の平面の鎖の仮定。e2e_a1v の軸と可動域を差し替え、順運動学で作った「届く」目標を旧は棄却していた。
    #   ① 面の反対側: 鎖の可動域が負の側だけ（後ろへ倒れる）でも、根元を 180° 回せば前の目標に届く
    #   ② 逆向きの軸（y, −y, y）: 肩 90°・肘 90° で上腕が水平・前腕が真上に戻る。同じ向きの軸なら本当に届かないので棄却のまま
    #   ③ x と y が混ざる（z-x-y-y）: 肩を x まわりに 90° 倒し、肘を y まわりに 90° 曲げると、先端は肩の高さのまま面の外へ出る
    #   ④ 棄却する力: z-x-y-y（±90°）は目標 (0.8, 0, 0.15) に 3 次元で 0.0895 m 届かない（最適化で確かめた）。旧の平面の鎖は通していた
    #   ⑤ 設計モードで x と y が混ざる腕は B で棄却せず、警告を出す
    def _fk14(g, qd):
        _Rk, _pk = np.eye(3), np.asarray(g['base_pos'], dtype=float).copy()
        for _l, _dv, _ax, _q in zip(g['lengths'], g['dirs'], g['axes'], np.deg2rad(qd)):
            _Rk = _Rk @ _rotmats(_ax, [_q])[0]
            _pk = _pk + _Rk @ (_l * np.asarray(_dv, dtype=float))
        return _pk
    _sv = list(ADVICE)
    _Y, _Ym, _X, _Z = (0, 1, 0), (0, -1, 0), (1, 0, 0), (0, 0, 1)
    for _nm14, _ax14, _rg14, _q14, _want14 in (
            ('面の反対側', [_Z, _Y, _Y, _Y], [(-180, 180), (-90, -10), (-90, 0), (-90, 0)], [180, -45, -30, -20], False),
            ('逆向きの軸', [_Z, _Y, _Ym, _Y], [(-180, 180), (89, 91), (89, 91), (-1, 1)], [0, 90, 90, 0], False),
            ('同じ向きの軸（本当に届かない）', [_Z, _Y, _Y, _Y], [(-180, 180), (89, 91), (89, 91), (-1, 1)], [0, 90, 90, 0], True),
            ('x と y が混ざる', [_Z, _X, _Y, _Y], [(-180, 180), (89, 91), (-90, 90), (-1, 1)], [30, 90, 90, 0], False)):
        # 「本当に届かない」は ② の目標（逆向きの軸で作った点）を同じ向きの軸の腕に当てる
        _g14 = dict(_a1, axes=_ax14, ranges=_rg14)
        _t14 = _fk14(dict(_a1, axes=[_Z, _Y, _Ym, _Y]) if _want14 else _g14, _q14)
        _F14, _f14 = layer1(_g14, 'reach', _t14, True)
        assert bool(_f14) == _want14, (f'⛔ B の平面の鎖（Bug 126）: {_nm14} で {"棄却" if _want14 else "通過"} にならない',
                                       _t14, [m for k, m in _F14 if k == 'fatal'])
    _F14, _f14 = layer1(dict(_a1, axes=[_Z, _X, _Y, _Y]), 'reach', np.array([0.8, 0.0, 0.15]), True)
    assert _f14 and any('関節の可動域では目標に届きません' in m for k, m in _F14 if k == 'fatal'), \
        ('⛔ z-x-y-y（±90°）の届かない目標を B で棄却していない（Bug 126）', [m for k, m in _F14 if k == 'fatal'])
    _F14, _f14 = layer1(dict(_a1, axes=[_Z, _X, _Y, _Y]), 'reach', np.array([0.8, 0.0, 0.15]), False, offset_half=_rf)
    assert any('振れる関節の軸が 1 つの向きにそろっていない' in m for k, m in _F14), ('⛔ 設計モードの軸の混ざる腕に警告が無い（Bug 126）',)
    ADVICE[:] = _sv
    print('✅ B の平面の鎖（Bug 126）: 面の反対側・逆向きの軸・x と y の混ざる腕で届く目標を通す（旧は棄却）、'
          '同じ向きの軸で届かない目標と z-x-y-y の (0.8, 0, 0.15)（3 次元で 0.0895 m 届かない）は棄却、設計モードの混ざる腕は警告')

    print(f'✅ 静力学の逆運動学（Bug 120）: e2e_a1v_fix4（関節 4 を固定）で姿勢 {_n8} 個・自重を支えられる、'
          'e2e_b1v は姿勢が無く「判定していない」')

    print(f'✅ 倍率の助言（Bug 118）と、その後の静力学（Bug 117）: 縦型 0.5 倍 → 1.76 倍（伸ばすと通り 1.75 倍では棄却）、18 kg は両立（147.9 N·m）・19 kg は両立しない（{_r[19.0][1]:.1f} N·m）、水平の腕は対象外')

    print('✅ Bug 50 回帰テスト 3 項目すべて通過')
    print('✅ 9-368 静力学: 荷物 10 kg を通し 20 kg を棄却（荷重だけ・自重込みとも）、ばね k 900 の下界 209.25 N·m（9-354）・'
          f'k 350 は通す、箱のずれ ±0.1 m では k 900 を棄却せず保てない話 {i900n["spring"]["frac_fail"] * 100:.0f} %、水平の押しは棄却しない')
    print(f'   先端半径: 実値 {tip_radius(geo, 0.0):.4f} / 設計上限込み {tip_radius(geo, 0.10):.4f}')
    print(f'   e2e_b1: 実効到達 {reach:.4f} m > 打点 {near:.4f} m → 棄却しない ⭐')
    print(f'   0.6 倍: 棄却する ⭐  助言 {max(ADVICE):.2f} 倍')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-check', action='store_true', dest='self_check',
                    help='Bug 50 の回帰テストだけ走らせる（XML を新たに作らない）')
    ap.add_argument('--xml', help='assets/mujoco_envs 内の XML 名（拡張子なし）')
    ap.add_argument('--task', default='reach', choices=['reach', 'pusher', 'hockey'])
    ap.add_argument('--target', nargs=3, type=float, default=None,
                    help='目標位置。既定は reach が [0.8,0,0.15]、'
                         'pusher は XML の対象位置（9-46）')
    ap.add_argument('--offset-half', type=float, default=None,
                    help='bone_offset の探索幅（片側）。run 指定時は cfg から自動取得。'
                         f'既定 {OFFSET_HALF}（9-72）')
    ap.add_argument('--tip-ub', type=float, default=TIP_RADIUS_UB, dest='tip_ub',
                    help='先端カプセル半径の探索上限（cfg の geom_params.size.ub）。'
                         'Bug 50: 棄却は設計空間で最も有利な値で行う')
    ap.add_argument('--spread-y', type=float, default=0.0,
                    help='対象の y 方向のばらつき（Shot の cube_y_noise）。'
                         '指定すると分布の最遠点で判定する（9-46）')
    ap.add_argument('--cube-noise', type=float, default=None, dest='cube_noise',
                    help=f'対象の初期位置の一様なずれの幅。run 指定時は env_specs.cube_init_noise から。既定 {CUBE_POS_NOISE}（Bug 51）')
    ap.add_argument('--push-stroke', type=float, default=PUSH_STROKE, dest='push_stroke',
                    help=f'押しの助言に足す、箱を押し込む距離。既定 {PUSH_STROKE}（9-339）。0 で旧い倍率（短腕 2.11 倍）')
    ap.add_argument('--length-scale', type=float, default=None, dest='length_scale',
                    help='長さの定数に掛ける縮尺（run 指定時は cfg の length_scale）。既定 1（9-329、軸6）')
    ap.add_argument('--length-free', action='store_true',
                    help='リンク長も最適化対象として判定する（--run 指定時は cfg から自動判定）')
    # ⭐ 9-368: 第1層の静力学（ギア比による棄却）。run 指定時は cfg・config.yaml・launch_env.json から読む
    ap.add_argument('--payload', type=float, default=None, help='先端の荷物 [kg]（到達）。run 指定時は cfg の robot.payload_mass')
    ap.add_argument('--spring-k', type=float, default=None, dest='spring_k',
                    help='ばねで引き戻される箱の k [N/m]。run 指定時は launch_env.json の CNOID_CUBE_SPRING_K')
    ap.add_argument('--spring-axis', default=None, dest='spring_axis', choices=['x', 'y'], help='ばねの向き（既定 y）')
    ap.add_argument('--spring-target', nargs=2, type=float, default=None, dest='spring_target',
                    help='箱を押して保つ目標 (x, y)。run 指定時は reward_specs.target_x・target_y')
    ap.add_argument('--fix-base', action='store_true', dest='fix_base',
                    help='台座（根元の柱）を設計変数から外す（+fix_base=true）。長さも最適化するとき、肩の位置が決まる')
    ap.add_argument('--gear-ub', type=float, default=None, dest='gear_ub',
                    help=f'関節トルクの上限 [N·m]（ギア比の上限）。run 指定時は cfg から。--xml だけなら既定 {STATIC_GEAR_UB:g}')
    ap.add_argument('--friction', type=float, default=None, help=f'接触の摩擦。既定 {STATIC_MU}（AIST の既定。run 指定時は CNOID_FRICTION）')
    ap.add_argument('--pipe-wall', type=float, default=None, dest='pipe_wall',
                    help='薄肉パイプの肉厚 [m]（CNOID_PIPE_WALL）。指定すると質量をいまの半径から出す')
    args, _ = ap.parse_known_args()
    if args.self_check:
        return self_check()
    length_frozen = not args.length_free

    run = os.environ.get('EVAL_RESTORE_DIR', '')
    if not args.xml and not run:
        ap.error('--xml か環境変数 EVAL_RESTORE_DIR のどちらかを指定してください')

    # run 指定なら、その run の設定から XML 名とタスクを復元する
    if run:
        import yaml
        cfgd = yaml.safe_load(open(f'{run}/.hydra/config.yaml'))
        args.xml = args.xml or cfgd.get('xml_name')
        rs = cfgd.get('reward_specs') or {}
        if rs.get('use_reach'):
            args.task = 'reach'
            args.target = [rs.get('target_x', 0.8), rs.get('target_y', 0.0), rs.get('target_z', 0.15)]
        elif rs.get('use_target_reward') and _has_walls(args.xml):
            # ⭐ 9-178: 壁があって目標報酬なら **ホッケー**。
            #   Reach/Pusher は「届くか」を問うが、ホッケーは「**狙える向きに当てられるか**」を問う。
            args.task = 'hockey'
            # ⚠️⚠️ **腕が届くべきはパックであってゴールではない。**
            #   ⛔ 既定のままだとゴール (1.55, 0) への到達を要求し、
            #     **狙える向きに当てられる形態まで「届かない」と棄却してしまう**
            #     （2026-09-27 に 0.50 倍で実際に起きた）。
            #   ⭐ 9-46 の pusher と同じく、目標は XML の対象位置から取る。
            args.target = None            # 後段で cube の位置から埋める
            es = cfgd.get('env_specs') or {}
            if not args.spread_y:
                args.spread_y = float(es.get('cube_y_noise', 0.0) or 0.0)
        else:
            args.task = 'pusher'
            # 9-46: pusher 系は目標を XML の対象位置から取る（既定 [0.8,0,0.15] は
            # 実際のパック高さ 0.2125 と食い違い、非平面の水平限界を誤らせていた）。
            es = cfgd.get('env_specs') or {}
            if not args.spread_y:
                args.spread_y = float(es.get('cube_y_noise', 0.0) or 0.0)
        # ⚠️ **保存された hydra config に `robot` は入っていない**（`cfg` という名前だけ）。
        #   旧実装は `cfgd.get('robot')` を見ており**常に空＝常に凍結モード**になっていた。
        #   長さを最適化する縦型の run でも凍結として判定していた（Bug 40）。
        #   正は `design_opt/cfg/<cfg>.yml`（探索範囲の写しは c2499fa で削除済み）。
        bp, rob = {}, {}
        cfg_file = os.path.join(os.getcwd(), 'design_opt', 'cfg', f'{cfgd.get("cfg")}.yml')
        if os.path.exists(cfg_file):
            rob = (yaml.safe_load(open(cfg_file)) or {}).get('robot') or {}
            bp = rob.get('body_params') or {}
        length_frozen = not bool(bp)
        # ⭐ 9-249: 第2層の「範囲の端に張り付く」判定も、ギア比と太さの範囲を**その run の cfg から読む**（9-72 と同じ考え）。
        #   ⛔ 直書きの 20〜400 のままだと、実在の cfg（上限 150）で上限に張り付いた run を「範囲の内側」と判定していた
        global GEAR_LB, GEAR_UB, SIZE_LB, SIZE_UB, LEN_SCALE, GEAR_FIXED, SIZE_FIXED
        # ⭐ 9-329（軸6）: 縮尺・箱のずれ・太さが設計変数でない cfg を読む（どれも無ければ従来どおり）
        if args.length_scale is None and rob is not None:
            _cf = yaml.safe_load(open(cfg_file)) if os.path.exists(cfg_file) else {}
            if _cf.get('length_scale') is not None:
                args.length_scale = float(_cf['length_scale'])
        if args.cube_noise is None and (cfgd.get('env_specs') or {}).get('cube_init_noise') is not None:
            args.cube_noise = float(cfgd['env_specs']['cube_init_noise'])
        if os.path.exists(cfg_file) and 'size' not in (rob.get('geom_params') or {}) and '--tip-ub' not in sys.argv:
            args.tip_ub = 0.0            # 太さが設計変数でない（部品で決まる）なら、先端の半径は実物の値（tip_radius は max(実値, 上限)）
            print('[diagnose] 太さは設計変数でない → 先端の半径は XML の実値で判定', flush=True)
        _g = (rob.get('actuator_params') or {}).get('gear') or {}
        _s = (rob.get('geom_params') or {}).get('size') or {}
        if os.path.exists(cfg_file):
            GEAR_FIXED, SIZE_FIXED = not _g, not _s
        GEAR_LB, GEAR_UB = float(_g.get('lb', GEAR_LB)), float(_g.get('ub', GEAR_UB))
        SIZE_LB, SIZE_UB = float(_s.get('lb', SIZE_LB)), float(_s.get('ub', SIZE_UB))
        print(f'[diagnose] 探索範囲（{os.path.basename(cfg_file)}）: ギア比 {"固定（設計変数でない）" if GEAR_FIXED else f"{GEAR_LB:g}〜{GEAR_UB:g}"}'
              f'・太さ {"固定（設計変数でない）" if SIZE_FIXED else f"{SIZE_LB:g}〜{SIZE_UB:g} m"}', flush=True)
        # ⭐ 9-72: 探索幅はスクリプトに直書きせず**その run の cfg から読む**。
        #   直書きだと cfg を変えても判定器が追随せず、また食い違いが生まれる。
        if args.offset_half is None and bp.get('bone_len') is not None:
            # ⭐ 9-329（軸6）: 長さだけの設計変数。`only` の体の長さを XML から引いて箱にする
            import xml.etree.ElementTree as _ET
            _bl = bp['bone_len']
            assert not _bl.get('rel', False), 'bone_len の rel は未対応'
            _g0 = parse_arm_xml(os.path.join(ASSET_DIR, f'{args.xml}.xml'))
            _wb = _ET.parse(os.path.join(ASSET_DIR, f'{args.xml}.xml')).getroot().find('worldbody')
            _names = [b.get('name') for b in _wb.iter('body') if b.get('name') not in (None, '0', 'cube') and b.find('joint') is not None
                      and b.find('joint').get('type', 'hinge') == 'hinge']
            assert len(_names) == len(_g0['lengths']), (_names, _g0['lengths'])
            _only = _bl.get('only') or _names
            _ol = [float(l) for n, l in zip(_names, _g0['lengths']) if n in _only]
            _rest = [float(l) for n, l in zip(_names, _g0['lengths']) if n not in _only]
            assert all(min(abs(a - b) for b in _ol) > 1e-6 for a in _rest) if _ol and _rest else True, '長さで見分けられない'
            args.offset_half = ('bone_len', float(_bl['lb']), float(_bl['ub']), _ol)
            print(f'[diagnose] リンク長の探索範囲: bone_len {float(_bl["lb"]):g}〜{float(_bl["ub"]):g} m（{_only}）', flush=True)
        if args.offset_half is None:
            _off = bp.get('offset') or {}
            ub = _off.get('ub') or []
            if _off.get('rel_frac') is not None:      # ⛔ 9-283 ⑤: 縦型の cfg は幅がリンク長の倍率
                _f = [float(v) for v in _off['rel_frac']]
                args.offset_half = ('rel_frac', _f[0], _f[1], _f[2] if len(_f) > 2 else _f[0])
                print(f'[diagnose] リンク長の探索範囲: 設計長の {_f[0]:g}〜{_f[1]:g} 倍・横 ±{args.offset_half[3]:g} 倍（rel_frac）', flush=True)
            elif ub:
                args.offset_half = max(abs(float(v)) for v in ub)

    geo = parse_arm_xml(os.path.join(ASSET_DIR, f'{args.xml}.xml'))
    if args.target is None:
        # 9-46: pusher 系の既定は XML の対象位置。以前の既定 [0.8,0,0.15] は
        # 実際の対象の高さと食い違い、非平面の水平限界を誤らせていた。
        # ⚠️ **明示的に --target が渡されたら上書きしない**（渡した値を黙って捨てない）。
        if args.task in ('pusher', 'hockey') and geo.get('cube') is not None:
            _c = np.array(list(map(float, geo['cube']['pos'])), dtype=float)
            if args.task == 'hockey':
                # ⚠️⚠️ **腕が届くべきは「パックの中心」ではなく「打点」である。**
                #   打点は飛ばしたい向きの**反対側**＝パック中心より **d_strike だけ手前**。
                #   ⛔ 中心を要求すると、**実際には当てられる形態まで「届かない」と棄却する**
                #     （2026-09-27 に 0.50 倍で実際に起きた。9/9 の向きに当てられるのに棄却された）。
                #   ⭐ pusher が `near = |cpos| - half` を使うのと同じ考え方。
                _d = float(geo['cube']['half']) + tip_radius(geo, args.tip_ub)
                _r = float(np.linalg.norm(_c[:2]))
                if _r > _d:
                    _c[:2] *= (_r - _d) / _r
            args.target = list(map(float, _c))
        else:
            args.target = [0.8, 0.0, 0.15]
    if args.length_scale is not None:
        LEN_SCALE = float(args.length_scale)
        print(f'[diagnose] 長さの定数の縮尺 {LEN_SCALE:g}（9-329）', flush=True)
    f1, fatal = layer1(geo, args.task, np.array(args.target, dtype=float),
                       length_frozen, spread_y=args.spread_y, tip_ub=args.tip_ub,
                       offset_half=(OFFSET_HALF if args.offset_half is None else args.offset_half),
                       cube_noise=(CUBE_POS_NOISE if args.cube_noise is None else args.cube_noise),
                       push_stroke=args.push_stroke,
                       fix_base=bool(args.fix_base or (run and cfgd.get('fix_base', False))))   # Bug 124
    groups = [('第1層: 設計図だけで分かること（学習不要）', f1)]
    # ⭐ 2026-11-30: 個々の倍率の最大で、第1層の幾何のすべてを同時に通るかを確かめる（`joint_scale` の docstring）。
    #   長さが固定のときだけ（長さも最適化する設定は XML の長さを伸ばしても探索の範囲が変わらない）
    if ADVICE and length_frozen:
        _s0 = max(ADVICE)
        _sj, _ok0, _rem = joint_scale(os.path.join(ASSET_DIR, f'{args.xml}.xml'), args.task, args.target, _s0,
                                length_frozen=length_frozen, spread_y=args.spread_y, tip_ub=args.tip_ub,
                                offset_half=(OFFSET_HALF if args.offset_half is None else args.offset_half),
                                cube_noise=(CUBE_POS_NOISE if args.cube_noise is None else args.cube_noise),
                                push_stroke=args.push_stroke)
        _rem_txt = '\n'.join(f'        ・{r}' for r in _rem)
        if _sj is None:
            ADVICE.clear()
            f1.append(('fatal', f'個々の指摘の倍率の最大 {_s0:.2f} 倍に伸ばしても、次の指摘が残ります（伸ばした XML で確かめた）:\n{_rem_txt}\n'
                                f'      **4 倍までに、第1層の幾何をすべて同時に通る倍率はありません**。'
                                f'\n      → 腕全体を一様に伸ばすだけでは直りません。上の指摘の本文に従ってください'))
        elif _ok0:
            f1.append(('info', f'個々の指摘の倍率の最大 {_s0:.2f} 倍に伸ばした形は、第1層の幾何をすべて同時に通ります（伸ばした XML で確かめた）'))
        else:
            ADVICE.append(_sj)
            f1.append(('fatal', f'個々の指摘の倍率の最大 {_s0:.2f} 倍に伸ばしても、次の指摘が残ります（伸ばした XML で確かめた。通る倍率が区間の判定があるため）:\n{_rem_txt}\n'
                                f'      → 第1層の幾何をすべて同時に通る最小の倍率は **{_sj:.2f} 倍**です'))

    # ⭐ 9-368: 第1層の静力学（ギア比による棄却）。手で渡した値は上書きしない
    import json
    payload, spring_k, spring_axis, spring_tgt = args.payload, args.spring_k, args.spring_axis, args.spring_target
    fix_base, gear_ub, mu, pipe_wall = args.fix_base, args.gear_ub, args.friction, args.pipe_wall
    size_spec, ext_free, offset_type, pipe_rho = None, False, None, STATIC_PIPE_RHO
    s_noise = CUBE_POS_NOISE if args.cube_noise is None else args.cube_noise
    if run:
        _le_path = os.path.join(run, 'launch_env.json')
        le = json.load(open(_le_path)) if os.path.exists(_le_path) else {}
        if payload is None:
            payload = float(rob.get('payload_mass', 0.0) or 0.0)
        if spring_k is None:
            spring_k = float(le.get('CNOID_CUBE_SPRING_K') or 0.0)
        if spring_axis is None:
            spring_axis = (le.get('CNOID_CUBE_SPRING_AXIS') or 'y').strip().lower()
        if spring_tgt is None and rs.get('use_target_reward'):
            spring_tgt = [float(rs.get('target_x', 1.0)), float(rs.get('target_y', 0.0))]
        fix_base = fix_base or bool(cfgd.get('fix_base', False))
        if mu is None and le.get('CNOID_FRICTION'):
            mu = float(le['CNOID_FRICTION'])
        if pipe_wall is None:
            pipe_wall = float(le.get('CNOID_PIPE_WALL') or 0.0)
        pipe_rho = float(le.get('CNOID_PIPE_RHO') or STATIC_PIPE_RHO)
        _gp = rob.get('geom_params') or {}
        size_spec = _gp.get('size') or None
        ext_free = 'ext_start' in _gp
        offset_type = (bp.get('offset') or {}).get('type')
        if gear_ub is None:
            gear_ub = GEAR_UB
    else:
        if gear_ub is None:
            gear_ub = STATIC_GEAR_UB
            print(f'[diagnose] 静力学の上限トルクは既定の {STATIC_GEAR_UB:g} N·m（--gear-ub で変える）', flush=True)
        if not length_frozen:
            offset_type = 'xz'            # 縦型の cfg と同じ（--xml だけでは cfg が無い）
    spring = None
    if spring_k:
        if spring_tgt is None:
            ap.error('--spring-k を使うときは --spring-target X Y（箱を押して保つ目標）も指定してください')
        if geo.get('cube') is None:
            ap.error('ばねの箱を判定するには XML に cube が要ります')
        spring = dict(k=float(spring_k), axis=spring_axis or 'y', target=spring_tgt,
                      cube_pos=geo['cube']['pos'], half=geo['cube']['half'], noise=s_noise)
    chain = parse_statics_chain(os.path.join(ASSET_DIR, f'{args.xml}.xml'))
    fs, fatal_s, _ = layer1_statics(chain, args.task, args.target if args.task == 'reach' else None,
                                    length_frozen=length_frozen, fix_base=fix_base, gear_ub=float(gear_ub),
                                    gear_fixed=GEAR_FIXED, size_spec=size_spec, ext_free=ext_free, offset_type=offset_type,
                                    payload=float(payload or 0.0), spring=spring, mu=(STATIC_MU if mu is None else mu),
                                    pipe_wall=float(pipe_wall or 0.0), pipe_rho=pipe_rho)
    groups.append(('第1層（静力学）: 関節トルクの上限で、目標でタスクの荷重を支えられるか（学習不要）', fs))
    fatal = fatal or fatal_s
    # ⭐ 2026-11-30: 倍率の助言を出したら、その倍率に伸ばした形へ静力学を掛け直す（`statics_after_scale` の docstring）
    incompatible = False
    if ADVICE:
        _sf, _sfat, _sinfo = statics_after_scale(
            os.path.join(ASSET_DIR, f'{args.xml}.xml'), max(ADVICE), args.task, args.target if args.task == 'reach' else None,
            length_frozen=length_frozen, fix_base=fix_base, gear_ub=float(gear_ub),
            gear_fixed=GEAR_FIXED, size_spec=size_spec, ext_free=ext_free, offset_type=offset_type,
            payload=float(payload or 0.0), spring=spring, mu=(STATIC_MU if mu is None else mu),
            pipe_wall=float(pipe_wall or 0.0), pipe_rho=pipe_rho)
        _finding, incompatible = scaled_statics_findings(max(ADVICE), _sf, _sfat, _sinfo)
        fs.append(_finding)

    if run:
        groups += _run_layers23(run, args.task, geo, args.target)

    report(f'{args.xml} / タスク={args.task}', groups)
    print()
    if fatal:
        print('  → 総合判定: **この形ではタスクを達成できません。** 上の指摘に沿って形を直してください。')
        if incompatible:
            print('  　　ただし**届かせる倍率に伸ばすと荷重を支えられないので、腕全体を伸ばすだけでは直りません**（静力学の最後の所見）。')
    else:
        print('  → 総合判定: **設計図の形には**幾何的な障害はありません。')
        # ⭐ 9-216: 第2層が「学習後の形では横から打てない」と報告していたら添える。
        #   判定自体は変えない（第2層の乱択は断定の権限を持たない。下の第3層と同じ扱い）。
        if any('構えが見つかりません' in m for _t, fs in groups for _k, m in fs):
            print('  　　ただし**第2層は、学習後の形ではパックを横から打てない可能性を報告しています**。'
                  '第2層の記述を確認してください。')
        # 第3層が未達を報告しているのに総合判定が「障害なし」だけだと矛盾して見える。
        # 判定を出す権限は第1層のみ（5.5.1「確率的な層は断定してはならない」）なので
        # 判定自体は変えず、**第3層の報告があることだけを添える**（2026-09-02）。
        if _has_unreached(groups):
            print('  　　ただし**第3層は、実際に動かした結果が未達であると報告しています**。')
            print('  　　幾何が通っていても学習や制御の側で解けていない場合があります。'
                  '第3層の記述を確認してください。')
        else:
            print('  　　学習を実行して性能を確かめてください。')
    print()
    # Bug 21: Choreonoid 経由（--python）だとレポート出力後もプロセスが終了せず、
    # 呼び出し側の timeout に当たるまで居座る。診断本体は数秒で終わっているので、
    # ここで明示的に落とす。`extract_gear.py` と同じ扱い。
    sys.stdout.flush()
    if run:
        os._exit(0)


def learned_strike_poses(env, n=200000, dz=0.10, dh=0.40, floor=0.02, wall_y=0.45, seed=0):
    """⭐⭐ 9-216: **学習後の形で**、パックの脇・同じ高さに先端を置けるかを env 自身の FK で数える。

    ⛔ 第1層は設計図（XML）の形を平面チェーンで判定する。学習でリンクは伸び、しかも
      **鉛直から 28〜128° 傾いて付く**（オフセットが xz の 2 成分）ので、平面チェーンの
      「リンクは関節の真上へまっすぐ」という仮定が崩れる（9-215・9-216）。
    ⭐ ここでは**シミュレータと初期姿勢の探索が使う FK**（`_fk_points_batch`）をそのまま使う。
      `probe_max_shot.py`（9-214）の構え探しの幾何部分と同じ条件。
    ⚠️ 乱択なので「0 個」は存在しないことの証明ではない。**呼び出し側は fatal にしない。**

    返り値: dict（条件ごとの通過数）。腕の FK が取れなければ None。
    """
    try:
        xml = getattr(env, 'cur_xml_str', None) or env.init_xml_str
        chain = env._parse_arm_chain(xml)
        iq = np.asarray(env.init_qpos, dtype=float)
        nj = len(chain)
        cube = np.array([0.55 + iq[nj], iq[nj + 1], 0.2125])
        gap = env._get_cube_half_size() + env._get_max_arm_radius() + 0.01 * LEN_SCALE
    except Exception:
        return None
    rng = np.random.default_rng(seed)
    lim = np.radians([180] + [90] * (nj - 1))
    A = rng.uniform(-lim, lim, size=(n, nj))
    P, Q = env._fk_points_batch(chain, A)
    tip = Q[:, -1, :]
    hd = np.linalg.norm(tip[:, :2] - cube[:2], axis=1)
    c_h = np.abs(tip[:, 2] - cube[2]) < dz
    c_d = (hd > gap) & (hd < gap + dh)
    c_f = np.minimum(P[:, :, 2], Q[:, :, 2]).min(1) >= floor
    c_w = np.abs(np.concatenate([P[:, :, 1], Q[:, :, 1]], 1)).max(1) <= wall_y
    return dict(n=n, height=int(c_h.sum()), dist=int(c_d.sum()), both=int((c_h & c_d).sum()),
                floor=int((c_h & c_d & c_f).sum()), final=int((c_h & c_d & c_f & c_w).sum()),
                dz=dz, dh=dh)


def _run_layers23(run, task, geo=None, target=None):
    """Choreonoid 上でのみ動く第2・3層。import 時点で Choreonoid が要るため関数内で読み込む。

    target: 第3層が到達の距離を測る目標（main が reward_specs から決めた値）。
    """
    # ⭐ 9-249: 学習時の物理の環境変数を run のフォルダから読む（record_arm_trace.py と同じ。9-236）。
    #   ⛔ 読まずに回すと、実在の物理で学習した方策を別の物理で動かし、関節の使用率が 40/33/12 % → 67/68/16 % に変わった。
    #   ⚠️ env モジュールは import 時に環境変数を読むので、下の import より前に置く。手で渡した値は上書きしない
    import json
    _le = os.path.join(run, 'launch_env.json')
    if 'khrylib.rl.envs.common.mujoco_env_choreonoid' in sys.modules:
        print('[diagnose] ⛔ env モジュールが先に読み込まれており、学習時の環境を反映できません', flush=True)
    if os.path.exists(_le):
        _env = json.load(open(_le))
        for _k, _v in _env.items():
            if _k not in os.environ:
                os.environ[_k] = _v
            elif os.environ[_k] != _v:
                print(f'[diagnose] ⚠️ {_k}: 学習時 {_v} ／ 診断 {os.environ[_k]}（手で渡した値を使う）', flush=True)
        print(f'[diagnose] ⭐ 学習時の環境で第2・3層を回す: {_env}', flush=True)
    else:
        print('[diagnose] ⚠️ launch_env.json が無い（9-236 より前の run）。物理の環境変数は手で渡したものだけ', flush=True)
    import yaml
    import torch
    from omegaconf import OmegaConf
    from design_opt.utils.config import Config, replay_robot_param_scale
    from design_opt.agents.genesis_agent import BodyGenAgent, tensorfy
    from design_opt.utils.tools import set_global_seed

    F = OmegaConf.create(yaml.safe_load(open(f'{run}/.hydra/config.yaml')))
    d = OmegaConf.to_container(F, resolve=True)
    d.pop('restore_dir', None)
    cfg = Config(OmegaConf.create(d), os.getcwd(), run)
    cfg.restore_dir = run
    replay_robot_param_scale(cfg, run)   # 9-283: Bug 74 の修正前の run は学習時の値で
    cfg.control_prior = False   # Bug 10: 再評価時に転用フィルタが残ると重みが読まれない
    cfg.morph_prior = False
    torch.set_default_dtype(torch.float64)
    set_global_seed(cfg.seed)

    # EVAL_CHECKPOINT: 既定 'best'。指摘13（学習中に使用率を追う）の検証で、
    # 完走済み run の中間チェックポイントを机上で辿るために追加（9-95）。
    ag = BodyGenAgent(cfg=cfg, dtype=torch.float64, device=torch.device('cpu'),
                      seed=cfg.seed, num_threads=1, training=False,
                      checkpoint=(lambda v: int(v) if v.isdigit() else v)(
                          os.environ.get('EVAL_CHECKPOINT', 'best')))
    env = ag.env
    st = env.reset()
    for _ in range(cfg.skel_transform_nsteps + 2):
        if env.stage == 'execution':
            break
        sv = tensorfy([st])
        if ag.obs_norm is not None:
            sv = ag.normalize_observation(sv)
        with torch.no_grad():
            a = ag.policy_net.select_action(sv, mean_action=True).numpy().astype(np.float64)
        st, _, _, _, _ = env.step(a)

    f2 = layer2(env.robot.bodies, task)
    if task == 'hockey':
        cnt = learned_strike_poses(env)
        if cnt is None:
            f2.append(('warn', '学習後の形で打てる構えを数えられませんでした（腕の FK が取れない）'))
        else:
            line = (f'乱択 {cnt["n"]} 姿勢のうち: 先端がパックの高さ（±{cnt["dz"]:.2f} m） {cnt["height"]} / '
                    f'パックの脇 {cnt["dist"]} / 両方 {cnt["both"]} / '
                    f'**＋全リンクが床より上 {cnt["floor"]}** / ＋壁の内側 {cnt["final"]}')
            if cnt['final'] == 0:
                f2.append(('warn',
                    f'⭐⭐ **学習後の形では、パックの脇・同じ高さに先端を置ける構えが見つかりません。**\n'
                    f'      {line}\n'
                    f'      → **この形はパックを横から打てない可能性が高い**（9-214 の全力打撃でも構えが作れなかった型）。\n'
                    f'      　⚠️ 乱択なので断定はしません。第1層（設計図の形）の判定とは別物です'))
            else:
                f2.append(('ok', f'学習後の形でも、パックの脇・同じ高さに先端を置けます（{line}）'))

    # 行動トレース
    trace, xs, dists = {}, [], []
    n_j = len((geo or {}).get('axes') or [])   # 腕の関節数（qpos の先頭がこの順に並ぶ）
    qhist = []
    # ⭐ 9-249: 目標は main が reward_specs から決めた値（⛔ 以前は env_specs を読み、常に既定 (0.8, 0, 0.15) だった。9-215）
    target = np.array(target if target is not None else [0.8, 0.0, 0.15], dtype=float)
    print(f'[diagnose] 第3層の到達の目標: {target.tolist()}', flush=True)
    for _ in range(1100):
        sv = tensorfy([st])
        if ag.obs_norm is not None:
            sv = ag.normalize_observation(sv)
        with torch.no_grad():
            a = ag.policy_net.select_action(sv, mean_action=True).numpy().astype(np.float64)
        # ⭐ 9-249: 打ち切り（1000 step）でも終える。学習と同じ終わり方（Bug 63 と同じ型の残り）
        st, _, term, trunc, _ = env.step(a)
        done = term or trunc
        try:                         # 関節角の履歴（第3層の使用率判定に使う）
            qhist.append(np.array(env.data.qpos[:n_j], dtype=float))
        except Exception:
            pass
        if task == 'pusher':
            xs.append(float(env.get_body_com('cube')[0]))
        else:
            b = env.robot.bodies[-1]
            p = np.array(env._body_xpos.get(b.name, np.zeros(3)))
            R = np.array(env._body_xmat.get(b.name, np.eye(3)))
            dists.append(float(np.linalg.norm(p + R @ np.asarray(b.bone_offset, float) - target)))
        if done:
            break
    print(f'[diagnose] 第3層の行動: {len(xs) or len(dists)} step（打ち切り {cfg.done_condition.get("max_nsteps", 1000)}）', flush=True)
    if xs:
        # ⛔ 9-283: 以前は 0.01 s で割り、4 倍の速さを出していた（1 step は timestep 0.01 × frame_skip 4 ＝ env.dt 0.04 s）。
        #   tripo_pjp_long_phys の 2.55〜2.81 m/s が 10.2〜11.2 m/s と出て、「一撃で吹き飛ばす」に化けていた
        v = [abs(xs[i+1]-xs[i]) / env.dt for i in range(len(xs)-1)]
        print(f'[diagnose] 第3層の速さは 1 step {env.dt:g} s で計算', flush=True)
        trace['cube_x'] = xs
        trace['peak_v'] = max(v) if v else 0.0
        trace['move_start'] = next((i for i, d in enumerate(v) if d > 0.05 * LEN_SCALE), None)
    if dists:
        trace['dist'] = dists
        trace['conv_step'] = next((i for i, d in enumerate(dists) if d < 0.01 * LEN_SCALE), None)
    if qhist:
        Q = np.array(qhist)
        span = Q.max(axis=0) - Q.min(axis=0)          # 実際に振れた幅 [rad]
        lim = []
        for r in (geo or {}).get('ranges') or []:
            # XML の range は度。指定が無ければ ±180° とみなす
            lim.append(np.deg2rad(r[1] - r[0]) if r else 2 * np.pi)
        lim = np.array(lim[:len(span)]) if lim else np.full(len(span), 2 * np.pi)
        trace['joint_use'] = [float(min(1.0, s_ / l)) for s_, l in zip(span, lim) if l > 0]
    f3 = layer3(trace, task)
    return [('第2層: 学習が選んだ設計から分かること', f2),
            ('第3層: 実際の動きから分かること', f3)]


if __name__ == '__main__':
    main()
