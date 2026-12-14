#!/usr/bin/env python3
"""
mesh_to_params.py: 分割済み GLB メッシュ → topology.json パラメータ抽出

Blender 等で手動分割したリンク GLB から、各リンクの
  - 長さ (bone_offset)
  - 半径 (geom.size、カプセル近似)
を OBB (Oriented Bounding Box) で計算し topology.json として出力する。

使い方:
  # 2関節アーム（上腕・前腕の2パーツ）
  python3 scripts/mesh_to_params.py \\
    --parts upper_arm.glb forearm.glb \\
    --names upper_arm forearm \\
    --output data/my_robot/my_topology.json

  # スケール指定（mm → m など）
  python3 scripts/mesh_to_params.py \\
    --parts link1.glb link2.glb \\
    --scale 0.001 \\
    --output data/my_robot/my_topology.json

  # 関節可動域・アクチュエータゲインを個別指定
  python3 scripts/mesh_to_params.py \\
    --parts upper_arm.glb forearm.glb \\
    --ranges '-60 60' '-90 90' \\
    --gears 150 100 \\
    --output data/my_robot/my_topology.json

引数:
  --parts     GLBファイルパスのリスト（根元→先端の順）
  --names     各リンクの名前（デフォルト: link0, link1, ...）
  --output    出力 topology.json のパス
  --scale     長さの単位変換係数（デフォルト: 1.0、mm→m なら 0.001）
  --real-length NAME=M  リンク NAME の実寸 [m]（予備審査 Q115、2026-12-14）。そのリンクの関節間の長さ
              （メッシュの単位）との比を全体の倍率にする。骨格の比は絵のまま。--scale とは同時に使えない
  --ranges    各関節の可動域 [deg]（デフォルト: -90 90）
  --gears     各関節のアクチュエータゲイン（デフォルト: 100）
  --validate  出力 JSON から topology_to_xml.py で XML を生成し検証

出力 topology.json のスキーマは topology_to_xml.py / dynamic_body_updater.py
と共通。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh


# ---------- OBB からリンクパラメータを抽出 ----------

def load_mesh(path: str) -> trimesh.Trimesh:
    scene_or_mesh = trimesh.load(path, force='mesh')
    if isinstance(scene_or_mesh, trimesh.Scene):
        meshes = list(scene_or_mesh.geometry.values())
        if not meshes:
            raise ValueError(f"{path}: geometry が空です")
        mesh = trimesh.util.concatenate(meshes)
    else:
        mesh = scene_or_mesh
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{path}: Trimesh に変換できません（type={type(mesh)}）")
    return mesh


def obb_params(mesh: trimesh.Trimesh, scale: float) -> dict:
    """
    OBB から以下を抽出して返す。
      length  : 最長辺の長さ [m]（bone_offset の大きさになる）
      radius  : 短辺2辺の平均半径 [m]（カプセル近似）
      obb_axes: OBB の軸ベクトル3本（列ベクトル、長い順）
      center  : OBB 中心 [m]
    """
    obb = mesh.bounding_box_oriented
    extents = np.array(obb.primitive.extents)     # [ex, ey, ez] 各辺の長さ
    transform = np.array(obb.primitive.transform)  # 4x4、回転部分が軸方向

    # スケール適用
    extents = extents * scale

    # 長い順にソート
    order = np.argsort(extents)[::-1]  # 長い→短い
    extents_sorted = extents[order]

    # 軸ベクトル（transform の回転部分の列 = OBB の辺方向）
    rot = transform[:3, :3]
    axes = [rot[:, order[i]] for i in range(3)]  # 長い順

    length = float(extents_sorted[0])
    # カプセル半径 = 短辺2本の平均 / 2
    radius = float((extents_sorted[1] + extents_sorted[2]) / 4.0)

    center = np.array(obb.primitive.transform[:3, 3]) * scale

    return dict(length=length, radius=radius,
                obb_axes=axes, center=center,
                extents=extents_sorted.tolist())


def bone_axis(names: list, i: int, frame_origins: dict,
              mesh: trimesh.Trimesh) -> np.ndarray:
    """リンク i のボーン方向（未スケール）。取れなければ None。

    中間リンクは「次の関節まで」、先端リンクは「自分の関節から最遠点まで」。
    どちらも M3（glb_to_links）が長さを出すときに使っているのと同じ定義で、
    bone_offset の向きと一致する。

    ⚠️ **座標系**: `frame_origins` は GLB の全体系だが、分割済みメッシュは
    **リンク局所系（自分の関節が原点）**である。中間リンクは全体系どうしの
    **差**なので向きとして正しいが、先端リンクは局所系の**原点**から測る。
    混ぜると先端の軸が 20〜70° ずれる（実際に一度やった）。
    """
    if names[i] not in frame_origins:
        return None
    if i + 1 < len(names) and names[i + 1] in frame_origins:
        d = (np.asarray(frame_origins[names[i + 1]], dtype=float)
             - np.asarray(frame_origins[names[i]], dtype=float))
    else:
        V = np.asarray(mesh.vertices, dtype=float)
        d = V[np.linalg.norm(V, axis=1).argmax()]
    n = np.linalg.norm(d)
    return d / n if n > 1e-9 else None


def perp_radius(mesh: trimesh.Trimesh, axis: np.ndarray, scale: float) -> float:
    """ボーン軸に**垂直**な断面からカプセル半径を出す [m]。

    ⚠️ なぜ OBB の短辺 2 本を使わないか（9-69）:
    短辺 2 本は「OBB の最長辺」に垂直な断面であって、**ボーン軸に垂直とは限らない**。
    先端が太い形状では OBB が斜めに組み替わり、最長辺がボーン軸から外れる。
    実測では先端リンク 5 例すべてで 24.7〜74.1° ずれており、太さが最大 2.86 倍変わった。
    カプセルはボーン軸に沿って置かれるので、**垂直な断面が定義上の正しい量**である。
    """
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v = np.cross(u, a); v /= np.linalg.norm(v)
    w = np.cross(u, v)
    V = np.asarray(mesh.vertices, dtype=float)
    ev, ew = V @ v, V @ w
    return float(((ev.max() - ev.min()) + (ew.max() - ew.min())) / 4.0 * scale)


def capsule_overhang(mesh: trimesh.Trimesh, axis: np.ndarray,
                     length: float, radius: float, scale: float) -> float:
    """カプセル（原点からボーン軸へ length、半径 radius）から**はみ出した頂点の割合** [%]。

    **抽出したパラメータが元の形をどれだけ表現できているか**の指標。
    「正しい太さは何 m か」は真値が一意に決まらないが（柄とも先端とも言える）、
    **覆えているか**なら一意に決まる（9-75）。

    ⚠️ **閾値は置かない。** 較正していない閾値は検出器にならない（9-69 で実証）。
    **値を必ず出力に入れて、人が見て判断する。**
    ⚠️ 分割済みメッシュは**自分の関節が原点**の局所座標である（Bug 40）。
    """
    V = np.asarray(mesh.vertices, dtype=float) * scale
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    t = np.clip(V @ u, 0.0, length)
    d = np.linalg.norm(V - np.outer(t, u), axis=1)
    return float((d > radius).mean() * 100.0)


def bone_offset_from_obb(params: dict) -> list:
    """
    OBB の最長軸をタスク座標 X 軸にマッピングして bone_offset を返す。
    骨格の「長さ方向」を常に +x にそろえる。

    Note: メッシュが斜めに置かれていても OBB で吸収される。
    ただし最長辺が「長さ方向」になるよう、GLB 作成時にリンクを
    X/Y/Z いずれかの軸に沿わせておくことを推奨。
    """
    length = params['length']
    # 最長辺 ÷ 次辺の比。⚠️ **これは破綻の検出器ではない**（9-69）。
    # 合成メッシュで測ると、比は破綻の直前まで下がり続け、OBB が斜めへ
    # 組み替わった瞬間に跳ね上がる。**同じ比 1.36 が正常と破綻の両方で出る**ので、
    # 閾値をどこに置いても分離できない。実物 5 例でも台座 4 本に出るだけで、
    # 4 本とも正しく通っている（＝偽陽性）。
    # 検出は perp_radius 側で「そもそも OBB 軸を使わない」ことで解いた。
    # ここは「昔こう判定していた」を残すための情報表示に降格する。
    extents = params['extents']
    if extents[0] < extents[1] * 1.5:
        import sys
        print(f"  （参考: 最長辺 {extents[0]:.3f} m と次辺 {extents[1]:.3f} m が近い。"
              f"⚠️ 比は破綻の指標にならない = 9-69。判定には使っていない）", file=sys.stderr)
    return [round(length, 4), 0.0, 0.0]


# ---------- 関節軸（9-131） ----------
# ⛔ **かつてここは 1 行の決め打ちだった**（9-124 の弱点①）:
#     axis = [0,0,1] if (not vertical or i == 0) else [0,1,0]
# **平面アーム（全ヨー）か お辞儀アーム（根元ヨー・以降ピッチ）の 2 択しか作れず**、
# ⚠️ **スケッチから形態を起こすと謳いながら、関節軸だけは人が決めていた。**
# ⭐ `--axes` で明示できるようにした。表記は `scripts/search_joint_axes.py` と同一なので、
#   ⭐⭐ **枝刈りが出した配置をそのまま貼れる**（search → mesh_to_params が繋がる）。

AXIS_VEC = {'x': [1.0, 0.0, 0.0], 'y': [0.0, 1.0, 0.0], 'z': [0.0, 0.0, 1.0]}


def parse_axes(spec: str, n: int) -> list:
    """'z-y-y' / 'z,y,y' / 'zyy' → ['z','y','y']。n 個でなければ ValueError。"""
    t = spec.replace(',', '-').replace(' ', '-')
    items = [c for c in t.split('-') if c] if '-' in t else list(t)
    items = [c.strip().lower() for c in items]
    bad = [c for c in items if c not in AXIS_VEC]
    if bad:
        raise ValueError(f"軸は x/y/z のみ。不正: {bad}")
    if len(items) != n:
        raise ValueError(f"--axes の数 ({len(items)}) が関節数 ({n}) と一致しません: {items}")
    return items


# ---------- topology.json 組み立て ----------

def build_topology(parts: list, names: list, scale: float,
                   ranges: list, gears: list,
                   output_path: str, link_lengths: dict = None,
                   vertical: bool = False, frame_origins: dict = None,
                   axes: list = None, scale_note: dict = None) -> dict:
    """
    parts  : [(path, mesh), ...]  根元→先端順
    names  : [str, ...]
    ranges : [[lo, hi], ...]  各関節の可動域 [deg]
    gears  : [float, ...]
    link_lengths : {リンク名: 関節間距離 [m]}。glb_to_links が出す joints.json 由来。
        与えられたリンクは bone_offset をこの値にする（Bug 27 の是正）。
        OBB 主軸長は分割境界にあるマーカー球の半分ずつを含むため 18〜20 % 過大になる。
        先端リンクは「最後の関節からの最遠点距離」を使う
        （リンクが短い B1 では OBB が +52.6 % 過大だった）。
    axes : ['z', 'y', ...] 各関節の回転軸（9-131）。省略すると従来の決め打ち
        （水平型＝全 Z／縦型＝根元 Z・以降 Y）。⭐ **可動域は従来どおり扱う**ので、
        `--axes z-y-y --vertical` は `--vertical` 単体と完全に同じ出力になる。
    frame_origins : {リンク名: 関節座標}。同じく joints.json 由来。
        与えられるとカプセル半径を**ボーン軸に垂直な断面**から取る（9-69 の是正）。
        省略すると OBB の短辺 2 本にフォールバックする（軸が入れ替わると誤る）。
    """
    link_lengths  = link_lengths or {}
    frame_origins = frame_origins or {}
    bodies = []
    for i, (path, mesh) in enumerate(parts):
        params = obb_params(mesh, scale)
        boff   = bone_offset_from_obb(params)
        axis   = bone_axis(names, i, frame_origins, mesh)
        if axis is None:
            radius, r_src = round(params['radius'], 4), 'OBB 短辺（⚠️ 軸未検証）'
        else:
            radius, r_src = round(perp_radius(mesh, axis, scale), 4), '関節軸に垂直な断面'
        if names[i] in link_lengths:
            true_len = round(link_lengths[names[i]] * scale, 4)
            print(f"  [{names[i]}] bone_offset を関節間距離で置換: "
                  f"{boff[0]:.4f} → {true_len:.4f} m "
                  f"（OBB は {(boff[0]/true_len-1)*100:+.1f} % 過大。Bug 27）")
            boff = [true_len, 0.0, 0.0]

        # 抽出したカプセルが元の形をどれだけ覆えているか（9-75）。
        # ⚠️ 判定はしない。値を出して人に見せる。
        over = (capsule_overhang(mesh, axis, boff[0], radius, scale)
                if axis is not None else None)

        # 縦型モード（2026-09-02）: ボーンを +Z に立て、根元をヨー・以降をピッチにする。
        # 従来は軸を (0,0,1) 決め打ち・ボーンを +X 固定にしていたため、
        # **入力メッシュが縦型でも必ず水平面内の平面アームになっていた**。
        # 構造は tripo_arm_v3（第4章 4.3.5）と同じ。
        if vertical:
            boff = [0.0, 0.0, boff[0]]
        parent = 'root' if i == 0 else names[i - 1]

        lo, hi = ranges[i]
        gear   = gears[i]

        # ⭐ 9-131: 軸は指定があればそれ、無ければ従来の決め打ち
        if axes:
            ax_vec  = list(AXIS_VEC[axes[i]])
            ax_note = f"{axes[i].upper()}軸回転（--axes で指定）"
        else:
            ax_vec  = ([0.0, 0.0, 1.0] if (not vertical or i == 0) else [0.0, 1.0, 0.0])
            ax_note = (("根元ヨー（鉛直軸）" if i == 0 else "ピッチ（水平軸）") if vertical
                       else "Z軸回転（水平 XY 面プッシャータスク用）")

        print(f"  [{names[i]}]")
        print(f"    OBB extents (scaled): {[f'{e:.4f}' for e in params['extents']]} m")
        print(f"    bone_offset: {boff}")
        print(f"    capsule radius: {radius:.4f} m  ← {r_src}")
        if axis is not None:
            ang = np.degrees(np.arccos(min(1.0, abs(float(
                axis @ np.asarray(params['obb_axes'][0]))))))
            print(f"      （OBB 短辺なら {params['radius']:.4f} m。"
                  f"OBB 最長辺とボーン軸のずれ {ang:.1f}°）")
        if over is not None:
            print(f"    カプセル被覆: **はみ出し {over:.1f} %**"
                  f"  ← ⚠️ 判定はしない。値を見て人が判断する（9-75）")
        print(f"    joint axis: {ax_vec}  ← {ax_note}")
        print(f"    joint range: [{lo}, {hi}] deg  gear: {gear}")

        bodies.append({
            "name": names[i],
            "parent": parent,
            "joint": {
                "type": "hinge",
                "axis": ax_vec,
                "range": ([-180.0, 180.0] if (vertical and i == 0) else [float(lo), float(hi)]),
                "note": ax_note + f"。元メッシュ: {Path(path).name}"
            },
            "bone_offset": boff,
            "geom": {
                "type": "capsule",
                "size": radius,
                "ext_start": 0.0,
                "source_mesh": str(path),
                # カプセルが元メッシュを覆えていない頂点の割合 [%]（9-75）。
                # ⚠️ 診断用の記録であって、下流は読まない。閾値も置いていない。
                "overhang_pct": (round(over, 1) if over is not None else None),
            },
            "actuator": {"gear": float(gear)},
        })

    topo = {
        "description": ((f"{len(parts)}-joint serial arm (from mesh, "
                         f"axes={'-'.join(axes)})") if axes else
                        (f"{len(parts)}-joint vertical serial arm (from mesh, "
                         f"root yaw + pitch chain)" if vertical
                         else f"{len(parts)}-joint serial arm (from mesh)")),
        "bodies": bodies,
        # ⭐ 全体の倍率の出どころ（--real-length のとき。下流は読まない記録、2026-12-14）
        **({"length_scale": scale_note} if scale_note else {}),
        # 縦型では台座リンク自体が高さを持つので、ルートは接地面近くへ置く
        # （tripo_arm_v3 と同じ 0.02 m）。水平型は従来どおり topology_to_xml の既定 0.15 m。
        **({"root": {"fixed_base": True, "pos": [0.0, 0.0, 0.02]}} if vertical else {}),
        # ⚠️ かつて "stackelberg_param_bounds" に探索範囲を書き出していたが、
        # **読むコードが存在せず、抽出値がその範囲を外れていた**（9-75）。
        # 探索範囲の正は **design_opt/cfg/*.yml**（body_params / geom_params /
        # actuator_params）であり、ここに写しを持つと必ず片方が腐る（CLAUDE.md §4-2）。
        # 2026-09-11 に削除し、行き先だけを残す。
        "_param_bounds_note": (
            "探索範囲はこのファイルでは決まらない。正は design_opt/cfg/<cfg名>.yml の "
            "body_params / geom_params / actuator_params。"
            "⚠️ 2026-09-11 より前に作られた topology.json には "
            "stackelberg_param_bounds という写しが入っているが、"
            "読むコードは無く値も実態と食い違う（9-75）。参照しないこと。"
        ),
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(topo, f, indent=2, ensure_ascii=False)
    print(f"\n[mesh_to_params] → {out}")
    return topo


# ---------- CLI ----------

def parse_range(s: str) -> list:
    parts = s.strip().split()
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"range は '下限 上限' の形式で指定してください: {s!r}")
    return [float(parts[0]), float(parts[1])]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--parts',    nargs='+', required=True,
                        help='GLB ファイルパス（根元→先端の順）')
    parser.add_argument('--names',    nargs='+', default=None,
                        help='各リンクの名前（デフォルト: link0, link1, ...）')
    parser.add_argument('--output',   required=True,
                        help='出力 topology.json のパス')
    parser.add_argument('--vertical', action='store_true',
                        help='縦型で出力する（根元ヨー + 以降ピッチ、ボーンは +Z）。'
                             '省略すると従来どおり水平面内の平面アーム（全関節ヨー・ボーン +X）。'
                             '⚠️ 台座が可動リンクになるので FIXED_BASE は 0 にすること')
    parser.add_argument('--axes', default=None,
                        help='各関節の回転軸を明示する e.g. z-y-y（zyy / z,y,z も可）。'
                             '⭐ 表記は scripts/search_joint_axes.py と同じなので、'
                             '枝刈りが出した配置をそのまま渡せる（9-131）。'
                             '省略すると従来の決め打ち（水平型＝全 Z／縦型＝根元 Z・以降 Y）')
    parser.add_argument('--joints-json', default=None,
                        help='glb_to_links が出す joints.json。関節間距離で bone_offset を'
                             '置き換える（Bug 27 の是正）。省略すると OBB 主軸長を使う')
    parser.add_argument('--scale',    type=float, default=1.0,
                        help='長さの単位変換係数（mm→m なら 0.001）')
    parser.add_argument('--real-length', default=None, metavar='NAME=M',
                        help='リンク NAME の実寸 [m]。関節間の長さ（メッシュの単位）との比を全体の倍率にする'
                             '（骨格の比は絵のまま、予備審査 Q115）。--scale とは同時に使えない')
    parser.add_argument('--ranges',   nargs='+', default=None, type=parse_range,
                        help="各関節の可動域 e.g. '-60 60' '-90 90'")
    parser.add_argument('--gears',    nargs='+', type=float, default=None,
                        help='各関節のアクチュエータゲイン（デフォルト: 100）')
    parser.add_argument('--validate', action='store_true',
                        help='生成した JSON から XML を生成して MuJoCo で検証')
    args = parser.parse_args()

    n = len(args.parts)
    names  = args.names  or [f'link{i}' for i in range(n)]
    ranges = args.ranges or [[-90.0, 90.0]] * n
    gears  = args.gears  or [100.0] * n

    if len(names) != n:
        parser.error(f'--names の数 ({len(names)}) が --parts の数 ({n}) と一致しません')
    if len(ranges) != n:
        parser.error(f'--ranges の数 ({len(ranges)}) が --parts の数 ({n}) と一致しません')
    if len(gears) != n:
        parser.error(f'--gears の数 ({len(gears)}) が --parts の数 ({n}) と一致しません')
    axes = None
    if args.axes:
        try:
            axes = parse_axes(args.axes, n)
        except ValueError as e:
            parser.error(str(e))

    print(f"[mesh_to_params] {n} パーツを読み込み中...")
    parts = []
    for path in args.parts:
        print(f"  読み込み: {path}")
        mesh = load_mesh(path)
        print(f"    頂点数={len(mesh.vertices)}  面数={len(mesh.faces)}")
        parts.append((path, mesh))

    print(f"\n[mesh_to_params] OBB からパラメータを抽出中（scale={args.scale}{'、下の --real-length で決め直す' if args.real_length else ''}）...")
    link_lengths, frame_origins = {}, {}
    if args.joints_json:
        import json
        _j = json.load(open(args.joints_json))
        link_lengths  = _j.get('link_lengths', {})
        frame_origins = _j.get('frame_origins', {})
        print(f"[mesh_to_params] 関節間距離を読み込み: {args.joints_json}")
        print("[mesh_to_params] カプセル半径はボーン軸に垂直な断面から取る（9-69）")
    else:
        print("[mesh_to_params] ⚠️ --joints-json 未指定。bone_offset に OBB 主軸長を使う"
              "（マーカー球のぶん 18〜20 % 過大になる。Bug 27）。"
              "カプセル半径も OBB 短辺にフォールバックする（9-69）")
    if args.vertical:
        print("[mesh_to_params] 縦型モード: 根元ヨー + 以降ピッチ、ボーンは +Z")
    if axes:
        print(f"[mesh_to_params] ⭐ 関節軸を明示: {'-'.join(axes)}（9-131）")
    scale, scale_note = args.scale, None
    if args.real_length:
        # ⭐ 予備審査 Q115（2026-12-14）: 利用者がリンク 1 本の実寸を与え、全体の倍率をそこから決める。
        #   骨格（長さの比）は絵が決めるので、1 本で倍率が 1 つに決まる。箱の重さ・目標・時間はロボットとは別に入れる（12-12 の決定）
        if args.scale != 1.0:
            parser.error('--real-length と --scale は同時に使えない（倍率が 2 つになる）')
        try:
            rl_name, rl_val = args.real_length.split('=')
            rl_name, rl_val = rl_name.strip(), float(rl_val)
        except ValueError:
            parser.error(f'--real-length は NAME=長さ[m] の形で: {args.real_length!r}')
        if rl_name not in names:
            parser.error(f'--real-length のリンク {rl_name!r} が --names {names} に無い')
        if not rl_val > 0:
            parser.error(f'--real-length の長さは正の数 [m]: {rl_val}')
        if rl_name in link_lengths:
            raw, raw_src = float(link_lengths[rl_name]), 'joints.json の関節間距離'
        else:
            raw = float(bone_offset_from_obb(obb_params(parts[names.index(rl_name)][1], 1.0))[0])
            raw_src = 'OBB 主軸長（⚠️ joints.json が無い。マーカー球のぶん 18〜20 % 過大、Bug 27）'
        scale = rl_val / raw
        scale_note = {'source': 'real_length', 'link': rl_name, 'real_m': rl_val,
                      'raw_length': round(raw, 6), 'raw_source': raw_src, 'scale': round(scale, 6)}
        print(f'[mesh_to_params] ⭐ 実寸の指定（--real-length、予備審査 Q115）: リンク {rl_name} の長さ '
              f'{raw:.4f}（メッシュの単位、{raw_src}）→ {rl_val:.4f} m。全体の倍率 {scale:.4f}（骨格の比は絵のまま）')
    topo = build_topology(parts, names, scale, ranges, gears, args.output,
                          link_lengths=link_lengths, vertical=args.vertical,
                          frame_origins=frame_origins, axes=axes, scale_note=scale_note)

    if args.validate:
        print("\n[mesh_to_params] --validate: MuJoCo XML を生成して検証中...")
        import subprocess, tempfile, os
        with tempfile.NamedTemporaryFile(suffix='.xml', delete=False) as tf:
            xml_path = tf.name
        try:
            result = subprocess.run(
                [sys.executable, 'scripts/topology_to_xml.py',
                 '--topology', args.output,
                 '--output',   xml_path,
                 '--validate'],
                capture_output=True, text=True
            )
            print(result.stdout)
            if result.returncode != 0:
                print(result.stderr)
                print('[validate] NG')
            else:
                print('[validate] OK')
        finally:
            os.unlink(xml_path)


if __name__ == '__main__':
    main()
