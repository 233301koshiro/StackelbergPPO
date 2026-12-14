# メッシュ → MuJoCo XML 変換パイプライン設計方針

> ⚠️⚠️ **`skeleton_extract.py` と `pipeline.py` は存在しない**（2026-09-27 の監査で判明）。
> ⭐ **`skeleton_extract.py`** は構想段階のもので、実装されたのは **`mesh_to_params.py`**（M4）である。
> ⭐ **`pipeline.py`** は「上記を統合したエントリポイント（想定）」であって、**統合版は作られていない**。
> ⭐ **本文の該当箇所は設計の意図として読むこと。**手順としてなぞると存在しないコマンドに当たる。
> ⚠️ 目次の棚卸し記録（`archive/Tripo3D_Choreonoid可視化` を archive へ移した理由。同ファイルは 2026-10-09 削除）と整合させた。


## 概要

Tripo3D 等で生成した非定型メッシュをそのまま RL 環境に渡すと、シミュレーション開始直後にロボットが吹き飛ぶ「爆発問題」がほぼ確実に発生する。本ドキュメントはこの問題を防ぐためのデータパイプライン設計方針をまとめる。

---

## 1. 爆発問題の原因と分類

| 原因 | 具体的な症状 | 深刻度 |
|------|-------------|--------|
| **初期干渉** | 隣接パーツのメッシュが重なった状態でシミュレーション開始 → 接触力が爆発的に発生 | ★★★ |
| **スケール不一致** | メッシュが mm 単位（MuJoCo は m）→ 重力・慣性が 10^6 倍ズレ | ★★★ |
| **ジョイント位置のズレ** | 関節錨点がパーツ内部に食い込んでいる → 拘束力が発散 | ★★★ |
| **不自然な重心** | COM がボディ外に出ている / 極端に偏る → 即転倒 | ★★ |
| **慣性テンソルの異常** | ゼロ近傍の慣性値 → 数値不安定 | ★★ |
| **関節軸の不整合** | 関節軸がパーツの実際の曲がり方向と垂直 → 制御不能 | ★ |

---

## 2. パイプライン全体像

```
[入力]
  mesh_parts/
    torso.glb
    FL_upper.glb
    FL_lower.glb
    ...
  topology.json          ← ユーザーが定義する接続関係・ジョイント位置

      ↓ Stage 1: 正規化
  スケール統一（→ m）・座標系統一（Z-up）

      ↓ Stage 2: FK による絶対座標解決
  T-pose で全ボディのワールド座標を計算（干渉しない姿勢に整列）

      ↓ Stage 3: 衝突形状の近似
  capsule / box フィッティング（各メッシュ → シンプルな衝突モデル）

      ↓ Stage 4: 検証
  干渉チェック・COM チェック・慣性チェック

      ↓ Stage 5: XML 生成
  MuJoCo XML（StackelbergPPO 命名規則に準拠）

[出力]
  assets/mujoco_envs/my_robot.xml
```

---

## 3. 各ステージの設計方針

### Stage 1: 正規化

**スケール検出と統一:**

```python
import trimesh
import numpy as np

def normalize_mesh(mesh: trimesh.Trimesh, target_unit='m') -> trimesh.Trimesh:
    extent = mesh.bounding_box.extents.max()
    # 経験則: 最大寸法が 0.01〜10m 範囲を超えていたらスケール補正
    if extent > 10.0:
        # おそらく mm 単位
        mesh.apply_scale(0.001)
    elif extent < 0.01:
        # おそらく cm 単位
        mesh.apply_scale(0.01)
    return mesh
```

**座標系統一（Y-up → Z-up）:**

Tripo3D の出力は Y-up の場合がある。MuJoCo は Z-up。

```python
def to_zup(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    # Y-up → Z-up: X軸回りに -90度回転
    R = trimesh.transformations.rotation_matrix(-np.pi/2, [1, 0, 0])
    mesh.apply_transform(R)
    return mesh
```

---

### Stage 2: FK による絶対座標解決（干渉防止の核心）

**topology.json のフォーマット:**

```json
{
  "bodies": [
    {
      "name": "torso",
      "mujoco_id": "0",
      "mesh": "torso.glb",
      "parent": null,
      "joint": null
    },
    {
      "name": "FL_upper",
      "mujoco_id": "1",
      "mesh": "FL_upper.glb",
      "parent": "torso",
      "joint": {
        "type": "hinge",
        "axis": [0, 1, 0],
        "range": [-60, 60],
        "offset_from_parent": [0.2, 0.15, -0.1]
      }
    },
    {
      "name": "FL_lower",
      "mujoco_id": "11",
      "mesh": "FL_lower.glb",
      "parent": "FL_upper",
      "joint": {
        "type": "hinge",
        "axis": [0, 1, 0],
        "range": [-90, 0],
        "offset_from_parent": [0.0, 0.0, -0.25]
      }
    }
  ]
}
```

`offset_from_parent` = 親ボディのジョイント座標系における、次のジョイントまでのオフセット。

**FK 計算:**

```python
def solve_fk(bodies: list[dict]) -> dict[str, np.ndarray]:
    """各ボディのワールド座標 (4x4 変換行列) を返す"""
    world_transforms = {}
    body_map = {b['name']: b for b in bodies}

    def recurse(body_name, parent_T):
        body = body_map[body_name]
        if body['joint'] is None:
            T = parent_T.copy()
        else:
            offset = np.array(body['joint']['offset_from_parent'])
            T = parent_T.copy()
            T[:3, 3] += parent_T[:3, :3] @ offset  # 親座標系でのオフセットをワールドへ
        world_transforms[body_name] = T
        for child in bodies:
            if child['parent'] == body_name:
                recurse(child['name'], T)

    # root の初期変換: Z軸方向に適切な高さを与えてグラウンドから浮かせる
    root = next(b for b in bodies if b['parent'] is None)
    root_height = estimate_ground_clearance(root)  # 後述
    root_T = np.eye(4)
    root_T[2, 3] = root_height
    recurse(root['name'], root_T)
    return world_transforms
```

**地面クリアランスの自動推定:**

```python
def estimate_ground_clearance(root_body: dict) -> float:
    """ロボット全体の最下点が地面 (z=0) より少し上になる高さを返す"""
    mesh = trimesh.load(root_body['mesh'])
    lowest_z = mesh.bounds[0][2]   # メッシュの最小 Z
    return -lowest_z + 0.02        # 2cm のマージンを加える
```

FK を通すことで「T-pose（全関節 0 度）での各ボディのワールド座標」が確定し、**パーツ同士が空間上で重ならない** 初期配置が保証される。

---

### Stage 3: 衝突形状の近似

MuJoCo は capsule / sphere / box / cylinder を使う。StackelbergPPO は **capsule と sphere のみ** 対応（xml_robot.py の制約）。

**カプセルフィッティング（主軸ベース）:**

> ⚠️⚠️ **この `fit_capsule` は構想段階の擬似コードであり、`scripts/capsule_fit.py` は存在しない。**
> **実装は `scripts/mesh_to_params.py`** であり、**下の式とは既に違う。**
>
> | | 下の擬似コード | ⭐ 実装（現行） |
> |---|---|---|
> | 長さ | OBB の最長辺 | **関節間の距離**（先端は最遠点まで）。Bug 27・Bug 31 |
> | 太さ | OBB の残る 2 辺の平均 ÷ 2 | **ボーン軸に垂直な断面**の幅の平均 ÷ 2。**9-75** |
>
> **`np.argmax(extents)` をボーン軸とみなす発想そのものが誤り**である。
> 実物では B1 の前腕で 30.6°、B2 の台座で 89.8° ずれる。**このコードを写さないこと。**

```python
def fit_capsule(mesh: trimesh.Trimesh) -> dict:
    """メッシュの主軸方向にカプセルをフィッティングする"""
    hull = mesh.convex_hull
    obb = hull.bounding_box_oriented

    extents = obb.primitive.extents          # [lx, ly, lz]
    transform = obb.primitive.transform      # OBB の変換行列

    # 最長軸 = カプセルの軸方向
    longest_axis_idx = np.argmax(extents)
    length = extents[longest_axis_idx]
    radius = np.mean(np.delete(extents, longest_axis_idx)) / 2.0

    # カプセルの両端点（ローカル座標）
    axis_dir = transform[:3, longest_axis_idx]
    center = transform[:3, 3]
    start = center - axis_dir * (length / 2)
    end   = center + axis_dir * (length / 2)

    return {
        'radius': float(np.clip(radius, 0.03, 0.10)),  # StackelbergPPO の範囲にクリップ
        'start': start,
        'end': end,
        'length': float(length),
    }
```

**フィッティング品質の確認:**

```python
def capsule_coverage_ratio(mesh, capsule) -> float:
    """カプセルに収まるメッシュ頂点の割合（0〜1）"""
    pts = mesh.vertices
    axis = capsule['end'] - capsule['start']
    axis_len = np.linalg.norm(axis)
    axis_unit = axis / axis_len
    t = np.dot(pts - capsule['start'], axis_unit)
    t_clamped = np.clip(t, 0, axis_len)
    closest = capsule['start'] + t_clamped[:, None] * axis_unit
    dist = np.linalg.norm(pts - closest, axis=1)
    return float(np.mean(dist <= capsule['radius']))
    # 0.8 以上なら良好; 0.6 未満なら別の形状を検討
```

---

### Stage 4: 検証チェック

**チェック 1: カプセル同士の干渉検出**

```python
def capsule_distance(c1, c2) -> float:
    """2つのカプセルの最近接距離（負なら干渉）"""
    # セグメント間最近接距離 - (r1 + r2)
    d = segment_segment_distance(c1['start'], c1['end'], c2['start'], c2['end'])
    return d - c1['radius'] - c2['radius']

def check_no_penetration(bodies, capsules, topology) -> list[str]:
    errors = []
    for b in topology:
        if b['parent'] is None:
            continue
        d = capsule_distance(capsules[b['name']], capsules[b['parent']])
        if d < -0.005:   # 5mm 以上の干渉は警告
            errors.append(f"干渉: {b['name']} ↔ {b['parent']}  overlap={-d:.3f}m")
    return errors
```

**チェック 2: 重心の妥当性**

```python
def check_com(mesh: trimesh.Trimesh, capsule: dict) -> bool:
    """重心がカプセル内に収まっているか"""
    com = mesh.center_mass
    axis = capsule['end'] - capsule['start']
    t = np.dot(com - capsule['start'], axis / np.linalg.norm(axis))
    closest = capsule['start'] + t * axis / np.linalg.norm(axis)
    dist = np.linalg.norm(com - closest)
    return dist <= capsule['radius'] * 1.5   # 多少の余裕を持つ
```

**チェック 3: 慣性テンソルの最小値保証**

```python
def clamp_inertia(inertia_tensor: np.ndarray, min_val=1e-4) -> np.ndarray:
    """対角成分をゼロ以上に保つ（MuJoCo が inertiafromgeom=true なら不要）"""
    diag = np.diag(inertia_tensor)
    diag = np.maximum(diag, min_val)
    return np.diag(diag)
```

MuJoCo の `<compiler inertiafromgeom="true"/>` を使えば、慣性は自動計算されるためこのチェックは不要になる。**基本的には `inertiafromgeom=true` を使うべき**。

---

### Stage 5: XML 生成

**StackelbergPPO の命名規則への変換:**

```python
def assign_mujoco_ids(bodies: list[dict]) -> dict[str, str]:
    """topology.json の name を StackelbergPPO の命名規則 (例: "11") に変換"""
    id_map = {}
    body_map = {b['name']: b for b in bodies}
    root = next(b for b in bodies if b['parent'] is None)

    def recurse(body_name, parent_id, sibling_idx):
        if parent_id is None:
            mid = "0"
        else:
            pname = "" if parent_id == "0" else parent_id
            mid = str(sibling_idx + 1) + pname
        id_map[body_name] = mid
        children = [b for b in bodies if b['parent'] == body_name]
        for i, child in enumerate(children):
            recurse(child['name'], mid, i)

    recurse(root['name'], None, 0)
    return id_map
```

**XML 出力:**

```python
from lxml.etree import Element, SubElement, ElementTree, tostring

def generate_mujoco_xml(bodies, world_transforms, capsules, id_map) -> str:
    root_elem = Element('mujoco', model='custom_robot')

    # compiler: inertiafromgeom=true で慣性を自動計算
    SubElement(root_elem, 'compiler',
               angle='degree', coordinate='global', inertiafromgeom='true')
    SubElement(root_elem, 'option', integrator='RK4', timestep='0.01')

    worldbody = SubElement(root_elem, 'worldbody')
    # floor
    SubElement(worldbody, 'geom', name='floor', type='plane',
               pos='0 0 0', size='200 200 .125', conaffinity='1', condim='3')

    actuator_elem = SubElement(root_elem, 'actuator')
    body_map = {b['name']: b for b in bodies}

    def add_body(body_name, parent_xml_elem):
        body = body_map[body_name]
        mid = id_map[body_name]
        T = world_transforms[body_name]
        pos = T[:3, 3]
        cap = capsules[body_name]

        body_elem = SubElement(parent_xml_elem, 'body',
                               name=mid,
                               pos=' '.join(f'{x:.6f}' for x in pos))

        if body['joint'] is None:
            # root: free joint
            SubElement(body_elem, 'joint', name=f'{mid}_joint',
                       type='free', armature='0', damping='0',
                       limited='false', pos=' '.join(f'{x:.6f}' for x in pos))
        else:
            j = body['joint']
            joint_pos = pos  # FK 解決済み
            axis_str = ' '.join(f'{x:.6f}' for x in j['axis'])
            rng = j.get('range', [-60, 60])
            SubElement(body_elem, 'joint',
                       name=f'{mid}_joint', type='hinge',
                       pos=' '.join(f'{x:.6f}' for x in joint_pos),
                       axis=axis_str,
                       range=f'{rng[0]} {rng[1]}')
            # アクチュエータ
            SubElement(actuator_elem, 'motor',
                       name=f'{mid}_joint', joint=f'{mid}_joint',
                       gear='150', ctrllimited='true', ctrlrange='-1 1')

        # カプセルジオメトリ
        fromto = ' '.join(f'{x:.6f}' for x in [*cap['start'], *cap['end']])
        SubElement(body_elem, 'geom', type='capsule',
                   fromto=fromto, size=f'{cap["radius"]:.6f}')

        # 子ボディを再帰的に追加
        children = [b for b in bodies if b['parent'] == body_name]
        for child in children:
            add_body(child['name'], body_elem)

    root_body = next(b for b in bodies if b['parent'] is None)
    add_body(root_body['name'], worldbody)

    return tostring(root_elem, pretty_print=True).decode()
```

---

## 4. 検証フロー（全体チェックリスト）

```
□ スケール: 最大寸法が 0.05〜2.0m の範囲に収まっている
□ 座標系: Z-up（地面が z=0 の平面）
□ ground clearance: 全ボディの最低点 z > 0
□ 干渉: 隣接カプセルの最近接距離 > -0.005m
□ COM: 各ボディの重心がカプセル内に収まっている
□ 慣性: inertiafromgeom=true を使用（または手動で > 1e-4）
□ ジョイント軸: FK で計算したワールド座標に準拠
□ 命名規則: str(ind+1)+parent_name 形式を使用
□ MuJoCo ロード: mujoco.MjModel.from_xml_string() でエラーなし
□ 10ステップシミュレーション: 速度・位置が有限値のまま
```

**最後の 2 項目を自動検証するスクリプト:**

```python
import mujoco
import numpy as np

def validate_xml(xml_path: str, n_steps=10) -> bool:
    with open(xml_path) as f:
        xml_str = f.read()

    try:
        model = mujoco.MjModel.from_xml_string(xml_str)
    except Exception as e:
        print(f"[FAIL] XML ロードエラー: {e}")
        return False

    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    for _ in range(n_steps):
        mujoco.mj_step(model, data)

    if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
        print(f"[FAIL] {n_steps} ステップ後に数値発散")
        return False

    max_vel = np.abs(data.qvel).max()
    if max_vel > 50.0:
        print(f"[WARN] 速度が大きすぎる: max_vel={max_vel:.1f} m/s（爆発の兆候）")
        return False

    print(f"[OK] {n_steps} ステップ正常完了")
    return True
```

---

## 5. 想定スクリプト構成

```
scripts/
  mesh_to_xml/
    __init__.py
    normalize.py       ← Stage 1: スケール・座標系統一
    fk_solver.py       ← Stage 2: FK による絶対座標解決
    capsule_fit.py     ← Stage 3: カプセルフィッティング
    validator.py       ← Stage 4: 干渉・COM・慣性チェック
    xml_generator.py   ← Stage 5: MuJoCo XML 生成
    pipeline.py        ← 上記を統合したエントリポイント
```

**`pipeline.py` の使い方（想定）:**

```bash
python scripts/mesh_to_xml/pipeline.py \
  --meshes-dir mesh_parts/ \
  --topology topology.json \
  --output assets/mujoco_envs/my_robot.xml \
  --validate
```

---

## 6. 既知の落とし穴と対策

| 落とし穴 | 対策 |
|---------|------|
| Tripo3D が複数パーツを 1 メッシュとして出力する | Gemini でリンク色分け済み画像を生成し `skeleton_extract.py --mode color` で自動分割（[メッシュ分割.md §1-c](メッシュ分割.md) 参照） |
| OBB がメッシュ全体の向きにフィットしない（凹凸が大きい） | 凸包（convex hull）に対して OBB を計算する |
| カプセルが StackelbergPPO の size 範囲（0.03〜0.10m）外になる | `clamp()` 後、元メッシュとの乖離を警告する |
| ジョイント位置がユーザー指定できない | `topology.json` の `offset_from_parent` で手動指定（自動推定は難しい） |
| 複数の子ボディが同じ親に繋がる（max_nchild=2 超過） | topology.json の段階で `max_nchild=2` を守るよう設計する |
| 地面と初期衝突（ロボットが地面に埋まっている） | `estimate_ground_clearance()` で自動的に初期高さを調整 |
| ジョイント軸が実際の動作と垂直 | FK で親ボディの向きに応じて軸を変換する |
| 生成した N 関節・非平面アームを RL 側（`design_opt/envs/pusher.py`）で学習させると先端位置やcube接触判定が狂う | 環境コード側に rrbot（2関節・全軸Z）専用のハードコードが複数残っていた（Bug 13/15/16、デバッグ戦記.md）。本パイプラインで新しい関節数・軸構成のアームを生成したら、学習前に [学習中欠陥チェックリスト.md](学習中欠陥チェックリスト.md) の監査を通すこと |

---

## 7. 関節軸問題：初学者ユーザーへの対策方針

### 問題の整理

スケルトン抽出（`skeleton_extract.py`）は関節位置をおおむね正しく推定できるが、**関節軸の向きが90°ずれる**問題が残る。

- 現実装の軸推定: `cross(bone方向, Y軸)` → ボーン方向と直交するが、実際の回転軸とは一致しない
- 可動域: `[-60, 60]` または `[-90, 90]` のハードコード — メッシュ情報を一切使わない（**訂正・2026-07-22判明**: これは `run_tripo_pipeline.sh` 自体のデフォルトではなく、スクリプトのヘルプコメントに書かれた使用例をそのまま実行時に転用したものだった。バグではなく「例示値を検討なしに使い回した」という運用上の問題。詳細は実験系譜.md「網羅監査」節）
- StackelbergPPO の `joint_params` は現状 `{}` (空) = **軸最適化を行わない**

ユーザーがロボットの形状を正しくスケッチしても、関節軸が間違っていると制御が意図通りにならない。初学者ユーザーが関節軸の種類（Y軸/Z軸など）を手動指定するのは現実的でない。

### Stackelberg PPO 側で軸を最適化できるか

コード（`xml_robot.py`）に軸最適化の仕組みは実装済み（theta/phi の極座標で表現）。`joint_params` に以下を追加すれば有効になる:

```yaml
joint_params:
  axis:
    lb: [0, -3.14]       # theta/phi の下限（全方向を探索する場合）
    ub: [3.14, 3.14]     # theta/phi の上限
```

ただし **元論文のどの設定でも有効化されていない未検証機能**。リスクは以下:
- リーダーが軸を変えるたびに「アクションの意味（トルク方向）」が変わる → フォロワー方策が不安定化する
- 全方向探索（lb=[0,-π], ub=[π,π]）は探索空間が広すぎる

**有効化するなら**: 探索範囲を初期推定値の近傍（±30〜45°）に絞った上で実験で確認する。

### 現実的な対策案（優先度順）

#### 案1: 平面推定による軸の自動決定（推奨）

シリアルチェーンアームの場合、スケルトンノード列に PCA をかけると「アームの張る平面」が求まる。その**平面の法線ベクトル**がすべての関節軸として最適な初期値になる。

```python
# スケルトンノード位置列に対して PCA
positions = np.array([body['_position_world'] for body in bodies])
_, _, Vt = np.linalg.svd(positions - positions.mean(0), full_matrices=False)
# 第1主成分 = アーム伸長方向、第2主成分 = アームが張る平面の横方向
# 法線 = 第1主成分 × 第2主成分
normal = np.cross(Vt[0], Vt[1])
normal /= np.linalg.norm(normal)
# → 全関節に normal を axis として設定
```

現在の「cross(bone, Y軸)」よりも形状を利用しており、自然な初期値が得られる。

#### 案2: タスク別デフォルト軸（最もシンプル）

タスクと設置姿勢がわかれば、軸はほぼ決まる:

| タスク | アームの主運動 | 推奨デフォルト軸 |
|---|---|---|
| Pusher（水平押し） | XZ平面内でスイング | Y軸 `[0,1,0]` |
| Reach（先端到達） | XZ平面内でリーチ | Y軸 `[0,1,0]` |
| 3D リーチ（将来） | 複数平面 | 交互軸（Y-Z-Y-Z） |

固定根本アームのスコープ内では「全関節 Y軸」をデフォルトとし、スケルトン抽出が何を返しても上書きする実装で十分機能する。

#### 案3: 限定的 PPO 軸最適化（補正ネット）

案1 or 案2 で良い初期値を与えた上で、`joint_params` に ±30° 程度の探索範囲を設定する。スケルトン抽出の誤差を PPO が吸収する。

```yaml
joint_params:
  axis:
    lb: [-0.5, -0.5]   # 初期値近傍 ±~30° に相当する極座標範囲
    ub: [0.5, 0.5]
```

フォロワー不安定化のリスクがあるため、**実験で安定性を確認してから採用**する。

### 実装ロードマップ

```
✅ 完了: 案2（タスク別デフォルト軸）
  → skeleton_extract.py --task-axis pusher/reach/x/y/z で全関節軸を上書き（実装済み）

✅ 完了: Tripo3D パイプライン統合
  → skeleton_extract.py --mode color で色ベースセグメンテーション + --task-axis で軸固定
  → 案1（PCA 平面法線）は --mode color では不要（色が形状に依存しないため）

⬜ 将来: 案3（限定 PPO 軸最適化）
  → joint_params に ±30° の軸最適化を追加し、G/H 系実験で比較
  → --mode color の精度が確認できてから検討
```

---

## 8. 実証済みパイプライン（Tripo3D → RL 学習、2026-07-08）

> ⚠️ **修論・予備審査論文の 4.1 の腕はこの節ではなく 8-2（colorful2）**（2026-11-19、ユーザーが `data/tripo_arm_colorful/プロンプトで書かせたアーム.png` を見て「全然マゼンタじゃないけど 4.1 はこれ？」と確かめた）。この節の画像は関節球が金色・2 個で、関節は `--joints` で人が指定した。論文には使っていない。

### 概要

Tripo3D で生成した 3 関節アームメッシュを使って、**プロンプト → RL 学習まで一直線に通す**フルパイプラインを初めて実証した。

### 実行コマンド（再現手順）

```bash
# Step 1: GLB を関節 Z 位置で空間分割して link-local STL + URDF を生成
#   マゼンタマーカー付き GLB なら --joint-color で自動検出できるが、
#   今回は金色マーカー版 GLB（本体色と同化して検出不可）のため --joints で手動指定した
python3 scripts/glb_to_links.py \
  --glb data/tripo_arm_colorful/mechanical_joystick_3d_model.glb \
  --out-dir data/tripo_arm_colorful/meshes \
  --urdf data/tripo_arm_colorful/tripo_arm.urdf \
  --joints -0.070 0.277

# Step 2: STL → topology.json（Stackelberg 形式）
python3 scripts/mesh_to_params.py \
  --parts data/tripo_arm_colorful/meshes/link_0.stl \
          data/tripo_arm_colorful/meshes/link_1.stl \
          data/tripo_arm_colorful/meshes/link_2.stl \
  --names upper_arm forearm hand \
  --ranges '-60 60' '-90 90' '-45 45' \
  --gears 150 100 80 \
  --output data/tripo_arm_colorful/tripo_topology.json \
  --validate
# ⭐ 2026-12-14: 実寸を決めるなら --real-length upper_arm=0.40（1 本の実寸 m から全体の倍率。骨格の比は絵のまま、
#   倍率は topology の length_scale に記録。--scale とは併用しない。予備審査 Q115）

# Step 3: topology.json → MuJoCo XML
python3 scripts/topology_to_xml.py \
  --topology data/tripo_arm_colorful/tripo_topology.json \
  --output assets/mujoco_envs/tripo_arm.xml \
  --validate

# Step 4: RL 学習（Choreonoid + StackelbergPPO）
choreonoid --no-window --python scripts/choreonoid_train.py \
  cfg=pusher xml_name=tripo_arm \
  max_epoch_num=2 num_threads=4 enable_wandb=false fix_skeleton=true \
  +robot_param_scale=1 hydra.run.dir=single_run/tripo_arm_smoke
```

> Step 1〜3 は `bash scripts/run_tripo_pipeline.sh <GLB> <OUT_DIR> <XML_NAME>` で一発実行できる（環境変数 `JOINTS`・`RANGES`・`GEARS` 等で上書き可能）。
> ⭐ 2026-11-13〜: Step 1 の前に Step 0 として `check_glb_pose.py`（マーカーの数と関節の高さの広がり）を呼び、通らなければ止まる（修論 3.6 の「M3 へ進めない」と合わせた。それまでは呼んでいなかった）。期待する関節の数は `EXPECT_JOINTS`（既定は `LINK_NAMES` の数 − 1、無ければ 3）、`JOINTS` を手で与えたときと `SKIP_POSE_CHECK=1` のときは飛ばす。

### 抽出されたパラメータ

| リンク | bone_offset [m] | capsule radius [m] | joint range | gear |
|---|---|---|---|---|
| upper_arm (link_0) | 0.4336 | 0.0987 | ±60° | 150 |
| forearm (link_1) | 0.3507 | 0.0578 | ±90° | 100 |
| hand (link_2) | 0.2252 | 0.0417 | ±45° | 80 |

### 学習結果（スモークテスト）

```
Evaluation: [body_0, body_1, body_11, body_111]   ← 3 関節 + root を自動認識
EP-FILTER: dropped 3 episodes（2 関節時の 61 から激減）
ep0: exec_R_eps = -0.15  （ランダム初期値）
ep1: exec_R_eps = +0.80  （1 epoch で cube 方向への動きを学習し始めた）
training done!
```

### 確認された事実

- **Transformer は関節数変化に自動対応**: `[body_111]`（3 関節目）を追加ノードとして透過的に扱い、コード変更ゼロで学習が動いた
- **OBB による bone_offset 抽出は現実的な精度**: 最長辺を自動的にリンク長として採用し、rrbot と同じオーダーの値（0.23〜0.43m）が得られた
- **STL → `mesh_to_params.py`**: GLB 専用と見えたが STL もそのまま動く（`trimesh.load` が吸収）
- **スケールは 1.0 でそのまま**: Tripo3D 出力は m 単位に近い値が出力されており補正不要だった

### 残課題

| 課題 | 内容 |
|---|---|
| ~~**capsule 半径が大きい**~~ | ✅ §8-2 で解消（マゼンタ版は 0.045m） |
| ~~**magenta マーカー再テスト**~~ | ✅ §8-2 で完了（3関節すべて自動検出） |
| **本格学習** | スモークテスト（2ep）のみ。実際に形態変化が発生するか確認するには scale=1 で 200ep 以上必要 |

---

## 8-2. 第2回実走: マゼンタ版・関節自動検出の完全自動パイプライン（2026-07-09）

> 📝 **論文の 4.1（水平 3 関節アーム、図 4.1 (c)・予備審査論文の図 3 (c)。手描きスケッチと M1 の出力は同じ図の (a)・(b)）の元はこの節の GLB**（`data/tripo_arm_colorful2/`）。入力は**手描きスケッチ**（`tripo_arm_v2.png`）で、メッシュ分割.md の改訂版プロンプト A ＝ 修論の付録 A.1 を添えて M1 に与えた。M1 の出力は `tripo_arm_v2.jpg`（マゼンタの球 3 個。320 px）。どちらも 2026-11-19 にユーザーが置いた（それまで「文章のみのプロンプトで生成」と誤って書いていた。ユーザー「プロンプトで書かせたのは勘違いで、元の手描き画像があった」）。

### 概要

改訂版プロンプト A（マゼンタ球3個、メッシュ分割.md §Gemini プロンプト集）で生成した画像を Tripo3D に投入し、
**`--joints` 手動指定なし（マーカー自動検出）で画像 → GLB → XML → RL 学習まで人手ゼロ**で通すことに初めて成功した。
§8（第1回）で残っていた「関節位置は人間がメッシュを測って指定」という工程が消えた。

### 実行コマンド（再現手順）

```bash
JOINT_COLOR="211 75 169" JOINT_TOL=60 \
LINK_NAMES="base upper_arm forearm hand" FIXED_BASE=1 \
LINK_ROT="hand 90" \
RANGES="-60 60 -90 90 -45 45" GEARS="150 100 80" \
bash scripts/run_tripo_pipeline.sh \
  "data/tripo_arm_colorful2/colorful stacking rod 3d model.glb" \
  data/tripo_arm_colorful2 tripo_arm_v2

# スモーク学習
choreonoid --no-window --python scripts/choreonoid_train.py \
  cfg=pusher xml_name=tripo_arm_v2 max_epoch_num=2 num_threads=4 \
  enable_wandb=false fix_skeleton=true +robot_param_scale=1 \
  hydra.run.dir=single_run/tripo_arm_v2_smoke
```

### 検出・抽出結果

- **関節自動検出: 3/3 成功**（Z = -0.298 / 0.001 / 0.298、各マーカー球 2600〜3500 頂点）
- 4リンク分割: base（固定台座、Step 2 から除外）/ upper_arm / forearm / hand

| リンク | bone_offset [m] | capsule radius [m] | joint range | gear |
|---|---|---|---|---|
| upper_arm | 0.3037 | **0.0450** | ±60° | 150 |
| forearm | 0.2991 | 0.0326 | ±90° | 100 |
| hand | 0.2034 | 0.0320 | ±45° | 80 |

§8 の残課題だった capsule 半径（0.099m）は 0.045m に解消（マゼンタ球がリンクと分離して抽出されるため OBB が太らない）。

### スモーク学習結果

```
ep0: exec_R_eps = 0.51 (fwd_cube 0.0005)
ep1: exec_R_eps = 7.01 (fwd_cube 0.0070)   ← 1 epoch で cube 方向の動きを学習開始
training done!（fwd_contact も正常値・nan なし）
```

### 得られた知見

1. **Tripo3D はマゼンタを ≈RGB[211,75,169] に暗色化する**が、本体色（赤[216,61,54]・青[63,46,184]）とは明確に分離した独立クラスタ（22.1%）として残る。金色版の「本体色と同化」問題は再発しない。純 #FF00FF からの距離 ≈122 のため、**`--joint-color 211 75 169 --joint-tol 60`（実測色指定）が必要**
2. **自動検出パスの初実走で潜在バグ3件が露出・修正**（コミット `3e1b0d4`）: ①GLB のテクスチャ形式（TextureVisuals）に未対応で頂点色が常に空 → `to_color()` bake を追加、②テクスチャ滲みの迷い頂点1個が偽関節クラスタを生成 → 最小頂点数フィルタ追加、③`run_tripo_pipeline.sh` Step 2 の glob が `LINK_NAMES` 指定と不整合 + 固定台座を可動リンクとして渡していた → `FIXED_BASE=1` 対応
3. プロンプト改訂（関節を場所で列挙・個数チェック指示）は一発で機能した（メッシュ分割.md 改訂履歴参照）

### 発見・対処した設計課題: エンドエフェクタの向き（チョップ問題、2026-07-09）

生成メッシュのヘラは**面法線が Y（スイング平面と垂直）**で、Y 軸関節のスイング（先端は X 方向に動く）に対して
**薄い側面が先行する「チョップ」向き**だった（Choreonoid 可視化で発見。刃の実測: X 0.066 幅 / Y 0.020 厚み）。

- **対処（実施済み）**: `glb_to_links.py --link-rot hand 90`（リンクをローカル Z=ボーン軸周りに回転）を実装し、
  面法線を X に向けた（回転後: X 0.020 厚み / Y 0.066 幅）。`run_tripo_pipeline.sh` は `LINK_ROT="hand 90"` で指定
- **注意**: RL 用 XML は capsule 近似のため現状の学習結果には影響しない。効くのは可視化・将来のメッシュ衝突・スケッチ忠実性
- **恒久対策（未実施）**: プロンプト A に「パドルの面は正面（押す方向）を向ける」仕様を追加（Tripo3D 再生成コストがあるため次回生成時に）。
  さらに将来は OBB 最小辺 = 面法線の自動整列（§7 の軸推定のエンドエフェクタ版）

### 残課題

| 課題 | 内容 |
|---|---|
| ~~**マーカー色の自動キャリブレーション**~~ | ✅ **実装・検証済み（2026-07-13）**: `glb_to_links.py --auto-color`。マゼンタ色相域（hue 285–345°・彩度≥0.3・明度≥80）の支配クラスタの中央値を目標色、99パーセンタイル偏差から tol を自動決定。正例（マゼンタ版 GLB）: 色 (214,75,169)・関節 3/3 検出・Z 誤差 <1mm。負例（金色版）: 明度フィルタ追加前は暗色頂点 (28,12,20) を偽検出 → val_min=80 で解消し正しく「クラスタなし」でフォールバック。`run_tripo_pipeline.sh` は JOINT_COLOR 未指定で自動モード |
| **エンドエフェクタ向きの恒久対策** | プロンプト A への向き仕様追加（次回 Tripo3D 生成時）・OBB ベース自動整列（メッシュ衝突を使う段階で） |
| **実メッシュ衝突を実装する際の検証方針**（未実施、方針のみ） | capsule近似で学習したcheckpointをそのまま実メッシュ（STL）に載せ替えて評価し、干渉の有無だけを見る（追加学習なし）。capsuleは円形断面を仮定するため、実メッシュが非対称（チョップ問題の板状ヘラ等）だと近似で通っていた箇所が実メッシュでは干渉する可能性がある。全面的なメッシュ物理シミュレーション化の前に、まず「今のcheckpointがそのまま使い物になるか」を最安コストで確認する。`scripts/check_mesh_interference.py`（2026-07-31追加）でrest姿勢での静的干渉チェックが可能 |
| **動的（実行フェーズ中）干渉チェックへの拡張**（未実施・保留、優先度は今は低い） | `check_mesh_interference.py`は現状rest姿勢（全関節角0°）の静止干渉しか見ていない。腕を振っている最中の自己衝突は未検証のまま。実装するなら、実行フェーズの関節角時系列（`collect_arm_skeleton()`相当）に沿って各フレームでFK→干渉チェックを回す形になる。**今すぐやる必要はない**——rest姿勢チェックで先に「そもそも載せ替えが成立する形態か」の一次選別を済ませてから着手する |
| ~~**本格学習**~~ | ✅ **実施済み・環境confound発見（2026-07-17〜22）**: tripo_arm_v2 で3タスク×1000ep完走。ただし後に cube damping（rrbot比1/5）・関節可動域（本節の `--ranges`指定値がrrbot/colorful2実測いずれとも不一致）の2件のconfoundを発見。damping修正版 tripo_arm_v2b、damping+可動域とも修正版 tripo_arm_v2c、縦型 tripo_arm_v3 で再実験中。詳細: [実験系譜.md](../台帳/実験系譜.md)「tripo_arm v2 の cube damping confound」節、[引き継ぎ_再起動後.md](../引き継ぎ_再起動後.md) |

---

## 8-3. v2/v2b/v2c と v3 の違いのまとめ（2026-07-31追記、2026-07-31訂正）

> **訂正（同日）**: 初稿は「v3も自動パイプラインを通したが`--task-axis`フラグ等で軸正規化を無効化した」という趣旨で書いたが誤り。
> `git log -S"task-axis" -- scripts/`はゼロヒットで、`--task-axis`は§7に書かれた**未実装の設計案**（案2）の名称を
> v3の実際の生成方法と混同しただけだった。実際にgit historyを確認したところ、v3は自動パイプラインを一切通していない
> （下記参照）。数値・XMLの構造自体の記述（3関節/4関節、軸構成）は現行の.xmlファイルと一致しており訂正不要。

同じ元メッシュ（colorful2 GLB）から生成しているのに、v2系（3関節・水平）とv3（4関節・縦型）で
**関節数まで変わる**理由がまとまった記述としてどこにもなかったため、整理して記録する。

### v2/v2b/v2c: 自動パイプライン（`run_tripo_pipeline.sh`）経由

§8-2 の実行コマンド（`FIXED_BASE=1` + `RANGES="-60 60 -90 90 -45 45"`）が示す通り、v2は自動パイプラインで生成されている。

1. **`FIXED_BASE=1`**: メッシュの一番根本のセグメント（台座）を「固定台座」として関節抽出の対象から除外する
   （§8-2 得られた知見②: 「固定台座を可動リンクとして渡していた」バグの修正として導入されたオプション）。
   これにより台座自体の回転DOFは失われる。
2. **`scripts/mesh_to_params.py:153`が全関節の軸を無条件に`[0, 0, 1]`（Z軸）にハードコードしている**。
   元のリンクの向き（肩=ヨー・肘/手首=ピッチの混在だったはず）に関わらず、このスクリプトを通すと
   機械的に全関節がZ軸ヨーになり、腕全体がX-Y水平面内に収まる。

結果: **3関節、全軸Z（平面内でのみ動く）**。第5章（結論）ドラフトの「根本ヨー軸1つ＋肘・手首ピッチ軸2つを平面内に配置し直したもの」
という記述はこれを指している。

### v3: パイプライン不使用・手動作成

**v3は自動パイプラインを一切通していない。** コミット`1a43bde`（2026-07-17、「feat(tripo_arm_v3): colorful2の向きに忠実な
縦型4関節アームを追加・スモーク通過」）を確認すると、追加されたファイルは`assets/mujoco_envs/tripo_arm_v3.xml`と
`design_opt/cfg/pusher_tripo_v3.yml`の2つのみで、`glb_to_links.py`等のパイプラインスクリプトの実行は含まれていない。
コミットメッセージに明記されている通り、**colorful2 URDFのjoint origin実測値を人手で直接XMLに書き起こしたもの**
（ユーザー要望「先端が天に伸びる初期配置」への対応）。台座を含む4関節・軸構成（根本ヨー+肩肘手首ピッチ）はいずれも
実測URDFの値をそのまま反映しており、mesh_to_params.pyの軸ハードコードや FIXED_BASE の影響を受けていない。

結果:
- **4関節**（根本ヨー1 + ピッチ3）
- 静止姿勢（全関節角0°）はリンクが+Z方向に積み上がるため、**腕が天井方向を向いた姿勢**からスタートする
  （v2系の「寝かせた」水平初期姿勢とは対照的）

### 結論

v2→v3は「初期姿勢だけ変えた」のではない。v2は**自動パイプライン（FIXED_BASE=1で台座を除外 + mesh_to_params.pyが
全軸をZに強制）**で生成された簡略版、v3は**パイプラインを使わず、実測URDFの関節構成をそのまま人手で書き起こした**
別系統のXMLである。「軸正規化フラグを切り替えた」のではなく「そもそも通した経路が違う」というのが正確な理解。
そのため関節数（3 vs 4）・軸構成（全ヨー vs ヨー+ピッチ混在）・初期姿勢（水平 vs 天向き）の3点が同時に変わっている。

---

## 2026-09-02: E2E 実走で露見した3件の欠陥と、縦型モードの追加

**手描きスケッチ A1 を初めて通したところ、同じ根を持つ欠陥が3件出た。**
いずれも「**GLB は原点中心に、鉛直に立った腕がある**」という暗黙の前提に依存しており、
既存のパイプライン出力（`tripo_arm_v2` / `v2c`）はたまたまその前提を満たしていた。
**A1 が初めて前提を破った**（傾いていて、原点からずれている）。

| # | 欠陥 | 影響 | 検出できたか |
|---|---|---|---|
| Bug 27 | 分割片が両端のマーカー球の半分ずつを含み、**OBB 主軸長が過大**になる | 傾いた腕で中間リンク +18〜20 %、腕全体 +14 %。鉛直な v2c では +0.7〜1.4 % | ❌ `audit_xml_reach.py` は公称=実効しか見ないので原理的に無理 |
| Bug 28 | 根元リンクのローカル原点が **XY=(0,0) 決め打ち**で形状の外に出る | URDF の可視化のみ。台座が自分の外側を公転する。**学習用 XML には影響なし** | ❌ 目視でしか分からない |
| Bug 29 | 関節軸が **XML 側 (0,0,1)・URDF 側 (0,1,0) の両方ハードコード** | 縦型に描いても必ず水平面内の平面アームになる | ❌ 本 MD 末尾に「全軸を Z に強制」と記述はあったが、修論 3.10 は逆のことを書いていた |

**さらに B1（短くずんぐりした腕）で 2 件（2026-09-02）。A1 が満たしていた前提を B1 が破った。**

| # | 欠陥 | 影響 | 修正 |
|---|---|---|---|
| Bug 30 | マーカーの **Z クラスタリング**が、リンクが短く腕が傾いていると隣り合う球を融合する（B1 は球の Z 幅 0.14 に対し関節間 Z 差 0.127） | 関節が **2 個しか検出されない** | **3 次元の連結成分**へ（`_detect_joints_3d`）。球どうしは 3D では必ずリンク長ぶん離れる。連結半径 0.01〜0.03 で同結果と閾値に鈍感、半径は外接寸法に対する相対量なのでスケール不変。旧方式は `--cluster-mode z` |
| Bug 31 | Bug 27 の是正が**先端リンクを除外**していた（子関節が無いため）。B1 では OBB が **+52.6 % 過大**（0.4316 対実距離 0.2828） | 第1層が誤って「✅ 余裕 15 %」と通す | 先端リンクの長さを「**最後の関節から最も遠い頂点までの距離**」＝運動学的な寄与そのものへ |

**Bug 30 の修正は本 MD が長く抱えていた課題を埋めた。** 第3章 3.8 節は
「この閾値を関節間隔やメッシュの外接寸法に対する相対量として定義し直すことは、
本手法の適用範囲を広げるうえで残された改良点」と書いていた。3D 化でそれが解消した。

**Bug 31 の教訓**: 除外の根拠が「A1 で誤差 +0.7 %」という **1 例のみ**の判断だった。
その 1 例が条件の良い側だったため、条件の悪い入力が来るまで露見しなかった。

詳細は [デバッグ戦記.md](../../デバッグ戦記.md) Bug 27 / 28 / 29。

### 是正後のデータフロー

```
GLB
 └ glb_to_links.py
     ├ meshes/<name>.stl        リンク単位（ローカル座標）
     ├ meshes/joints.json       ★新規: 関節の 3D 座標と**関節間距離**
     └ <name>.urdf              可視化用
 └ mesh_to_params.py
     ├ --joints-json  ★新規: bone_offset に OBB 主軸長ではなく**関節間距離**を使う（Bug 27）
     ├ --vertical     ★新規: 根元ヨー + 以降ピッチ、ボーンは +Z（Bug 29）
     └ --axes        ⭐ 新規（9-131）: 関節軸を明示する e.g. `z-x-y-x`。⭐ **表記は `search_joint_axes.py` と同一**
 └ topology_to_xml.py → assets/mujoco_envs/<name>.xml
```

`run_tripo_pipeline.sh` は `joints.json` があれば自動で `--joints-json` を渡す。
縦型は `VERTICAL=1` で有効化する。

### 平面モードと縦型モード

| | 平面（既定） | 縦型（`VERTICAL=1`） |
|---|---|---|
| ボーン方向 | +X | **+Z** |
| 関節軸 | 全てヨー (0,0,1) | **根元ヨー / 以降ピッチ (0,1,0)** |
| 根元リンクのレンジ | ±90° | **±180°** |
| ルート位置 | 0.15 m | **0.02 m**（台座リンク自体が高さを持つ） |
| 台座の扱い | `FIXED_BASE=1` で除外 | **`FIXED_BASE=0`。台座が可動ヨーリンクになる** |
| 生成される構造 | rrbot と同型の平面アーム | **`tripo_arm_v3` と同型の非平面4関節** |

### ⭐⭐ `--axes` — 軸を明示する（9-131、2026-09-19）

⛔ **上の表の「関節軸」の行は、かつて選べない 2 択だった。**
`mesh_to_params.py` の **1 行**が決めており、**平面（全 Z）か お辞儀（根元 Z・以降 Y）しか作れなかった**
（9-124 の弱点①）。⚠️ **スケッチから形態を起こすと謳いながら、軸だけは人が決めていた。**

```bash
python3 scripts/mesh_to_params.py --parts ... --vertical --axes z-x-y-x --output topo.json
# z-x-y-x / z,x,y,x / zxyx のいずれでも可
```

⭐⭐ **表記は [`scripts/search_joint_axes.py`](../../../scripts/search_joint_axes.py)（9-127 の枝刈り）と同一。**
**枝刈りが「通過」と印字した配置をそのままコピーして渡せる。**

| 確かめたこと | 結果 |
|---|---|
| 後方互換 | ⭐ **`--axes z-y-y-y` は `--vertical` 単体と完全に同じ出力**（軸・可動域・bone_offset・半径すべて一致） |
| MuJoCo | ✅ `z-x-y-x` / `x-y-y-z` とも `--validate` で 10 ステップ完走 |
| ⭐⭐ **Choreonoid の実走** | ✅ **届く。**`probe_joint_axis_choreonoid.py` で実測 |

⚠️⚠️ **Choreonoid で測ったのは 9-98 があるからである。**
**ホッケーの壁は MuJoCo に存在して Choreonoid に存在せず、8 回の修正が空振りした。**
**MuJoCo で通ることは Choreonoid で通ることを意味しない。**

各関節を 1 つずつ 0.6 rad 曲げたときの先端の変位:

| 関節 | 対照 `e2e_a1v`（z-y-y-y） | 新 `e2e_a1v_axtest`（z-x-y-x） |
|---|---|---|
| ⭐ **idx 1** | **x +414 mm** ＝ Y 軸 | ⭐ **y −414 mm** ＝ X 軸 |
| idx 2 | x +187 mm ＝ Y 軸 | x +187 mm ＝ Y 軸 |

⭐ **大きさは同一、向きだけが x ↔ y で入れ替わった。**

⛔ **ただし「メッシュから軸を推定する」処理は依然として無い。**
⭐ **人が指定するか、枝刈りの候補から選ぶ。**弱点①は半分しか解けていない。

**縦型モードの意義**: これまで非平面形態（`tripo_arm_v3`）は
**人手で書き起こしたモデル**しか無く、修論 5.4.2(1) が
「パイプライン自体が非平面形態を生成できることの証拠にはならない」と限界を明記していた。
縦型モードはこの限界を直接埋める。

### 実行例（A1、2026-09-02）

```bash
# 平面版（既存の pj_short/mid/long と比較可能）
LINK_NAMES="base upper_arm forearm hand" FIXED_BASE=1 \
bash scripts/run_tripo_pipeline.sh data/test/A1/3D/A1.glb data/test/A1 e2e_a1

# 縦型版（スケッチどおりの姿。発表映像と非平面の証拠に使う）
VERTICAL=1 LINK_NAMES="base upper_arm forearm hand" FIXED_BASE=0 \
bash scripts/run_tripo_pipeline.sh data/test/A1/3D/A1.glb data/test/A1 e2e_a1v

# 新しい XML を作ったら必ず検算する
python3 scripts/audit_xml_reach.py assets/mujoco_envs/e2e_a1v.xml
python3 scripts/diagnose_morphology.py --xml e2e_a1v --task reach
```

| | リンク長 | 総リーチ | 第1層（Reach、目標 0.8 m） |
|---|---|---|---|
| `e2e_a1`（平面） | 0.4031 / 0.3308 / 0.2763 | 1.0102 m | ✅ 余裕 21 % |
| `e2e_a1v`（縦型） | 0.2195 / 0.4031 / 0.3308 / 0.2763 | 水平到達限界 **1.006 m** | ✅ 余裕 20 % |
| **`e2e_b1`（平面）** | 0.2628 / 0.2435 / 0.2828 | **0.7891 m** | **❌ 届かない → 1.12 倍**（⚠️ 9-30 で 10 % 上乗せを撤去。現在は 1.02 倍） |

⚠️ `e2e_a1` は **Bug 31 修正前**の値（先端リンク 0.2763。修正後は 0.2743 で影響 2 mm）。
学習中のため再生成していない。`e2e_b1` は修正後の値。

縦型では Bug 24 の非平面補正が効き、総リンク長 1.230 m ではなく
**ヨー軸に平行な台座リンクを除いた水平到達限界**で判定される。
