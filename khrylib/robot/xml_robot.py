import numpy as np
import math
from copy import deepcopy
from collections import defaultdict
from lxml.etree import XMLParser, parse, ElementTree, Element, SubElement
from lxml import etree
from io import BytesIO
from scipy.sparse.linalg import eigsh
from scipy.linalg import fractional_matrix_power
from scipy.linalg import eigh

_BONE_FRAC_PRINTED = set()   # 9-362: bone_frac の範囲の行をリンクごとに 1 回だけ出す

def parse_vec(string):
    return np.fromstring(string, sep=' ')

def parse_fromto(string):
    fromto = np.fromstring(string, sep=' ')
    return fromto[:3], fromto[3:]

def normalize_range(value, lb, ub):
    '''
    linear normalize value to [-1, 1]
    '''
    return (value - lb) / (ub - lb) * 2 - 1

def denormalize_range(value, lb, ub):
    return (value + 1) * 0.5 * (ub - lb) + lb

def vec_to_polar(v):
    phi = math.atan2(v[1], v[0])
    theta = math.acos(v[2])
    return np.array([theta, phi])

def polar_to_vec(p):
    v = np.zeros(3)
    v[0] = math.sin(p[0]) * math.cos(p[1])
    v[1] = math.sin(p[0]) * math.sin(p[1])
    v[2] = math.cos(p[0])
    return v


class Joint:

    def __init__(self, node, body):
        self.node = node
        self.body = body
        self.cfg = body.cfg
        self.local_coord = body.local_coord
        self.name = node.attrib['name']
        self.type = node.attrib['type']
        if self.type == 'hinge':
            self.range = np.deg2rad(parse_vec(node.attrib.get('range', "-360 360")))
        actu_node = body.tree.getroot().find("actuator").find(f'motor[@joint="{self.name}"]')
        if actu_node is not None:
            self.actuator = Actuator(actu_node, self)
        else:
            self.actuator = None
        self.parse_param_specs()
        self.param_inited = False
        # tunable parameters
        self.pos = parse_vec(node.attrib['pos'])
        if self.type == 'hinge':
            self.axis = vec_to_polar(parse_vec(node.attrib['axis']))
        if self.local_coord:
            self.pos += body.pos
        # assert(np.all(self.pos == body.pos))
    
    def __repr__(self):
        return 'joint_' + self.name

    def parse_param_specs(self):
        self.param_specs =  deepcopy(self.cfg['joint_params'])
        for name, specs in self.param_specs.items():
            if 'lb' in specs and isinstance(specs['lb'], list):
                specs['lb'] = np.array(specs['lb'])
            if 'ub' in specs and isinstance(specs['ub'], list):
                specs['ub'] = np.array(specs['ub'])

    def sync_node(self):
        pos = self.pos - self.body.pos if self.local_coord else self.pos
        self.name = self.body.name + '_joint'
        self.node.attrib['name'] = self.name
        self.node.attrib['pos'] = ' '.join([f'{x:.6f}'.rstrip('0').rstrip('.') for x in pos])
        if self.type == 'hinge':
            axis_vec = polar_to_vec(self.axis)
            self.node.attrib['axis'] = ' '.join([f'{x:.6f}'.rstrip('0').rstrip('.') for x in axis_vec])
        if self.actuator is not None:
            self.actuator.sync_node()

    def get_params(self, param_list, get_name=False, pad_zeros=False):
        if 'axis' in self.param_specs:
            if self.type == 'hinge':
                if get_name:
                    param_list += ['axis_theta', 'axis_phi']
                else:
                    axis = normalize_range(self.axis, np.array([0, -2 * np.pi]), np.array([np.pi, 2 * np.pi]))
                    param_list.append(axis)
            elif pad_zeros:
                param_list.append(np.zeros(2))

        if self.actuator is not None:
            self.actuator.get_params(param_list, get_name)
        elif pad_zeros:
            param_list.append(np.zeros(1))


        if not get_name:
            self.param_inited = True

    def set_params(self, params, pad_zeros=False):
        if 'axis' in self.param_specs:
            if self.type == 'hinge':
                self.axis = denormalize_range(params[:2], np.array([0, -2 * np.pi]), np.array([np.pi, 2 * np.pi]))
                params = params[2:]
            elif pad_zeros:
                params = params[2:]

        if self.actuator is not None:
            params = self.actuator.set_params(params)
        elif pad_zeros:
            params = params[1:]
        return params


def _rotate_between(v, a, b):
    """単位ベクトル a を b へ回す回転を v に掛ける（ロドリゲス）。軸6 の capsule_lateral 用"""
    c = float(np.clip(a @ b, -1.0, 1.0))
    k = np.cross(a, b)
    s = float(np.linalg.norm(k))
    if s < 1e-12:
        return v.copy() if c > 0 else -v
    k = k / s
    return v * c + np.cross(k, v) * s + k * (k @ v) * (1.0 - c)


class Geom:

    def __init__(self, node, body):
        self.node = node
        self.body = body
        self.cfg = body.cfg
        self.local_coord = body.local_coord
        self.name = node.attrib.get('name', '')
        self.type = node.attrib['type']
        self.parse_param_specs()
        self.param_inited = False
        # tunable parameters
        self.size = parse_vec(node.attrib['size'])
        if self.type == 'capsule':
            self.start, self.end = parse_fromto(node.attrib['fromto'])
            if self.local_coord:
                self.start += body.pos
                self.end += body.pos
            if body.bone_start is None:
                self.bone_start = self.start.copy()
                body.bone_start = self.bone_start.copy()
            else:
                self.bone_start = body.bone_start.copy()
            self.ext_start = np.linalg.norm(self.bone_start - self.start)
            # ⭐ 軸6（系譜 9-328、ブランチ）: `capsule_lateral: true` のとき、カプセルの骨の線から横へのずれを覚えて、作り直しても保つ。
            #   ⛔ 旧（と既定）は rebuild でカプセルを骨の線の上へ作り直し、横のずれを「関節の後ろへのはみ出し」に変えていた
            #     （部品の腕は重心と外形が関節の線から前後に 8〜11 mm ずれる）。既定では lateral = 0 で従来と同じ
            self.lateral = np.zeros(3)
            if self.cfg.get('capsule_lateral', False):
                u = self.end - self.start
                u = u / np.linalg.norm(u)
                d = self.start - self.bone_start
                self.lateral = d - (d @ u) * u
                self.ext_start = max(-(d @ u), 0.0)
                self.lat_dir0 = u
    
    def __repr__(self):
        return 'geom_' + self.name

    def parse_param_specs(self):
        self.param_specs = deepcopy(self.cfg['geom_params'])
        for name, specs in self.param_specs.items():
            if 'lb' in specs and isinstance(specs['lb'], list):
                specs['lb'] = np.array(specs['lb'])
            if 'ub' in specs and isinstance(specs['ub'], list):
                specs['ub'] = np.array(specs['ub'])

    def update_start(self):
        if self.type == 'capsule':
            vec = self.bone_start - self.end
            if np.any(getattr(self, 'lateral', 0.0)):       # 軸6 の capsule_lateral（系譜 9-328）。end は骨の終点で渡ってくる
                u = -vec / np.linalg.norm(vec)
                lat = _rotate_between(self.lateral, self.lat_dir0, u)
                self.start = self.bone_start + lat - u * self.ext_start
                self.end = self.end + lat
                return
            self.start = self.bone_start + vec * (self.ext_start / np.linalg.norm(vec))

    def sync_node(self):
        # self.node.attrib['name'] = self.name
        self.node.attrib.pop('name', None)
        self.node.attrib['size'] = ' '.join([f'{x:.6f}'.rstrip('0').rstrip('.') for x in self.size])
        if self.type == 'capsule':
            start = self.start - self.body.pos if self.local_coord else self.start
            end = self.end - self.body.pos if self.local_coord else self.end
            self.node.attrib['fromto'] = ' '.join([f'{x:.6f}'.rstrip('0').rstrip('.') for x in np.concatenate([start, end])])

    def _apply_bone_frac(self, key):
        # ⭐ 9-362: `bone_frac: [下, 上]` があれば、探索範囲を **このリンクの設計長に比例** させる（lb = 下 × L、ub = 上 × L）。
        #   ⛔ 従来は size [0.03, 0.10]・ext_start [0, 0.2] m の**絶対値**で、原論文の公開実装の Pusher（リンク 0.566 m）の値のまま。
        #     リンクを 0.5〜1.8 倍に拡大縮小した形でも同じ幅なので、上限 ÷ リンク長が短腕 196 %・中腕 89 %・長腕 55 % とそろわなかった（9-362）。
        #   L は最初に範囲を決めるときのカプセルの骨の長さ（設計長）で、以後は固定する（縦型で学習中に長さが変わっても範囲は動かない）。
        frac = self.param_specs[key].get('bone_frac', None)
        if frac is None or self.param_inited:
            return
        L = float(np.linalg.norm(self.end - self.bone_start))
        lb, ub = float(frac[0]) * L, float(frac[1]) * L
        self.param_specs[key]['lb'], self.param_specs[key]['ub'] = lb, ub
        tag = (self.body.name, key, round(L, 6))
        if tag not in _BONE_FRAC_PRINTED:
            _BONE_FRAC_PRINTED.add(tag)
            print(f'[bone_frac] リンク {self.body.name} の {key}: 設計長 {L:.4f} m × {list(frac)} → [{lb:.4f}, {ub:.4f}] m', flush=True)

    def get_params(self, param_list, get_name=False, pad_zeros=False):
        if 'size' in self.param_specs:
            if get_name:
                param_list.append('size')
            else:
                if self.type == 'capsule':
                    self._apply_bone_frac('size')
                    if not self.param_inited and self.param_specs['size'].get('rel', False):
                        self.param_specs['size']['lb'] += self.size
                        self.param_specs['size']['ub'] += self.size
                        self.param_specs['size']['lb'] = max(self.param_specs['size']['lb'], self.param_specs['size'].get('min', -np.inf))
                        self.param_specs['size']['ub'] = min(self.param_specs['size']['ub'], self.param_specs['size'].get('max', np.inf))
                    size = normalize_range(self.size, self.param_specs['size']['lb'], self.param_specs['size']['ub'])
                    param_list.append(size.flatten())
                elif pad_zeros:
                    param_list.append(np.zeros(1))
        if 'ext_start' in self.param_specs:
            if get_name:
                param_list.append('ext_start')
            else:
                if self.type == 'capsule':
                    self._apply_bone_frac('ext_start')
                    if not self.param_inited and self.param_specs['ext_start'].get('rel', False):
                        self.param_specs['ext_start']['lb'] += self.ext_start
                        self.param_specs['ext_start']['ub'] += self.ext_start
                        self.param_specs['ext_start']['lb'] = max(self.param_specs['ext_start']['lb'], self.param_specs['ext_start'].get('min', -np.inf))
                        self.param_specs['ext_start']['ub'] = min(self.param_specs['ext_start']['ub'], self.param_specs['ext_start'].get('max', np.inf))
                    ext_start = normalize_range(self.ext_start, self.param_specs['ext_start']['lb'], self.param_specs['ext_start']['ub'])
                    param_list.append(ext_start.flatten())
                elif pad_zeros:
                    param_list.append(np.zeros(1))

        if not get_name:
            self.param_inited = True

    def set_params(self, params, pad_zeros=False):
        if 'size' in self.param_specs:
            if self.type == 'capsule':
                self.size = denormalize_range(params[[0]], self.param_specs['size']['lb'], self.param_specs['size']['ub'])
                params = params[1:]
            elif pad_zeros:
                params = params[1:]
        if 'ext_start' in self.param_specs:
            if self.type == 'capsule':
                self.ext_start = denormalize_range(params[[0]], self.param_specs['ext_start']['lb'], self.param_specs['ext_start']['ub'])
                params = params[1:]
            elif pad_zeros:
                params = params[1:]
        return params


class Actuator:

    def __init__(self, node, joint):
        self.node = node
        self.joint = joint
        self.cfg = joint.cfg
        self.joint_name = node.attrib['joint']
        self.name = self.joint_name
        self.parse_param_specs()
        self.param_inited = False
        # tunable parameters
        self.gear = float(node.attrib['gear'])

    def parse_param_specs(self):
        self.param_specs =  deepcopy(self.cfg['actuator_params'])
        for name, specs in self.param_specs.items():
            if 'lb' in specs and isinstance(specs['lb'], list):
                specs['lb'] = np.array(specs['lb'])
            if 'ub' in specs and isinstance(specs['ub'], list):
                specs['ub'] = np.array(specs['ub'])

    def sync_node(self):
        self.node.attrib['gear'] = f'{self.gear:.6f}'.rstrip('0').rstrip('.')
        self.name = self.joint.name
        self.node.attrib['name'] = self.name
        self.node.attrib['joint'] = self.joint.name
        self._sync_armature()

    def _sync_armature(self):
        """実機の減速機に合わせ、反射慣性を減速比の 2 乗でスケールする（実験系譜 9-81）。

        ⚠️ **既定では何もしない。** `actuator_params.armature_ref_gear` を置いた cfg だけが有効。
        既存 110 run と物理を変えないため（9-53・9-65 と同じ理由）。

        **なぜ要るか**: `armature` は全 XML で 1 の固定値で、**gear とも形状とも無関係**である。
        そのため慣性行列の対角の 99 % 以上をアーマチュアが占め、
        **リンク形状の寄与は 0.01〜1.14 % しかない**（9-47）。
        つまり Leader が gear を上限へ張り付かせても**動力学的な代償を払っていない**。
        実機では反射慣性 = ロータ慣性 × 減速比² なので、高い gear には慣性の代償がある。
        """
        spec = self.param_specs.get('gear', {}) if hasattr(self, 'param_specs') else {}
        ref = spec.get('armature_ref_gear')
        if not ref:
            return
        base = spec.get('armature_base', 1.0)
        floor = spec.get('armature_floor', 0.05)   # 低 gear 側の発散止め（timestep 0.01）
        val = max(float(floor), float(base) * (self.gear / float(ref)) ** 2)
        self.joint.node.attrib['armature'] = f'{val:.6f}'.rstrip('0').rstrip('.')

    def joint_mass(self):
        """段1b（実験系譜 9-83）: 駆動系の質量 = gear / トルク密度 [kg]。

        ⚠️ **既定では 0。** `actuator_params.gear.torque_density` を置いた cfg だけが有効
        （段1a の `armature_ref_gear` と同じ方式）。実機の関節モジュールはトルク密度が
        概ね 17〜34 N·m/kg なので、必要トルクがそのまま駆動系の質量になる。
        質量そのものは MuJoCo/Choreonoid の関節には無いので、Body._sync_inertial が
        body の <inertial> として書く。
        """
        density = self.param_specs.get('gear', {}).get('torque_density')
        return self.gear / float(density) if density else 0.0

    def get_params(self, param_list, get_name=False):
        if 'gear' in self.param_specs:
            if get_name:
                param_list.append('gear')
            else:
                if not self.param_inited and self.param_specs['gear'].get('rel', False):
                    self.param_specs['gear']['lb'] += self.gear
                    self.param_specs['gear']['ub'] += self.gear
                    self.param_specs['gear']['lb'] = max(self.param_specs['gear']['lb'], self.param_specs['gear'].get('min', -np.inf))
                    self.param_specs['gear']['ub'] = min(self.param_specs['gear']['ub'], self.param_specs['gear'].get('max', np.inf))
                gear = normalize_range(self.gear, self.param_specs['gear']['lb'], self.param_specs['gear']['ub'])
                param_list.append(np.array([gear]))

        if not get_name:
            self.param_inited = True

    def set_params(self, params):
        if 'gear' in self.param_specs:
            self.gear = denormalize_range(params[0].item(), self.param_specs['gear']['lb'], self.param_specs['gear']['ub'])
            params = params[1:]
        return params


class Body:

    def __init__(self, node, parent_body, robot, cfg):
        self.node = node
        self.parent = parent_body
        ## update depth
        if parent_body is not None:
            parent_body.child.append(self)
            parent_body.cind += 1
            self.depth = parent_body.depth + 1
        else:
            self.depth = 0
        self.robot = robot
        self.cfg = cfg
        self.tree = robot.tree
        self.local_coord = robot.local_coord
        self.name = node.attrib['name'] if 'name' in node.attrib else self.parent.name + f'_child{len(self.parent.child)}'
        self.child = []
        self.cind = 0
        self.pos = parse_vec(node.attrib['pos'])
        if self.local_coord and parent_body is not None:
            self.pos += parent_body.pos
        if cfg.get('init_root_from_geom', False):
            self.bone_start = None if parent_body is None else self.pos.copy()
        else:
            self.bone_start = self.pos.copy()
        self.joints = [Joint(x, self) for x in node.findall('joint[@type="hinge"]')] + [Joint(x, self) for x in node.findall('joint[@type="free"]')]
        self.geoms = [Geom(x, self) for x in node.findall('geom[@type="capsule"]')] + [Geom(x, self) for x in node.findall('geom[@type="sphere"]')]
        # Visual-only geoms (box/cylinder) that track the capsule's bone_offset.
        # contype="0" in XML marks them as non-colliding visual decorations.
        self.visual_geom_nodes = (node.findall('geom[@type="box"]') +
                                   node.findall('geom[@type="cylinder"]'))
        self.parse_param_specs()
        self.param_inited = False
        # parameters
        self.bone_end = None
        self.bone_offset = None
        ## update height
        self.update_height()

    def __repr__(self):
        return 'body_' + self.name

    def update_height(self):
        '''
        update for the height of current body and its father/grandfather
        '''
        child_height = [child.height for child in self.child]
        if child_height:  # Check if children exist
            self.height = max(child_height) + 1
        else:
            self.height = 0
        if self.parent is not None:
            self.parent.update_height()
    
    def parse_param_specs(self):
        self.param_specs = deepcopy(self.cfg['body_params'])
        for name, specs in self.param_specs.items():
            if 'lb' in specs and isinstance(specs['lb'], list):
                specs['lb'] = np.array(specs['lb'])
            if 'ub' in specs and isinstance(specs['ub'], list):
                specs['ub'] = np.array(specs['ub'])
            if name == 'bone_ang':
                specs['lb'] = np.deg2rad(specs['lb'])
                specs['ub'] = np.deg2rad(specs['ub'])

    def reindex(self):
        if self.parent is None:
            self.name = '0'
        else:
            ind = self.parent.child.index(self) + 1
            pname = '' if self.parent.name == '0' else self.parent.name
            self.name = str(ind) + pname

    def init(self):
        if len(self.child) > 0:
            bone_ends = [x.bone_start for x in self.child]
        else:
            bone_ends = [x.end - getattr(x, 'lateral', 0.0) for x in self.geoms]   # 軸6 の capsule_lateral: 骨はずれを引いた線（既定は 0）
        if len(bone_ends) > 0:
            self.bone_end = np.mean(np.stack(bone_ends), axis=0)
            self.bone_offset = self.bone_end - self.bone_start

    def get_actuator_name(self):
        for joint in self.joints:
            if joint.actuator is not None:
                return joint.actuator.name
        return None

    def get_joint_range(self):
        assert len(self.joints) == 1
        return self.joints[0].range

    def sync_node(self):
        pos = self.pos - self.parent.pos if self.local_coord and self.parent is not None else self.pos
        self.node.attrib['name'] = self.name
        self.node.attrib['pos'] = ' '.join([f'{x:.6f}'.rstrip('0').rstrip('.') for x in pos])
        for joint in self.joints:
            joint.sync_node()
        for geom in self.geoms:
            geom.sync_node()
        self._sync_visual_geoms()
        self._sync_inertial()

    def _sync_inertial(self):
        """段1b（実験系譜 9-83）: 関節の駆動系質量を body の <inertial> に書く。

        ⚠️ **既定では何もしない**（cfg に `torque_density` が無ければ m_add=0 で、XML の <inertial> をそのまま残す）。
        ⭐ 2026-10-29（系譜 9-326）: 旧は m_add=0 で要素ごと消していたので、部品の実物から書いた <inertial>（軸6 の
          `e2e_a1v_ra15`）が書き出しで消え、カプセルの密度の質量に戻っていた。m_add>0 になるのは torque_density を
          置いた cfg だけで、そのときは毎回上書きするので、m_add=0 で残っている要素は元の XML のものに限られる。
          10-29 時点で <inertial> を持つ元の XML は無く、既存の run の物理は変わらない。

        **<inertial> を選んだ理由**（密な球 geom 案は却下）:
        - Body.geoms は `geom[@type="sphere"]` を設計変数として拾うので、球 geom を足すと
          パラメータ数が変わる。Choreonoid 側の変換器も最初の geom しか読まない
        - <inertial> は xml_robot・変換器・診断スクリプトのどのパーサも見ない
          （find('geom') / findall('geom[@type=..]') / findall('body') のみ）ので衝突しない
        - MuJoCo は <inertial> があれば geom 由来の慣性を捨てるので、**カプセル＋駆動系の合計**を書く。
          変換器（mujoco_xml_to_body / _urdf）も同じ意味論で読む
        質量は body 原点（＝関節位置）に置く。pos は body ローカル。
        """
        if self._sync_part_mass():
            return
        m_add = sum(j.actuator.joint_mass() for j in self.joints if j.actuator is not None)
        # ⭐ 系譜 9-366（2026-11-27 夜）: 先端の荷物。`robot.payload_mass` [kg]（起動行 `+robot.payload_mass=10`）を、
        #   子を持たない body（腕の先端のリンク）のカプセルの先端（g.end）に点質量で置く。既定 0 で既存の run は変わらない。
        #   太さ・後方延長が変わっても毎回カプセルの質量から計算し直すので、設計変数の効きは残る。
        m_pay = float(self.robot.cfg.get('payload_mass', 0.0) or 0.0) if len(self.child) == 0 else 0.0
        node = self.node.find('inertial')
        if m_add <= 0 and m_pay <= 0:
            return
        parts = []                                                # (mass, center, inertia about own center)
        if m_add > 0:
            parts.append((m_add, np.zeros(3), np.zeros((3, 3))))
        if m_pay > 0:
            caps = [g for g in self.geoms if g.type == 'capsule']
            tip = (caps[0].end - self.pos) if caps else np.zeros(3)
            parts.append((m_pay, np.asarray(tip, float), np.zeros((3, 3))))
        for g in self.geoms:
            rho = float(g.node.attrib.get('density', self.robot.geom_density))
            r = float(g.size[0])
            if g.type == 'capsule':
                vec = g.end - g.start
                L = float(np.linalg.norm(vec))
                m_cyl = rho * math.pi * r ** 2 * L
                m_cap = rho * (4.0 / 3.0) * math.pi * r ** 3
                m = m_cyl + m_cap
                d_hemi = L / 2.0 - 3.0 * r / 8.0
                I_perp = m_cyl * (r ** 2 / 4.0 + L ** 2 / 12.0) + m_cap * (2.0 * r ** 2 / 5.0 + d_hemi ** 2)
                I_axial = m * r ** 2 / 2.0
                u = vec / L if L > 1e-12 else np.array([0.0, 0.0, 1.0])
                I = I_perp * np.eye(3) + (I_axial - I_perp) * np.outer(u, u)
                c = (g.start + g.end) / 2.0 - self.pos
            else:                                                 # sphere
                m = rho * (4.0 / 3.0) * math.pi * r ** 3
                I = 0.4 * m * r ** 2 * np.eye(3)
                c = np.zeros(3)
            parts.append((m, c, I))
        M = sum(m for m, _, _ in parts)
        com = sum(m * c for m, c, _ in parts) / M
        I_tot = np.zeros((3, 3))
        for m, c, I in parts:
            d = c - com
            I_tot += I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        if node is None:
            node = Element('inertial')
            self.node.insert(0, node)
        fmt = lambda v: ' '.join(f'{x:.6g}' for x in v)
        node.attrib['pos'] = fmt(com)
        node.attrib['mass'] = f'{M:.6g}'
        node.attrib['fullinertia'] = fmt([I_tot[0, 0], I_tot[1, 1], I_tot[2, 2],
                                          I_tot[0, 1], I_tot[0, 2], I_tot[1, 2]])

    def _sync_part_mass(self):
        """軸6（系譜 9-328、ブランチ）: cfg の `part_mass_file` に載っている体は、今の骨の長さ L から <inertial> を作り直す。

        構造（サーボ以外）: 質量 = 組んだ質量 + slope × (L − L0)（slope はスケール表 P1）、重心は骨の向きに L / L0 倍
          （骨に垂直なずれは保つ）、慣性は骨に垂直な軸が (m / m0)(L / L0)²・骨の軸が m / m0・混ざった項が (m / m0)(L / L0) 倍。
        先のサーボ: 先の関節（骨の終点）からの相対位置と慣性をそのまま。⚠️ 骨が体の +z を向く形（A1v をまっすぐ伸ばした姿勢）だけを扱う。
        載っていない体・cfg に無いときは何もしない（False を返す）。
        """
        path = self.cfg.get('part_mass_file')
        if not path:
            return False
        pm = self.robot._part_mass_cache if hasattr(self.robot, '_part_mass_cache') else None
        if pm is None:
            import json, os
            full = path if os.path.isabs(path) else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', path)
            pm = self.robot._part_mass_cache = json.load(open(full))
        spec = pm['bodies'].get(self.name)
        if spec is None or self.bone_offset is None:
            return False
        L = float(np.linalg.norm(self.bone_offset))
        u = self.bone_offset / L
        assert abs(u[2]) > 0.999, f'part_mass: 体 {self.name} の骨が +z を向いていない {u}'
        L0 = float(spec['L0'])
        st, sv = spec['struct'], spec['servo']
        m0 = float(st['mass'])
        m = m0 + float(pm['slope_kg_per_m']) * (L - L0)
        assert m > 0, f'part_mass: 体 {self.name} の構造の質量が負 (L = {L})'
        r, a = m / m0, L / L0
        c = np.array(st['com'], float)
        c[2] *= a
        I = np.array(st['inertia'], float)
        S = np.array([[r * a * a, r * a * a, r * a], [r * a * a, r * a * a, r * a], [r * a, r * a, r]])
        I = I * S
        parts = [(m, c, I), (float(sv['mass']), np.array(sv['com_from_distal'], float) + np.array([0, 0, L]), np.array(sv['inertia'], float))]
        M = sum(p[0] for p in parts)
        com = sum(p[0] * p[1] for p in parts) / M
        It = np.zeros((3, 3))
        for mm, cc, II in parts:
            d = cc - com
            It += II + mm * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        node = self.node.find('inertial')
        if node is None:
            node = Element('inertial')
            self.node.insert(0, node)
        fmt = lambda v: ' '.join(f'{x:.6g}' for x in v)
        node.attrib['pos'] = fmt(com)
        node.attrib['mass'] = f'{M:.6g}'
        node.attrib['fullinertia'] = fmt([It[0, 0], It[1, 1], It[2, 2], It[0, 1], It[0, 2], It[1, 2]])
        return True

    def _sync_visual_geoms(self):
        """Update box/cylinder visual geom positions to follow the capsule's current fromto."""
        if not self.visual_geom_nodes:
            return
        capsule = next((g for g in self.geoms if g.type == 'capsule'), None)
        if capsule is None:
            return
        # capsule start/end in local body frame
        if self.local_coord:
            start = capsule.start - self.pos
            end = capsule.end - self.pos
        else:
            start = capsule.start.copy()
            end = capsule.end.copy()
        vec = end - start
        length = np.linalg.norm(vec)
        if length < 1e-8:
            return
        center = (start + end) / 2
        fmt = lambda v: ' '.join([f'{x:.6f}'.rstrip('0').rstrip('.') for x in v])
        for vg_node in self.visual_geom_nodes:
            vg_node.attrib['pos'] = fmt(center)
            orig_size = np.fromstring(vg_node.attrib.get('size', '0.05 0.05 0.05'), sep=' ')
            new_size = orig_size.copy()
            new_size[0] = length / 2
            vg_node.attrib['size'] = fmt(new_size)

    def sync_geom(self):
        for geom in self.geoms:
            geom.bone_start = self.bone_start.copy()
            geom.end = self.bone_end.copy()
            geom.update_start()

    def sync_joint(self):
        if self.parent is not None:
            for joint in self.joints:
                joint.pos = self.pos.copy()

    def rebuild(self):
        if self.parent is not None:
            self.bone_start = self.parent.bone_end.copy()
            self.pos = self.bone_start.copy()
        if self.bone_offset is not None:
            self.bone_end = self.bone_start + self.bone_offset
        if self.parent is None and self.cfg.get('no_root_offset', False):
            self.bone_end = self.bone_start
        self.sync_geom()
        self.sync_joint()

    def get_params(self, param_list, get_name=False, pad_zeros=False, demap_params=False):
        '''
        offset: 2
        joint: 1 (电机扭矩)
        geom: 2 (size, ext_start)
        '''
        if self.bone_offset is not None and 'offset' in self.param_specs:
            if get_name:
                if self.param_specs['offset']['type'] == 'xz':
                    param_list += ['offset_x', 'offset_z']
                elif self.param_specs['offset']['type'] == 'xy':
                    param_list += ['offset_x', 'offset_y']
                else:
                    param_list += ['offset_x', 'offset_y', 'offset_z']
            else:
                if self.param_specs['offset']['type'] == 'xz':
                    offset = self.bone_offset[[0, 2]]
                elif self.param_specs['offset']['type'] == 'xy':
                    offset = self.bone_offset[[0, 1]]
                else:
                    offset = self.bone_offset
                if not self.param_inited and self.param_specs['offset'].get('rel', False):
                    # ⭐⭐ 9-150: `rel_frac` があれば、探索幅を **リンク自身の長さに比例** させる。
                    #   ⛔ 従来（`rel` だけ）は中心が設計値でも **幅が絶対値 ±0.5 m** で、
                    #     0.2195 m のリンクは自分の 228 %、0.4031 m のリンクは 124 % 動けた（9-148）。
                    #     ⛔ スケッチ由来の比が保存されない原因。
                    #   ⭐ `rel_frac: [下, 上]` は「設計長の何倍まで縮む／伸びる」を表す。
                    frac = self.param_specs['offset'].get('rel_frac', None)
                    if frac is not None:
                        # frac = [縮む下限, 伸びる上限, 横方向] を **リンク自身の長さの倍率**で与える。
                        #   ⭐ ボーン方向は [frac0 × 設計長, frac1 × 設計長] ＝ **反転しない**
                        #   ⭐ 横方向は ±frac2 × 設計長 ＝ **リンクの大きさに比例**
                        L = float(np.linalg.norm(offset))
                        f_lo, f_up = float(frac[0]), float(frac[1])
                    if frac is not None and L < 1e-9:
                        # ⚠️ 根元リンクは bone_offset が 0（`no_root_offset`）。
                        #   比例幅は 0 になり正規化で 0 除算するので、従来どおり絶対幅を使う。
                        self.param_specs['offset']['lb'] = self.param_specs['offset']['lb'] + offset
                        self.param_specs['offset']['ub'] = self.param_specs['offset']['ub'] + offset
                    elif frac is not None:
                        f_lat = float(frac[2]) if len(frac) > 2 else f_lo
                        i = int(np.argmax(np.abs(offset)))       # ボーン方向の成分
                        lb = np.full_like(offset, -f_lat * L, dtype=float)
                        ub = np.full_like(offset, +f_lat * L, dtype=float)
                        v = float(offset[i])
                        lb[i], ub[i] = sorted((v * f_lo, v * f_up))
                        self.param_specs['offset']['lb'] = lb
                        self.param_specs['offset']['ub'] = ub
                    else:
                        self.param_specs['offset']['lb'] += offset
                        self.param_specs['offset']['ub'] += offset
                    self.param_specs['offset']['lb'] = np.maximum(self.param_specs['offset']['lb'], self.param_specs['offset'].get('min', np.full_like(offset, -np.inf)))
                    self.param_specs['offset']['ub'] = np.minimum(self.param_specs['offset']['ub'], self.param_specs['offset'].get('max', np.full_like(offset, np.inf)))
                offset = normalize_range(offset, self.param_specs['offset']['lb'], self.param_specs['offset']['ub'])
                param_list.append(offset.flatten())

        if self.bone_offset is not None and 'bone_len' in self.param_specs:
            if get_name:
                param_list += ['bone_len']
            else:
                bone_len = np.linalg.norm(self.bone_offset)
                if not self.param_inited and self.param_specs['bone_len'].get('rel', False):
                    self.param_specs['bone_len']['lb'] += bone_len
                    self.param_specs['bone_len']['ub'] += bone_len
                    self.param_specs['bone_len']['lb'] = max(self.param_specs['bone_len']['lb'], self.param_specs['bone_len'].get('min',-np.inf))
                    self.param_specs['bone_len']['ub'] = min(self.param_specs['bone_len']['ub'], self.param_specs['bone_len'].get('max', np.inf))
                bone_len = normalize_range(bone_len, self.param_specs['bone_len']['lb'], self.param_specs['bone_len']['ub'])
                _only = self.param_specs['bone_len'].get('only')       # 軸6（系譜 9-328）: 適用しない体は 0 を返す（範囲外で ±1 を越えて警告が出続けるため）
                if _only is not None and self.name not in _only:
                    bone_len = 0.0
                param_list.append(np.array([bone_len]))

        if self.bone_offset is not None and 'bone_ang' in self.param_specs:
            if get_name:
                param_list += ['bone_ang']
            else:
                bone_ang = math.atan2(self.bone_offset[2], self.bone_offset[0])
                if not self.param_inited and self.param_specs['bone_ang'].get('rel', False):
                    self.param_specs['bone_ang']['lb'] += bone_ang
                    self.param_specs['bone_ang']['ub'] += bone_ang
                    self.param_specs['bone_ang']['lb'] = max(self.param_specs['bone_ang']['lb'], self.param_specs['bone_ang'].get('min',-np.inf))
                    self.param_specs['bone_ang']['ub'] = min(self.param_specs['bone_ang']['ub'], self.param_specs['bone_ang'].get('max', np.inf))
                bone_ang = normalize_range(bone_ang, self.param_specs['bone_ang']['lb'], self.param_specs['bone_ang']['ub'])
                param_list.append(np.array([bone_ang]))

        for joint in self.joints:
            joint.get_params(param_list, get_name, pad_zeros)
        if pad_zeros and len(self.joints) == 0:
            # root（無関節ボディ）のプレースホルダは「関節ボディが実際に寄与する次元数」に
            # 合わせる。固定の zeros(1) だと、actuator_params から gear を外した設定
            # （M 系 ablation）で関節ボディの寄与が 0 になり np.stack が行長不一致で落ちる
            n_joint_dims = (2 if 'axis' in self.cfg['joint_params'] else 0)                          + (1 if 'gear' in self.cfg['actuator_params'] else 0)
            if n_joint_dims > 0:
                param_list.append(np.zeros(n_joint_dims))

        for geom in self.geoms:
            geom.get_params(param_list, get_name, pad_zeros)
        if not get_name:
            self.param_inited = True

        if demap_params and not get_name:
            params = self.robot.demap_params(np.concatenate(param_list))
            return params

    def set_params(self, params, pad_zeros=False, map_params=False): 
        if map_params:
            params = self.robot.map_params(params)
        # ⭐ 系譜 9-235: `+fix_base=true` のとき、根元の柱（親が根のボディ）の形を描いたまま固定する。
        #   ⛔ 縦型アームで台座の骨の向きまで設計変数になっており、台座が 20〜80° 倒れて床を這う腕になっていた。
        #   ⭐ 骨（向き・高さ）と太さは適用しない（params は消費するので次元は変わらない）。関節のギア比は従来どおり。
        base_fixed = self.cfg.get('fix_base', False) and self.parent is not None and self.parent.parent is None

        if self.bone_offset is not None and 'offset' in self.param_specs:
            if self.param_specs['offset']['type'] in {'xz', 'xy'}:
                offset = denormalize_range(params[:2], self.param_specs['offset']['lb'], self.param_specs['offset']['ub'])
                if np.all(offset == 0.0):
                    offset[0] += 1e-8
                if base_fixed:
                    pass
                elif self.param_specs['offset']['type'] == 'xz':
                    self.bone_offset[[0, 2]] = offset
                elif self.param_specs['offset']['type'] == 'xy':
                    self.bone_offset[[0, 1]] = offset
                params = params[2:]
            else:
                offset = denormalize_range(params[:3], self.param_specs['offset']['lb'], self.param_specs['offset']['ub'])
                if np.all(offset == 0.0):
                    offset[0] += 1e-8
                if not base_fixed:
                    self.bone_offset[:] = offset
                params = params[3:]

        if self.bone_offset is not None and 'bone_len' in self.param_specs:
            bone_len = denormalize_range(params[0].item(), self.param_specs['bone_len']['lb'], self.param_specs['bone_len']['ub'])
            bone_len = max(bone_len, 1e-4)
            params = params[1:]
            # ⭐ 軸6（系譜 9-328、ブランチ）: `only` に名前が無い体は受け取るが適用しない（次元は変えない。fix_base と同じやり方）
            _only = self.param_specs['bone_len'].get('only')
            if _only is not None and self.name not in _only:
                bone_len = np.linalg.norm(self.bone_offset)
        else:
            bone_len = np.linalg.norm(self.bone_offset)

        if self.bone_offset is not None and 'bone_ang' in self.param_specs:
            bone_ang = denormalize_range(params[0].item(), self.param_specs['bone_ang']['lb'], self.param_specs['bone_ang']['ub'])
            params = params[1:]
        else:
            bone_ang = math.atan2(self.bone_offset[2], self.bone_offset[0])

        if 'bone_len' in self.param_specs or 'bone_ang' in self.param_specs:
            self.bone_offset = np.array([bone_len * math.cos(bone_ang), 0, bone_len * math.sin(bone_ang)])

        for joint in self.joints:
            params = joint.set_params(params, pad_zeros)
        for geom in self.geoms:
            keep = (np.copy(geom.size), getattr(geom, 'ext_start', None)) if base_fixed else None
            params = geom.set_params(params, pad_zeros)
            if keep is not None:
                geom.size = keep[0]
                if keep[1] is not None:
                    geom.ext_start = keep[1]
        # rebuild bone, geom, joint
        self.rebuild()
        return params


class Robot:

    def __init__(self, cfg, xml, is_xml_str=False):
        self.bodies = []
        self.cfg = cfg
        self.param_mapping = cfg.get('param_mapping', 'clip')
        self.tree = None    # xml tree
        self.load_from_xml(xml, is_xml_str)
        self.init_bodies()
        self.param_names = self.get_params(get_name=True)
        self.init_params = self.get_params()

    def load_from_xml(self, xml, is_xml_str=False):
        parser = XMLParser(remove_blank_text=True)
        self.tree = parse(BytesIO(xml) if is_xml_str else xml, parser=parser)
        compiler = self.tree.getroot().find('.//compiler')
        coord = compiler.attrib.get('coordinate', 'local') if compiler is not None else 'local'
        self.local_coord = coord != 'global'
        dg = self.tree.getroot().find('default/geom')
        self.geom_density = float(dg.get('density', 5.0)) if dg is not None else 5.0   # 変換器と同じ既定
        root = self.tree.getroot().find('worldbody').find('body')
        self.add_body(root, None)

    def add_body(self, body_node, parent_body):  
        body = Body(body_node, parent_body, self, self.cfg)
        self.bodies.append(body)

        for body_node_c in body_node.findall('body'):
            self.add_body(body_node_c, body)

    def init_bodies(self):
        for body in self.bodies:
            body.init()
        self.sync_node()

    def sync_node(self):
        for body in self.bodies:
            body.reindex()
            body.sync_node()

    def add_child_to_body(self, body):  
        if body == self.bodies[0]:
            body2clone = body.child[0]
        else:
            body2clone = body
        child_node = deepcopy(body2clone.node)
        for bnode in child_node.findall('body'):
            child_node.remove(bnode)
        child_body = Body(child_node, body, self, self.cfg)
        actu_node = body.tree.getroot().find("actuator")
        for joint in child_body.joints:
            new_actu_node = deepcopy(actu_node.find(f'motor[@joint="{joint.name}"]'))
            actu_node.append(new_actu_node)
            joint.actuator = Actuator(new_actu_node, joint)
        child_body.bone_offset = body.bone_offset.copy()
        child_body.param_specs = deepcopy(body.param_specs)
        child_body.param_inited = True
        child_body.rebuild()
        child_body.sync_node()
        body.node.append(child_node)
        self.bodies.append(child_body)
        self.sync_node()
        
    def remove_body(self, body):   # 操作2
        body.node.getparent().remove(body.node)
        body.parent.child.remove(body)
        body.parent.update_height()
        self.bodies.remove(body)
        actu_node = body.tree.getroot().find("actuator")
        for joint in body.joints:
            actu_node.remove(joint.actuator.node)
        del body
        self.sync_node()

    def write_xml(self, fname):
        self.tree.write(fname, pretty_print=True)

    def export_xml_string(self):
        return etree.tostring(self.tree, pretty_print=True)

    def demap_params(self, params):
        if not np.all((params <= 1.0) & (params >= -1.0)):
            print(f'param out of bounds: {params}')
        params = np.clip(params, -1.0, 1.0)
        if self.param_mapping == 'sin':
            params = np.arcsin(params) / (0.5 * np.pi)
        return params

    def get_params(self, get_name=False):
        param_list = []
        for body in self.bodies:
            body.get_params(param_list, get_name)

        if not get_name:
            params = np.concatenate(param_list)
            params = self.demap_params(params)
        else:
            params = np.array(param_list)
        return params

    def map_params(self, params):
        if self.param_mapping == 'clip':
            params = np.clip(params, -1.0, 1.0)
        elif self.param_mapping == 'sin':
            params = np.sin(params * (0.5 * np.pi))
        return params

    def set_params(self, params):
        # clip params to range
        params = self.map_params(params)
        for body in self.bodies:
            params = body.set_params(params)
        assert(len(params) == 0)    # all parameters need to be consumed!
        self.sync_node()

    def rebuild(self):
        for body in self.bodies:
            body.rebuild()
            body.sync_node()

    def get_gnn_edges(self):
        edges = []
        for i, body in enumerate(self.bodies):
            if body.parent is not None:
                j = self.bodies.index(body.parent)
                edges.append([i, j])
                edges.append([j, i])
        edges = np.stack(edges, axis=1)
        return edges
    
    def build_adjacency_list(self):
        edges = self.get_gnn_edges().T
        adjacency_list = {}
        for edge in edges:
            if edge[0] in adjacency_list:
                adjacency_list[edge[0]].append(edge[1])
            else:
                adjacency_list[edge[0]] = [edge[1]]
        return adjacency_list
    
    def build_adjacency_matrix(self):
        edges = self.get_gnn_edges().T
        num_nodes = len(self.bodies)
        adjacency_matrix = np.zeros((num_nodes, num_nodes), dtype=int)
        for edge in edges:
            adjacency_matrix[edge[0]][edge[1]] = 1
        return adjacency_matrix
    
    def get_shortest_distances(self):
        # num_nodes = len(self.bodies)
        # adjacency_list = self.build_adjacency_list()
        # distances = np.zeros((num_nodes, num_nodes), dtype=int)
        
        # def dfs(i, current_idx, last_idx, dis):
        #     distances[i][current_idx] = dis
        #     for next_idx in adjacency_list[current_idx]:
        #         if next_idx != last_idx: 
        #             dfs(i, next_idx, current_idx, dis + 1)
        
        # for i in range(num_nodes):
        #     dfs(i, i, -1, 0)
            
        # return distances
        num_nodes = len(self.bodies)
        return np.zeros((num_nodes, num_nodes), dtype=np.int32)
    
    def get_laplacian_position_encoding(self, pos_enc_dim=4):
        # adjacency_matrix = self.build_adjacency_matrix()  # N * N
        # num_nodes = adjacency_matrix.shape[0]
        # degree_matrix = np.diag(adjacency_matrix.sum(axis=1))  # D, degree matrix
        
        # D_inv_sqrt = fractional_matrix_power(degree_matrix, -0.5)
        # I = np.eye(num_nodes)  # 单位矩阵
        # L_sym = I - np.dot(np.dot(D_inv_sqrt, adjacency_matrix), D_inv_sqrt)
        
        # k = min(pos_enc_dim, num_nodes - 1)
        # if k + 1 >= num_nodes:
        #     # 节点太少，eigsh 无法使用，转用稠密方法
        #     vals, vecs = eigh(L_sym)
        #     vecs = vecs[:, 1:k+1]  # 仍然忽略第一个特征向量
        # else:
        #     vals, vecs = eigsh(L_sym, k=k+1, which='SM')
        #     vecs = vecs[:, 1:k+1]

        # position_encoding = vecs  # shape: N, k
        
        # position_encoding = vecs[:, 1:k+1] # N, k
        
        # flip_signs = np.random.choice([-1, 1], size=(position_encoding.shape[0], 1))
        # # 将flip_signs数组应用于position_encoding的每一行
        # position_encoding *= flip_signs
        
        # if k < pos_enc_dim:
        #     padding = np.zeros((num_nodes, pos_enc_dim - k))
        #     position_encoding = np.hstack([position_encoding, padding])
        
        # return position_encoding
        
        num_nodes = len(self.bodies)
        return np.zeros((num_nodes, pos_enc_dim), dtype=np.float32)

if __name__ == "__main__":
    import os
    import sys
    import time
    import yaml
    sys.path.append(os.getcwd())
    from mujoco_py import load_model_from_path, MjSim, MjViewer

    model_name = 'ant'
    cfg_path = f'khrylib/assets/ant.yml'
    # model = load_model_from_path(f'assets/mujoco_envs/{model_name}.xml')
    yml = yaml.safe_load(open(cfg_path, 'r'))
    cfg = yml['robot']
    xml_robot = Robot(cfg, xml=f'assets/mujoco_envs/{model_name}.xml')
    params_names = xml_robot.get_params(get_name=True)

    params = xml_robot.get_params()
    print(params_names, params)
    new_params = params # + 0.1
    xml_robot.set_params(new_params)
    params_new = xml_robot.get_params()

    os.makedirs('out', exist_ok=True)
    xml_robot.write_xml(f'out/{model_name}_test.xml')

    model = load_model_from_path(f'out/{model_name}_test.xml')
    sim = MjSim(model)
    viewer = MjViewer(sim)
    viewer.cam.distance = 10

    while True:
        sim.data.qpos[2] = 1.0
        sim.data.qpos[7:] = np.pi / 6
        sim.forward()
        viewer.render()