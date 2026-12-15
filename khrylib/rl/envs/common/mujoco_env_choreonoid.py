"""
ChoreonoidEnv: direct drop-in for MujocoEnv using Choreonoid Python 3.12 bindings.

Must run inside Choreonoid (e.g. choreonoid --no-window --python ...),
because WorldItem / AISTSimulatorItem require the Qt application context.
"""

import os
import math
import tempfile
import numpy as np
from pathlib import Path
from gym import spaces
from gym.utils import seeding

from cnoid.Base import RootItem
from cnoid.Body import BodyLoader, Link
from cnoid.BodyPlugin import WorldItem, BodyItem, AISTSimulatorItem, SimulatorItem
import cnoid.IRSLUtil as IU

DEFAULT_SIZE = 500


# ---------------------------------------------------------------------------
# MuJoCo XML → URDF (minimal converter for StackelbergPPO morphologies)
# ---------------------------------------------------------------------------

def _read_inertial(body_el):
    """<inertial> があれば (mass, com, inertia9) を返す。無ければ None。

    段1b（実験系譜 9-83）: xml_robot が「カプセル＋駆動系」の合計を <inertial> に書く。
    MuJoCo と同じ意味論（<inertial> があれば geom 由来の慣性を捨てる）で読む。
    pos は body ローカル、慣性は重心まわり（Choreonoid の inertia と同じ規約）。
    """
    el = body_el.find('inertial')
    if el is None:
        return None
    mass = float(el.get('mass'))
    com = [float(x) for x in el.get('pos', '0 0 0').split()]
    if 'fullinertia' in el.attrib:
        xx, yy, zz, xy, xz, yz = [float(x) for x in el.get('fullinertia').split()]
    else:
        xx, yy, zz = [float(x) for x in el.get('diaginertia', '1e-6 1e-6 1e-6').split()]
        xy = xz = yz = 0.0
    return mass, com, [xx, xy, xz, xy, yy, yz, xz, yz, zz]


def mujoco_xml_to_urdf(xml_str: str):
    """
    Convert MuJoCo XML string to URDF string.
    Returns (urdf_str, body_order, actuators_map, timestep, joint_armatures).
    """
    from lxml import etree

    tree = etree.fromstring(xml_str.encode())

    # coordinate="global" means all body/geom positions are in world frame.
    # URDF requires parent-relative offsets, so we must subtract parent positions.
    compiler_el = tree.find('compiler')
    is_global_coord = (compiler_el is not None and
                       compiler_el.get('coordinate', 'local') == 'global')

    default_density = 5.0
    default_el = tree.find('default/geom')
    if default_el is not None:
        default_density = float(default_el.get('density', default_density))

    opt_el = tree.find('option')
    timestep = float(opt_el.get('timestep', '0.01')) if opt_el is not None else 0.01

    actuators = {}
    for motor in tree.findall('actuator/motor'):
        jname = motor.get('joint')
        cr = motor.get('ctrlrange', '-1 1')
        lo, hi = [float(x) for x in cr.split()]
        gear = float(motor.get('gear', '1'))
        actuators[jname] = {'ctrlrange': [lo, hi], 'gear': gear, 'name': motor.get('name', jname)}

    robot_name = tree.get('model', 'robot')
    urdf_root = etree.Element('robot', name=robot_name)
    etree.SubElement(urdf_root, 'link', name='world')

    links_added = set()
    joints_added = []
    body_order = []
    joint_armatures = {}

    def parse_vec(s):
        return [float(x) for x in s.split()]

    def capsule_inertia(length, radius, density):
        r, l = radius, length
        m_cyl = density * math.pi * r**2 * l
        m_cap = density * (4.0/3.0) * math.pi * r**3
        m = m_cyl + m_cap
        d_hemi = l/2.0 - 3.0*r/8.0
        Ixx = m_cyl * (r**2/4.0 + l**2/12.0) + m_cap * (2.0*r**2/5.0 + d_hemi**2)
        Izz = m * r**2 / 2.0
        return m, Ixx, Izz

    def sphere_inertia(radius, density):
        m = density * (4/3) * math.pi * radius**3
        I = 0.4 * m * radius**2
        return m, I

    def add_link(name, geom_el, density, body_global_pos=None, explicit=None):
        if body_global_pos is None:
            body_global_pos = np.zeros(3)
        link_el = etree.SubElement(urdf_root, 'link', name=name)
        inertial_el = etree.SubElement(link_el, 'inertial')
        if explicit is not None:                    # 段1b（9-83）: <inertial> の合計慣性で置き換える
            mass, com, I9 = explicit
            etree.SubElement(inertial_el, 'origin', xyz=f'{com[0]} {com[1]} {com[2]}', rpy='0 0 0')
            etree.SubElement(inertial_el, 'mass', value=str(mass))
            etree.SubElement(inertial_el, 'inertia',
                             ixx=str(I9[0]), ixy=str(I9[1]), ixz=str(I9[2]),
                             iyy=str(I9[4]), iyz=str(I9[5]), izz=str(I9[8]))
            inertial_el = etree.Element('inertial')  # 以下の geom 由来の書き込みは捨てる

        if geom_el is not None:
            gtype = geom_el.get('type', 'sphere')

            if gtype == 'capsule' and 'fromto' in geom_el.attrib:
                fromto = parse_vec(geom_el.get('fromto'))
                # In coordinate="global" mode, fromto is in world frame; convert to body-local.
                p0 = np.array(fromto[:3]) - body_global_pos
                p1 = np.array(fromto[3:]) - body_global_pos
                center = (p0 + p1) / 2.0
                diff = p1 - p0
                length = float(np.linalg.norm(diff))
                radius = float(geom_el.get('size', '0.08'))

                m, Ixx, Izz = capsule_inertia(length, radius, density)
                etree.SubElement(inertial_el, 'origin',
                                 xyz=f'{center[0]} {center[1]} {center[2]}', rpy='0 0 0')
                etree.SubElement(inertial_el, 'mass', value=str(m))
                etree.SubElement(inertial_el, 'inertia',
                                 ixx=str(Ixx), ixy='0', ixz='0',
                                 iyy=str(Ixx), iyz='0', izz=str(Izz))

                origin_xyz = f'{center[0]} {center[1]} {center[2]}'
                axis_dir = diff / (np.linalg.norm(diff) + 1e-12)
                z = np.array([0, 0, 1.0])
                cp = np.cross(z, axis_dir)
                cp_norm = np.linalg.norm(cp)
                if cp_norm > 1e-6:
                    angle = math.atan2(cp_norm, np.dot(z, axis_dir))
                    ax = cp / cp_norm
                    c, s = math.cos(angle), math.sin(angle)
                    R = np.array([
                        [c+ax[0]**2*(1-c),           ax[0]*ax[1]*(1-c)-ax[2]*s, ax[0]*ax[2]*(1-c)+ax[1]*s],
                        [ax[1]*ax[0]*(1-c)+ax[2]*s,  c+ax[1]**2*(1-c),          ax[1]*ax[2]*(1-c)-ax[0]*s],
                        [ax[2]*ax[0]*(1-c)-ax[1]*s,  ax[2]*ax[1]*(1-c)+ax[0]*s, c+ax[2]**2*(1-c)],
                    ])
                    roll  = math.atan2(R[2,1], R[2,2])
                    pitch = math.atan2(-R[2,0], math.sqrt(R[2,1]**2+R[2,2]**2))
                    yaw   = math.atan2(R[1,0], R[0,0])
                    rpy_s = f'{roll} {pitch} {yaw}'
                else:
                    rpy_s = '0 0 0'

                for tag in ('visual', 'collision'):
                    el = etree.SubElement(link_el, tag)
                    etree.SubElement(el, 'origin', xyz=origin_xyz, rpy=rpy_s)
                    geom_el2 = etree.SubElement(el, 'geometry')
                    etree.SubElement(geom_el2, 'cylinder', radius=str(radius), length=str(length))

            elif gtype == 'sphere':
                radius = float(geom_el.get('size', '0.25'))
                pos_local = np.array(parse_vec(geom_el.get('pos', '0 0 0'))) - body_global_pos
                pos_s = f'{pos_local[0]} {pos_local[1]} {pos_local[2]}'
                m, I = sphere_inertia(radius, density)
                etree.SubElement(inertial_el, 'origin', xyz=pos_s, rpy='0 0 0')
                etree.SubElement(inertial_el, 'mass', value=str(m))
                etree.SubElement(inertial_el, 'inertia',
                                 ixx=str(I), ixy='0', ixz='0',
                                 iyy=str(I), iyz='0', izz=str(I))
                for tag in ('visual', 'collision'):
                    el = etree.SubElement(link_el, tag)
                    etree.SubElement(el, 'origin', xyz=pos_s, rpy='0 0 0')
                    etree.SubElement(etree.SubElement(el, 'geometry'), 'sphere', radius=str(radius))

            elif gtype == 'box':
                size_s = geom_el.get('size', '1 1 1')
                pos_local = np.array(parse_vec(geom_el.get('pos', '0 0 0'))) - body_global_pos
                pos_s = f'{pos_local[0]} {pos_local[1]} {pos_local[2]}'
                sx, sy, sz = [float(x) for x in size_s.split()]
                m = density * 8 * sx * sy * sz
                Ixx = m * (sy**2 + sz**2) / 12
                Iyy = m * (sx**2 + sz**2) / 12
                Izz = m * (sx**2 + sy**2) / 12
                etree.SubElement(inertial_el, 'origin', xyz=pos_s, rpy='0 0 0')
                etree.SubElement(inertial_el, 'mass', value=str(m))
                etree.SubElement(inertial_el, 'inertia',
                                 ixx=str(Ixx), ixy='0', ixz='0',
                                 iyy=str(Iyy), iyz='0', izz=str(Izz))
                for tag in ('visual', 'collision'):
                    el = etree.SubElement(link_el, tag)
                    etree.SubElement(el, 'origin', xyz=pos_s, rpy='0 0 0')
                    etree.SubElement(etree.SubElement(el, 'geometry'), 'box', size=f'{2*sx} {2*sy} {2*sz}')
        else:
            etree.SubElement(inertial_el, 'mass', value='0.001')
            etree.SubElement(inertial_el, 'inertia',
                             ixx='1e-6', ixy='0', ixz='0',
                             iyy='1e-6', iyz='0', izz='1e-6')

        links_added.add(name)
        return link_el

    def add_joint_urdf(jname, jtype, parent, child, pos, axis, jrange, damping):
        joint_el = etree.SubElement(urdf_root, 'joint', name=jname, type=jtype)
        etree.SubElement(joint_el, 'parent', link=parent)
        etree.SubElement(joint_el, 'child',  link=child)
        etree.SubElement(joint_el, 'origin', xyz=f'{pos[0]} {pos[1]} {pos[2]}', rpy='0 0 0')
        if axis is not None:
            etree.SubElement(joint_el, 'axis', xyz=f'{axis[0]} {axis[1]} {axis[2]}')
        if jrange is not None:
            etree.SubElement(joint_el, 'limit',
                             lower=str(jrange[0]), upper=str(jrange[1]),
                             effort='100', velocity='10')
        etree.SubElement(joint_el, 'dynamics', damping=str(damping), friction='0')
        joints_added.append(jname)

    default_joint_el = tree.find('default/joint')
    default_armature = float(default_joint_el.get('armature', '0')) if default_joint_el is not None else 0.0
    default_damping  = float(default_joint_el.get('damping',  '1')) if default_joint_el is not None else 1.0

    def _add_one_joint(joint_el, parent_lk, child_lk, bpos):
        jname    = joint_el.get('name', f'{child_lk}_joint')
        jtype_mj = joint_el.get('type', 'hinge')
        armature = float(joint_el.get('armature', default_armature))
        damping  = float(joint_el.get('damping', default_damping))

        if jtype_mj == 'free':
            add_joint_urdf(jname=f'{child_lk}_to_world', jtype='floating',
                           parent=parent_lk, child=child_lk, pos=bpos,
                           axis=None, jrange=None, damping=0.0)
        elif jtype_mj == 'hinge':
            axis    = parse_vec(joint_el.get('axis', '0 0 1'))
            rng_str = joint_el.get('range', '-180 180')
            rng     = [math.radians(float(x)) for x in rng_str.split()]
            add_joint_urdf(jname=jname, jtype='revolute',
                           parent=parent_lk, child=child_lk, pos=bpos,
                           axis=axis, jrange=rng, damping=damping)
            joint_armatures[jname] = armature
        elif jtype_mj in ('slide', 'prismatic'):
            axis    = parse_vec(joint_el.get('axis', '1 0 0'))
            rng_str = joint_el.get('range', '-10 10')
            rng     = [float(x) for x in rng_str.split()]
            add_joint_urdf(jname=jname, jtype='prismatic',
                           parent=parent_lk, child=child_lk, pos=bpos,
                           axis=axis, jrange=rng, damping=0.0)

    def process_body(body_el, parent_link_name, parent_global_pos=None):
        if parent_global_pos is None:
            parent_global_pos = np.zeros(3)
        bname = body_el.get('name')
        body_order.append(bname)
        global_pos = np.array(parse_vec(body_el.get('pos', '0 0 0')))
        # In coordinate="global" mode, body pos is world-frame; URDF needs parent-relative.
        bpos = (global_pos - parent_global_pos).tolist() if is_global_coord else global_pos.tolist()
        geom_el = body_el.find('geom')
        add_link(bname, geom_el, default_density,
                 body_global_pos=global_pos if is_global_coord else np.zeros(3),
                 explicit=_read_inertial(body_el))

        joint_els = body_el.findall('joint')
        if not joint_els:
            add_joint_urdf(jname=f'{parent_link_name}_to_{bname}_fixed',
                           jtype='fixed', parent=parent_link_name, child=bname,
                           pos=bpos, axis=None, jrange=None, damping=0.0)
        elif len(joint_els) == 1:
            _add_one_joint(joint_els[0], parent_link_name, bname, bpos)
        else:
            prev_lk = parent_link_name
            for idx, j_el in enumerate(joint_els):
                if idx < len(joint_els) - 1:
                    virt_name = f'{bname}_virt{idx}'
                    etree.SubElement(urdf_root, 'link', name=virt_name)
                    _add_one_joint(j_el, prev_lk, virt_name, bpos if idx == 0 else [0,0,0])
                    prev_lk = virt_name
                else:
                    _add_one_joint(j_el, prev_lk, bname, [0,0,0])

        for child_body in body_el.findall('body'):
            process_body(child_body, bname, global_pos if is_global_coord else np.zeros(3))

    for body_el in tree.findall('worldbody/body'):
        process_body(body_el, 'world', np.zeros(3))

    urdf_str = etree.tostring(urdf_root, pretty_print=True).decode()
    return urdf_str, body_order, actuators, timestep, joint_armatures


# ---------------------------------------------------------------------------
# MuJoCo XML → Choreonoid .body (supports native Capsule geometry)
# ---------------------------------------------------------------------------

def mujoco_xml_to_body(xml_str: str):
    """
    Convert MuJoCo XML to Choreonoid .body format (format_version 2.0).
    Returns (body_defs, body_order, actuators_map, timestep, joint_armatures).

    body_defs is a list of (item_name, yaml_str) — one entry per top-level
    worldbody child.  Each child becomes the root of its own BodyItem so that
    Choreonoid never sees a non-root FreeJoint (which triggers an interactive
    dialog).  For most envs body_defs has one entry (robot).  For pusher it has
    two: robot ("0" as FreeJoint root) and cube ("cube_virt0" as prismatic root).
    """
    from lxml import etree

    tree = etree.fromstring(xml_str.encode())

    compiler_el = tree.find('compiler')
    is_global_coord = (compiler_el is not None and
                       compiler_el.get('coordinate', 'local') == 'global')
    angle_is_degree = (compiler_el is None or
                       compiler_el.get('angle', 'degree') == 'degree')

    default_density = 5.0
    default_el = tree.find('default/geom')
    if default_el is not None:
        default_density = float(default_el.get('density', default_density))

    opt_el = tree.find('option')
    timestep = float(opt_el.get('timestep', '0.01')) if opt_el is not None else 0.01

    actuators = {}
    for motor in tree.findall('actuator/motor'):
        jname = motor.get('joint')
        cr = motor.get('ctrlrange', '-1 1')
        lo, hi = [float(x) for x in cr.split()]
        gear = float(motor.get('gear', '1'))
        actuators[jname] = {'ctrlrange': [lo, hi], 'gear': gear,
                             'name': motor.get('name', jname)}

    robot_name = tree.get('model', 'robot')
    body_order = []
    joint_armatures = {}
    links = []   # list of dicts, one per .body link entry

    default_joint_el = tree.find('default/joint')
    default_armature = float(default_joint_el.get('armature', '0')) if default_joint_el is not None else 0.0
    default_damping  = float(default_joint_el.get('damping',  '1')) if default_joint_el is not None else 1.0

    def parse_vec(s):
        return [float(x) for x in s.split()]

    def capsule_inertia(length, radius, density):
        r, l = radius, length
        m_cyl = density * math.pi * r**2 * l
        m_cap = density * (4.0/3.0) * math.pi * r**3
        m = m_cyl + m_cap
        d_hemi = l/2.0 - 3.0*r/8.0
        Iperp  = m_cyl*(r**2/4.0 + l**2/12.0) + m_cap*(2.0*r**2/5.0 + d_hemi**2)
        Iaxial = m * r**2 / 2.0
        return m, Iperp, Iaxial   # capsule along Y: Ixx=Izz=Iperp, Iyy=Iaxial

    def sphere_inertia(radius, density):
        m = density * (4/3) * math.pi * radius**3
        I = 0.4 * m * radius**2
        return m, I

    def rot_y_to_vec(d):
        """Rotation (axis, angle_deg) that maps Y-axis onto direction d."""
        d = np.asarray(d, dtype=float)
        norm = np.linalg.norm(d)
        if norm < 1e-12:
            return [1.0, 0.0, 0.0], 0.0
        d = d / norm
        y = np.array([0.0, 1.0, 0.0])
        dot = float(np.clip(np.dot(y, d), -1.0, 1.0))
        if abs(dot - 1.0) < 1e-9:
            return [1.0, 0.0, 0.0], 0.0
        if abs(dot + 1.0) < 1e-9:
            return [1.0, 0.0, 0.0], 180.0
        angle_deg = math.degrees(math.acos(dot))
        axis = np.cross(y, d)
        axis /= np.linalg.norm(axis)
        return axis.tolist(), angle_deg

    def make_shape(geom_el, body_global_pos):
        # ⭐ 物理材質（2026-09-26、ホッケー Phase 2 / 9-173）。
        #   ⚠️ **ここで拾うのは MuJoCo の `material` 属性**（本来は見た目用だが、
        #     `<asset>` に宣言してあれば MuJoCo でも正当なので **両方のシミュレータで
        #     同じ XML が通る**）。⭐ Choreonoid 側ではリンクの `material:` になり、
        #     `materials.yaml` の `contact_materials` の対に効く。
        #   ⛔ **既定（属性なし）では何も書かないので、既存 110 run の .body は 1 文字も変わらない。**
        _mat = geom_el.get('material')
        if geom_el is None:
            return None
        bpos = np.asarray(body_global_pos, dtype=float)
        gtype = geom_el.get('type', 'sphere')
        # per-geom density overrides the default (MuJoCo supports density per geom)
        geom_density = float(geom_el.get('density', default_density))

        if gtype == 'capsule' and 'fromto' in geom_el.attrib:
            fv  = parse_vec(geom_el.get('fromto'))
            p0  = np.array(fv[:3])
            p1  = np.array(fv[3:])
            if is_global_coord:
                p0 -= bpos; p1 -= bpos
            center = (p0 + p1) / 2.0
            diff   = p1 - p0
            length = float(np.linalg.norm(diff))
            radius = float(geom_el.get('size', '0.08'))
            if _PIPE_WALL > 0:      # 9-362: いまの半径から薄肉パイプの実効密度
                xml_density = geom_density
                geom_density = _PIPE_RHO * (1.0 - (1.0 - _PIPE_WALL / radius) ** 2) if _PIPE_WALL < radius else _PIPE_RHO
                _k = (round(radius, 5), round(length, 4))
                if len(_PIPE_SAID) < 12 and _k not in _PIPE_SAID:
                    _PIPE_SAID.add(_k)
                    print(f'[pipe] カプセル r {radius:.4f} m・長さ {length:.4f} m: 実効密度 {geom_density:.1f} kg/m³'
                          f'（ρ {_PIPE_RHO:.0f}・肉厚 {_PIPE_WALL * 1000:.1f} mm。XML の値 {xml_density:.1f} は使わない）', flush=True)
            m, Iperp, Iaxial = capsule_inertia(length, radius, geom_density)
            rot_axis, rot_angle = rot_y_to_vec(diff)
            return dict(type='capsule', material=_mat, center=center.tolist(), length=length,
                        radius=radius, rot_axis=rot_axis, rot_angle=rot_angle,
                        mass=m, Iperp=Iperp, Iaxial=Iaxial, p1=p1.tolist())

        elif gtype == 'sphere':
            radius  = float(geom_el.get('size', '0.25'))
            pos_raw = np.array(parse_vec(geom_el.get('pos', '0 0 0')))
            pos_loc = (pos_raw - bpos) if is_global_coord else pos_raw
            m, I    = sphere_inertia(radius, geom_density)
            return dict(type='sphere', material=_mat, center=pos_loc.tolist(), radius=radius, mass=m, I=I)

        elif gtype == 'box':
            sz      = [float(x) for x in geom_el.get('size', '1 1 1').split()]
            pos_raw = np.array(parse_vec(geom_el.get('pos', '0 0 0')))
            pos_loc = (pos_raw - bpos) if is_global_coord else pos_raw
            sx, sy, sz_v = sz[0], sz[1], sz[2]
            m   = geom_density * 8 * sx * sy * sz_v
            Ixx = m * (sy**2 + sz_v**2) / 12
            Iyy = m * (sx**2 + sz_v**2) / 12
            Izz = m * (sx**2 + sy**2)   / 12
            return dict(type='box', material=_mat, center=pos_loc.tolist(),
                        size=[2*sx, 2*sy, 2*sz_v], mass=m, Ixx=Ixx, Iyy=Iyy, Izz=Izz)

        return None

    def inertia9(shape):
        """Return 3x3 inertia as 9-element list (row-major)."""
        if shape is None:
            e = 1e-6
            return [e,0,0, 0,e,0, 0,0,e]
        t = shape['type']
        if t == 'capsule':
            Ip, Ia = shape['Iperp'], shape['Iaxial']
            if _CAPSULE_INERTIA_ROT and shape.get('p1') is not None:
                # Bug 107: 軸対称なので I = Ip·E + (Ia − Ip)·u uᵀ（u はカプセルの軸の単位ベクトル）
                u = np.asarray(shape['p1'], float) - np.asarray(shape['center'], float)
                n = float(np.linalg.norm(u))
                if n > 1e-12:
                    u = u / n
                    I = Ip * np.eye(3) + (Ia - Ip) * np.outer(u, u)
                    return [float(x) for x in I.flatten()]
            return [Ip,0,0, 0,Ia,0, 0,0,Ip]   # Y-axis capsule
        if t == 'sphere':
            I = shape['I']
            return [I,0,0, 0,I,0, 0,0,I]
        if t == 'box':
            return [shape['Ixx'],0,0, 0,shape['Iyy'],0, 0,0,shape['Izz']]
        e = 1e-6
        return [e,0,0, 0,e,0, 0,0,e]

    # Per-.body file joint ID counter (reset for each worldbody child).
    # Choreonoid requires explicit joint_id >= 0 on each non-root, non-fixed
    # link for Body::numJoints() and Body::joint(i) to work correctly.
    _joint_id_ctr = [0]

    def add_link(name, parent, jtype, jname, jaxis, jrange_deg,
                 translation, mass, com, inertia, shape, damping=None, velocity=None):
        if jtype in ('revolute', 'prismatic'):
            jid = _joint_id_ctr[0]
            _joint_id_ctr[0] += 1
        else:
            jid = -1
        links.append(dict(name=name, parent=parent, jtype=jtype, jname=jname,
                          jaxis=jaxis, jrange=jrange_deg, translation=translation,
                          mass=mass, com=com, inertia=inertia, shape=shape,
                          joint_id=jid, damping=damping, velocity=velocity))

    def process_one_joint(j_el, parent_name, child_name, translation,
                          mass, com, inr, shape):
        jtype_mj = j_el.get('type', 'hinge')
        jname    = j_el.get('name', f'{child_name}_joint')
        armature = float(j_el.get('armature', default_armature))
        joint_armatures[jname] = armature

        if jtype_mj == 'free':
            add_link(child_name, parent_name, 'free', jname,
                     None, None, translation, mass, com, inr, shape)
        elif jtype_mj == 'hinge':
            axis    = parse_vec(j_el.get('axis', '0 0 1'))
            rng_raw = [float(x) for x in j_el.get('range', '-180 180').split()]
            rng_deg = rng_raw if angle_is_degree else [math.degrees(r) for r in rng_raw]
            damping = float(j_el.get('damping', default_damping))
            vel_str = j_el.get('velocity', '0')
            velocity = float(vel_str) if float(vel_str) > 0 else None
            add_link(child_name, parent_name, 'revolute', jname,
                     axis, rng_deg, translation, mass, com, inr, shape,
                     damping=damping, velocity=velocity)
        elif jtype_mj in ('slide', 'prismatic'):
            axis    = parse_vec(j_el.get('axis', '1 0 0'))
            rng_raw = [float(x) for x in j_el.get('range', '-10 10').split()]
            damping = float(j_el.get('damping', default_damping))
            add_link(child_name, parent_name, 'prismatic', jname,
                     axis, rng_raw, translation, mass, com, inr, shape,
                     damping=damping)

    def process_body(body_el, parent_name, parent_global_pos=None):
        if parent_global_pos is None:
            parent_global_pos = np.zeros(3)

        bname      = body_el.get('name')
        body_order.append(bname)
        global_pos = np.array(parse_vec(body_el.get('pos', '0 0 0')))
        trans      = ((global_pos - parent_global_pos) if is_global_coord
                      else global_pos).tolist()

        shape = make_shape(body_el.find('geom'),
                           global_pos if is_global_coord else np.zeros(3))
        mass  = shape['mass'] if shape else 0.001
        com   = shape['center'] if shape else [0.0, 0.0, 0.0]
        inr   = inertia9(shape)
        explicit = _read_inertial(body_el)          # 段1b（9-83）: 明示された合計慣性が優先
        if explicit is not None:
            mass, com, inr = explicit

        joint_els = body_el.findall('joint')

        if not joint_els:
            add_link(bname, parent_name, 'fixed', None,
                     None, None, trans, mass, com, inr, shape)
            last_name = bname
        elif len(joint_els) == 1:
            process_one_joint(joint_els[0], parent_name, bname,
                              trans, mass, com, inr, shape)
            last_name = bname
        else:
            # Multi-joint body (e.g. cube with 2 slide joints).
            # When this body is the tree root (parent_name is None), insert a
            # fixed dummy root so all prismatic/revolute joints are counted in
            # body.numJoints regardless of Choreonoid's root-joint convention.
            if parent_name is None:
                fixed_root_name = f'{bname}_fixed_root'
                add_link(fixed_root_name, None, 'fixed', None,
                         None, None, trans, 0.001, [0.0,0.0,0.0],
                         inertia9(None), None)
                prev = fixed_root_name
                first_child_trans = [0.0, 0.0, 0.0]
            else:
                prev = parent_name
                first_child_trans = trans
            for idx, j_el in enumerate(joint_els):
                if idx < len(joint_els) - 1:
                    vname = f'{bname}_virt{idx}'
                    process_one_joint(j_el, prev, vname,
                                      first_child_trans if idx == 0 else [0.0,0.0,0.0],
                                      0.001, [0.0,0.0,0.0],
                                      inertia9(None), None)
                    prev = vname
                else:
                    process_one_joint(j_el, prev, bname,
                                      [0.0,0.0,0.0],
                                      mass, com, inr, shape)
            last_name = bname

        for child in body_el.findall('body'):
            process_body(child, last_name,
                         global_pos if is_global_coord else np.zeros(3))

    # ---- Serialize helper -----------------------------------------------
    def fv(v, prec=8):
        return '[ ' + ', '.join(f'{x:.{prec}g}' for x in v) + ' ]'

    # 関節・リンクの見分けをつけやすくするための固定パレット（リンクごとに
    # 巡回して割り当てる）。tripo系のように全関節が同軸で、実行中に隣接
    # リンクが一直線に見えて関節数を誤認しやすい形態のデバッグ目的。
    LINK_COLOR_PALETTE = [
        (0.90, 0.10, 0.10),  # red
        (0.10, 0.55, 0.95),  # blue
        (0.15, 0.75, 0.20),  # green
        (0.95, 0.60, 0.05),  # orange
        (0.65, 0.20, 0.85),  # purple
        (0.95, 0.85, 0.10),  # yellow
        (0.10, 0.80, 0.75),  # teal
        (0.90, 0.30, 0.60),  # pink
    ]

    def serialize_links_to_yaml(links_list, root_name, body_name, is_robot=False):
        out = [
            'format: ChoreonoidBody',
            'format_version: 2.0',
            'angle_unit: degree',
            f'name: {body_name}',
            f'root_link: "{root_name}"',
            'links:',
        ]
        color_idx = 0
        # ⭐ 見た目を元のメッシュにする（画面で見るときだけ。`visual_mesh.py`、2026-10-05）
        from khrylib.rl.envs.common.visual_mesh import visual_dae_for
        # ⭐ デモ用（2026-10-05）: 見えなくする物体（物理には残す）と、目標の印（見た目だけ）。どちらも既定は無効
        _hide = body_name in [b for b in os.environ.get('CNOID_HIDE_BODIES', '').split(',') if b]
        _mark = os.environ.get('CNOID_TARGET_MARK')

        def _collision_only(start):
            """`out[start:]`（Shape 1 つ）を当たり判定専用（Collision）に包む。物理は変わらず、見えなくなる。"""
            shape_lines = ['    ' + ln for ln in out[start:]]
            del out[start:]
            out.extend(['      -', '        type: Collision', '        elements:'] + shape_lines)
        for li, lk in enumerate(links_list):
            out.append('  -')
            out.append(f'    name: "{lk["name"]}"')
            if lk['parent'] is not None:
                out.append(f'    parent: "{lk["parent"]}"')
            if lk['jname']:
                out.append(f'    joint_name: {lk["jname"]}')
            out.append(f'    joint_type: {lk["jtype"]}')
            if lk.get('joint_id', -1) >= 0:
                out.append(f'    joint_id: {lk["joint_id"]}')
            if lk['jaxis'] is not None:
                out.append(f'    joint_axis: {fv(lk["jaxis"], 6)}')
            if lk['jrange'] is not None:
                out.append(f'    joint_range: {fv(lk["jrange"], 6)}')
            if lk.get('damping') is not None:
                out.append(f'    joint_damping: {lk["damping"]:.6g}')
            if lk.get('velocity') is not None:
                out.append(f'    joint_velocity: {lk["velocity"]:.6g}')
            out.append(f'    translation: {fv(lk["translation"])}')
            out.append(f'    mass: {lk["mass"]:.6g}')
            out.append(f'    center_of_mass: {fv(lk["com"])}')
            m = lk['inertia']
            out.append( '    inertia: [')
            out.append(f'      {m[0]:.6g}, {m[1]:.6g}, {m[2]:.6g},')
            out.append(f'      {m[3]:.6g}, {m[4]:.6g}, {m[5]:.6g},')
            out.append(f'      {m[6]:.6g}, {m[7]:.6g}, {m[8]:.6g} ]')
            shape = lk['shape']
            # ⭐ リンク単位の物理材質。`elements:` より前、リンク直下に書く
            #   （`StdBodyLoader.cpp` の `node->read("material", symbol)` → `link->setMaterial()`）。
            if shape and shape.get('material'):
                out.append(f'    material: {shape["material"]}')
            dae = None
            if shape and is_robot and shape['type'] == 'capsule':
                kids = [k2 for k2 in links_list if k2['parent'] == lk['name']]
                dae = visual_dae_for(li, kids[0]['translation'] if kids else shape.get('p1'))
            if shape:
                st = shape['type']
                cx, cy, cz = shape['center']
                out.append('    elements:')
                _shape_at = len(out)          # ⭐ dae があればここから先をカプセルの当たり判定専用に包む
                out.append('      -')
                out.append('        type: Shape')
                out.append(f'        translation: [ {cx:.6g}, {cy:.6g}, {cz:.6g} ]')
                if st == 'capsule':
                    ax, ay, az = shape['rot_axis']
                    ang = shape['rot_angle']
                    if abs(ang) > 0.01:
                        out.append(f'        rotation: [ {ax:.6g}, {ay:.6g}, {az:.6g}, {ang:.4g} ]')
                    r, h = shape['radius'], shape['length']
                    out.append(f'        geometry: {{ type: Capsule, radius: {r:.6g}, height: {h:.6g} }}')
                elif st == 'sphere':
                    out.append(f'        geometry: {{ type: Sphere, radius: {shape["radius"]:.6g} }}')
                elif st == 'box':
                    out.append(f'        geometry: {{ type: Box, size: {fv(shape["size"], 6)} }}')
                cr, cg, cb = LINK_COLOR_PALETTE[color_idx % len(LINK_COLOR_PALETTE)]
                color_idx += 1
                out.append('        appearance:')
                out.append('          material:')
                out.append(f'            diffuseColor: [ {cr:.3g}, {cg:.3g}, {cb:.3g} ]')
                if _hide:
                    _collision_only(_shape_at)
                if dae is not None:
                    # ⭐ カプセルは当たり判定専用（Collision）、見た目は元のメッシュ（Visual）。物理は変わらない
                    _collision_only(_shape_at)
                    out += ['      -', '        type: Visual', '        elements:',
                            '          -', '            type: Resource', f'            uri: "{dae}"']
                # ルートリンク（土台の球）は隣接リンクに埋もれて見えにくいため、
                # 衝突・質量に影響しない見た目専用（type: Visual）の一回り
                # 大きい球を重ねて視認性を上げる。物理には一切影響しない。
                if lk['name'] == root_name and lk['parent'] is None and st == 'sphere' and is_robot \
                        and os.environ.get('CNOID_VISUAL_MESHES'):
                    # ⭐ メッシュ表示のときは取り付け用の球を見せない（台座のメッシュに重なる）。当たり判定は残す
                    _collision_only(_shape_at)
                elif lk['name'] == root_name and lk['parent'] is None and st == 'sphere':
                    marker_r = shape['radius'] * 1.4
                    out.append('      -')
                    out.append('        type: Visual')
                    out.append(f'        translation: [ {cx:.6g}, {cy:.6g}, {cz:.6g} ]')
                    out.append('        shape:')
                    out.append(f'          geometry: {{ type: Sphere, radius: {marker_r:.6g} }}')
                    out.append('          appearance:')
                    out.append('            material:')
                    out.append(f'              diffuseColor: [ {cr:.3g}, {cg:.3g}, {cb:.3g} ]')
                if _mark and is_robot and lk['name'] == root_name and lk['parent'] is None:
                    # ⭐ 目標の印（2026-10-05、デモ用）。**当たり判定も質量も無い、見た目だけの球**を
                    #   固定されたルートリンクに付ける → 目標の位置で宙に浮いたまま動かない。
                    #   ⚠️ 新しい body を足すとシミュレーションの状態の並びが変わりうるので避けた
                    tx, ty, tz = (float(v) for v in _mark.split(','))
                    rx, ry, rz = lk['translation']
                    # ⭐ 2026-11-06: CNOID_TARGET_MARK_SHAPE=star で、鉛直に立った金色の星（厚み 0.2 R の押し出し、面は ±y を向く）。
                    #   大きさは CNOID_TARGET_MARK_SIZE（球の半径・星の外の半径、既定 0.04 m）。既定は今までの球
                    _size = float(os.environ.get('CNOID_TARGET_MARK_SIZE', '0.04'))
                    if os.environ.get('CNOID_TARGET_MARK_SHAPE', 'sphere') == 'star':
                        _pts = []
                        for _k in range(11):   # 外と内を交互に 10 点、最後に最初の点へ戻して閉じる
                            _r = _size if _k % 2 == 0 else 0.4 * _size
                            _a = np.pi / 2 + np.pi * (_k % 10) / 5
                            _pts += [_r * np.cos(_a), _r * np.sin(_a)]   # 押し出しの断面は (x, z)
                        _geom = ('{ type: Extrusion, crossSection: [ ' + ', '.join(f'{v:.5g}' for v in _pts) + ' ], '
                                 f'spine: [ 0, {-0.1 * _size:.5g}, 0, 0, {0.1 * _size:.5g}, 0 ] }}')
                        _diff, _emis = '[ 1.0, 0.82, 0.1 ]', '[ 0.7, 0.5, 0.0 ]'
                    else:
                        _geom = f'{{ type: Sphere, radius: {_size:.5g} }}'
                        _diff, _emis = '[ 1.0, 0.62, 0.0 ]', '[ 0.6, 0.35, 0.0 ]'
                    out += ['      -', '        type: Visual',
                            f'        translation: [ {tx - rx:.6g}, {ty - ry:.6g}, {tz - rz:.6g} ]',
                            '        shape:', f'          geometry: {_geom}',
                            '          appearance:', '            material:',
                            f'              diffuseColor: {_diff}',
                            f'              emissiveColor: {_emis}']
                    # ⭐ 2026-12-01: CNOID_TARGET_MARK_POLE=<半径 m> で、印の中心から床（z = 0）まで鉛直の細い柱を立てる
                    #   （見た目だけ。印を腕より上に浮かせたとき、目標の水平位置を床まで示す。ユーザー「球の中心から真下に細い柱」）。
                    #   Choreonoid の Cylinder は軸が y なので x 軸まわりに 90° 回して鉛直にする。未設定なら出さない
                    _pole = os.environ.get('CNOID_TARGET_MARK_POLE')
                    if _pole and tz > 0:
                        out += ['      -', '        type: Visual',
                                f'        translation: [ {tx - rx:.6g}, {ty - ry:.6g}, {tz / 2 - rz:.6g} ]',
                                '        rotation: [ 1, 0, 0, 90 ]',
                                '        shape:',
                                f'          geometry: {{ type: Cylinder, radius: {float(_pole):.5g}, height: {tz:.6g} }}',
                                '          appearance:', '            material:',
                                f'              diffuseColor: {_diff}',
                                f'              emissiveColor: {_emis}']
        return '\n'.join(out) + '\n'

    # Process each top-level worldbody child as its own independent .body file.
    # Each child becomes the root of its BodyItem — no shared "world" wrapper —
    # so Choreonoid never encounters a non-root FreeJoint (which triggers the
    # "all link position recording" dialog and breaks headless operation).
    all_body_defs = []      # list of (item_name, yaml_str)
    all_body_order = []
    all_armatures = {}

    for body_idx, child_el in enumerate(tree.findall('worldbody/body')):
        links.clear()
        body_order.clear()
        joint_armatures.clear()
        _joint_id_ctr[0] = 0

        process_body(child_el, None, np.zeros(3))

        root_name = links[0]['name']
        # Each BodyItem needs a unique Choreonoid body name for findSimulationBody().
        # Robot (first child) keeps robot_name; extras use their XML name attribute.
        if body_idx == 0:
            body_name = robot_name
        else:
            body_name = child_el.get('name', f'extra_{body_idx}')
        yaml_str = serialize_links_to_yaml(links, root_name, body_name, is_robot=(body_idx == 0))
        all_body_defs.append((body_name, yaml_str))
        all_body_order.extend(body_order)
        all_armatures.update(joint_armatures)

    return all_body_defs, all_body_order, actuators, timestep, all_armatures


# ---------------------------------------------------------------------------
# State extraction helpers
# ---------------------------------------------------------------------------

def _capsule_axis(rot_str):
    """`.body` のカプセルの `rotation: [ax, ay, az, 角度(度)]` から、カプセルの軸（ローカル Y を回した向き）を返す。

    ⭐ Bug 81（2026-10-26）: 軸と角度から回転行列を作って Y 軸を回す（ロドリゲスの式）。
    rotation が無ければ Y 軸のまま（書く側は角度 0.01° 以下を省く）。
    """
    y = np.array([0.0, 1.0, 0.0])
    if not rot_str:
        return y
    v = [float(x) for x in rot_str.split(',')]
    k = np.array(v[:3], dtype=float)
    n = np.linalg.norm(k)
    if n < 1e-12:
        return y
    k /= n
    th = math.radians(v[3])
    return (y * math.cos(th) + np.cross(k, y) * math.sin(th)
            + k * float(np.dot(k, y)) * (1.0 - math.cos(th)))


def _rot_to_quat_wxyz(R):
    R = np.asarray(R)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return [w, x, y, z]


def _quat_wxyz_to_rot(quat):
    w, x, y, z = quat
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-w*z),   2*(x*z+w*y)],
        [  2*(x*y+w*z), 1-2*(x*x+z*z),   2*(y*z-w*x)],
        [  2*(x*z-w*y),   2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def _get_model_info(sim_body_list, actuators_map, timestep):
    """Build combined model info from a list of SimulationBodies (robot first)."""
    body_names     = []
    jnt_qposadr    = []
    body_jntadr_all = []
    body_jntnum_all = []
    nq_total       = 0
    nv_total       = 0
    njoints_total  = 0

    for sim_body in sim_body_list:
        b       = sim_body.body()
        njoints = b.numJoints
        nlinks  = b.numLinks
        root    = b.rootLink
        is_floating  = (root.jointType == root.FreeJoint)
        qpos_offset  = 7 if is_floating else 0

        body_names += [b.link(i).name for i in range(nlinks)]

        # Absolute qpos indices for this body's non-free joints
        qpos_joint_start = nq_total + qpos_offset
        jnt_qposadr += list(range(qpos_joint_start, qpos_joint_start + njoints))

        joint_name_to_local = {b.joint(i).jointName: i for i in range(njoints)}
        for li in range(nlinks):
            lk    = b.link(li)
            jname = lk.jointName if hasattr(lk, 'jointName') else lk.name
            if jname in joint_name_to_local:
                body_jntadr_all.append(njoints_total + joint_name_to_local[jname])
                body_jntnum_all.append(1)
            else:
                body_jntadr_all.append(-1)
                body_jntnum_all.append(0)

        nq_total      += qpos_offset + njoints
        nv_total      += (6 if is_floating else 0) + njoints
        njoints_total += njoints

    actuator_names = [v['name'] for v in actuators_map.values()]
    ctrlrange      = [v['ctrlrange'] for v in actuators_map.values()]

    # Build init_qpos from actual body positions (not zeros).
    # Floating bodies (cube etc.) carry real world poses that must be preserved.
    init_qpos = []
    init_qvel = []
    for sim_body in sim_body_list:
        b    = sim_body.body()
        root = b.rootLink
        is_floating = (root.jointType == root.FreeJoint)
        if is_floating:
            p    = list(root.translation)
            quat = _rot_to_quat_wxyz(np.asarray(root.rotation))
            init_qpos += p + list(quat)
            init_qvel += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for i in range(b.numJoints):
            init_qpos.append(b.joint(i).q)
            init_qvel.append(0.0)

    return {
        'nq': nq_total, 'nv': nv_total, 'timestep': timestep,
        'actuator_names': actuator_names, 'ctrlrange': ctrlrange,
        'body_names': body_names,
        'body_jntadr': body_jntadr_all, 'body_jntnum': body_jntnum_all,
        'jnt_qposadr': jnt_qposadr,
        'init_qpos': init_qpos, 'init_qvel': init_qvel,
    }


def _get_state_dict(sim_body_entries):
    """
    sim_body_entries: list of (sim_body, is_floating) — robot first, extras after.
    Returns combined qpos/qvel/body_xpos/body_xmat across all bodies.
    """
    qpos, qvel = [], []
    body_xpos, body_xmat = {}, {}
    n_nonfree_joints = 0

    for (sim_body, is_floating) in sim_body_entries:
        b    = sim_body.body()
        root = b.rootLink

        if is_floating:
            p    = root.translation
            quat = _rot_to_quat_wxyz(np.asarray(root.rotation))
            qpos += list(p) + quat
            qvel += list(root.v) + list(root.w)

        for i in range(b.numJoints):
            j = b.joint(i)
            qpos.append(j.q)
            qvel.append(j.dq)

        n_nonfree_joints += b.numJoints

        for i in range(b.numLinks):
            lk = b.link(i)
            body_xpos[lk.name] = list(lk.translation)
            body_xmat[lk.name] = np.asarray(lk.rotation).flatten().tolist()

    return {
        'qpos': qpos, 'qvel': qvel,
        'body_xpos': body_xpos, 'body_xmat': body_xmat,
        'ctrl': [0.0] * n_nonfree_joints,
    }


def _set_state(sim_body_entries, qpos, qvel):
    """
    sim_body_entries: list of (sim_body, is_floating) — robot first.
    qpos/qvel: combined arrays covering all bodies in order.
    """
    qpos_off = 0
    qvel_off = 0
    for (sim_body, is_floating) in sim_body_entries:
        b       = sim_body.body()
        root    = b.rootLink
        njoints = b.numJoints

        if is_floating:
            root.setTranslation(qpos[qpos_off:qpos_off+3])
            root.setRotation(_quat_wxyz_to_rot(qpos[qpos_off+3:qpos_off+7]))
            root.v = np.array(qvel[qvel_off:qvel_off+3])
            root.w = np.array(qvel[qvel_off+3:qvel_off+6])
            qpos_off += 7
            qvel_off += 6

        for i in range(njoints):
            j     = b.joint(i)
            j.q   = qpos[qpos_off + i]
            j.dq  = qvel[qvel_off + i]

        qpos_off += njoints
        qvel_off += njoints
        b.calcForwardKinematics()


# ---------------------------------------------------------------------------
# Choreonoid simulation world (one instance per ChoreonoidEnv)
# ---------------------------------------------------------------------------

_CTRL_CLIP = bool(os.environ.get('CNOID_CTRL_CLIP'))   # 9-241・Bug 60
_HINGE_DAMP_TORQUE = bool(os.environ.get('CNOID_HINGE_DAMP_TORQUE'))   # 9-244・Bug 61
_HINGE_DAMP_SAID = False
_JOINT_MAX_VEL = float(os.environ.get('CNOID_JOINT_MAX_VEL') or 0)   # 9-245
# ⭐ 2026-11-28（系譜 9-367）: 同じモーターで減速比だけを変える想定で、関節の速度の上限を減速比に反比例させる。
#   `CNOID_JOINT_MAX_VEL_GEAR_REF=150` のとき、関節ごとの上限 = CNOID_JOINT_MAX_VEL × 150 / その関節のギア比（ギア比 150 で今の 3.1416）。
#   回転子の慣性 ∝ ギア比²（cfg の armature_ref_gear、9-361）とセットで使う。既定（未指定）は全関節で同じ上限のまま
_JOINT_MAX_VEL_GEAR_REF = float(os.environ.get('CNOID_JOINT_MAX_VEL_GEAR_REF') or 0)
_VCAP_GEAR_SAID = False
# ⭐ Bug 65: 速度だけ切ると、その tick の位置は切る前の速度で進んでいる（半陰的オイラー）。実効の最高速度が
#   上限 ＋ トルク÷慣性×Δt になり、ギア比と慣性（＝形）で変わる。STRICT では位置も上限の速さで進め直す（既定は旧動作）
_JOINT_MAX_VEL_STRICT = bool(os.environ.get('CNOID_JOINT_MAX_VEL_STRICT'))
# ⭐ 2026-11-16 Bug 106（系譜 9-350）: 速度の上限は tick の後で切るので、その tick の接触は上限を超えた腕の速さで解かれ、
#   対象は切る前の速さで押される（押しの打つ瞬間はほぼ必ず上限超え）。`CNOID_JOINT_MAX_VEL_PRETICK=1` のときだけ、
#   tick の前にモータのトルクを、そのトルクだけでは上限を超えない大きさ（回転子の慣性 J で見積もる）まで絞る。
#   後で切る処理は安全弁として残す（重力・関節の連動・接触で超える分）。既定は従来どおり
_JOINT_MAX_VEL_PRETICK = bool(os.environ.get('CNOID_JOINT_MAX_VEL_PRETICK'))
# ⭐ 2026-11-16 Bug 107（系譜 9-350）: 変換器はカプセルの慣性を常にローカル Y 向きとして書いていた（形は回していた）。
#   `CNOID_CAPSULE_INERTIA_ROT=1` のときだけ、カプセルの軸の向きに合わせて回す。既定は従来どおり
_CAPSULE_INERTIA_ROT = bool(os.environ.get('CNOID_CAPSULE_INERTIA_ROT'))
_VCAP_SAID = False
if _CTRL_CLIP:
    print('[choreonoid] ⭐ 制御入力を ctrlrange で切る（CNOID_CTRL_CLIP、Bug 60）', flush=True)
# ⭐ Bug 64: `tickRequest(True)` は sim スレッドが要求の旗を下ろした時点（＝step の**開始**）で戻る。
#   ⛔ step の計算と並行して Python が状態を読み書きしていた（同じ入力で軌跡が最大 157 mm ばらつく）。
#   ⭐ `currentFrame` は step の**最後**で増えるので、増えるまで待つ（`CNOID_TICK_SYNC`、既定は旧動作）
_TICK_SYNC = bool(os.environ.get('CNOID_TICK_SYNC'))
if _TICK_SYNC:
    print('[choreonoid] ⭐ tick の完了を待ってから状態を読み書きする（CNOID_TICK_SYNC、Bug 64）', flush=True)
# ⭐ Bug 68（系譜 9-262）: 物理の刻みだけを K 分割する（制御の間隔 timestep×frame_skip は変えない）。
#   公式の推奨は刻み 1 ms 程度（choreonoid.org「シミュレーションプロジェクトの作成」）、XML は 10 ms。既定 1＝従来どおり
_SUBSTEPS = max(1, int(os.environ.get('CNOID_SUBSTEPS') or 1))
# ⭐ Bug 85（系譜 9-327）: 可動域を「物理の後に角度を端へ書き戻す」で掛けると、接触ソルバが端の反力を知らず、
#   端にある関節のリンクを床へ押し付けると沈み続ける（1/5 の部品の腕で 30 step −29 mm）。`CNOID_JOINT_LIMIT_TORQUE=1` のときだけ、
#   腕の回転関節（armature > 0）は端を越えた分にばねと減衰のトルクを物理の前に足す（接触と同じ動力学の中で解かれる）。
#   強さは armature J と 1 tick の Δt から: ばね k = J·(W/Δt)²、減衰 c = 2·J·(W/Δt)（臨界、陽に掛けて発散しない W = 0.5）。
#   書き戻しは、端を `CNOID_JOINT_LIMIT_SLACK`（度、既定 10）越えたときの安全弁だけにする。⚠️ 既定（指定なし）では従来どおり
_JOINT_LIMIT_TORQUE = bool(os.environ.get('CNOID_JOINT_LIMIT_TORQUE'))
_JOINT_LIMIT_SLACK = math.radians(float(os.environ.get('CNOID_JOINT_LIMIT_SLACK') or 10.0))
_JOINT_LIMIT_W = 0.5
_JLT_SAID = False
# ⭐ 系譜 9-332（軸6 の sim to real のずれ、スケール表 §3.2 の ① ②）: 既定（指定なし）では従来どおり。
#   `CNOID_ACT_DELAY=k`: 腕への指令を k 制御 step 遅らせる（XL430 の 1 制御周期の遅れ、9-321・Open Ant）。話の頭の k step は指令 0。
#   `CNOID_JOINT_FRICTION=f`: 腕の回転関節（減衰をトルクで掛ける関節）に摩擦のトルク −f·clip(q̇/v_s, ±1) を tick ごとに足す [N·m]。
#     速さ v_s（`CNOID_JOINT_FRICTION_VS`、既定 0.05 rad/s）以下は直線にする（陽に掛けた符号の摩擦は速さ 0 の付近で行き来するため）。
#     直線部の傾き f/v_s は減衰と同じ形で、1 tick で安定する条件は (f/v_s)·Δt / J < 2（f 0.1・v_s 0.05・Δt 0.0025・J 0.008 で 0.6）
_ACT_DELAY = max(0, int(os.environ.get('CNOID_ACT_DELAY') or 0))
_JOINT_FRICTION = float(os.environ.get('CNOID_JOINT_FRICTION') or 0.0)
_JOINT_FRICTION_VS = float(os.environ.get('CNOID_JOINT_FRICTION_VS') or 0.05)
if _ACT_DELAY:
    print(f'[choreonoid] ⭐ 腕への指令を {_ACT_DELAY} 制御 step 遅らせる（CNOID_ACT_DELAY、系譜 9-332）', flush=True)
_FRICTION_SAID = False
# ⭐ 2026-11-08（系譜 9-342、四脚の実物とのずれ）: `CNOID_TORQUE_SPEED=ω0` [rad/s] で DC モータのトルクと速さの直線の特性を掛ける。
#   回っている向きにトルクを出すときだけ、上限を 停動トルク × max(0, 1 − |q̇|/ω0) に下げる（停動トルク ＝ |gear| × ctrlrange の上限）。
#   止める向き（ブレーキ）は停動トルクまで。tick ごとに掛ける。⚠️ 既定（指定なし）では従来どおり（速さによらず停動トルクまで出せる）
_TORQUE_SPEED = float(os.environ.get('CNOID_TORQUE_SPEED') or 0.0)
_TS_SAID = False
# ⭐ 2026-11-19（系譜 9-354、第2層に正解を持たせる課題）: `CNOID_CUBE_SPRING_K=k` [N/m] で、押しの箱のスライド 1 本に、
#   自然長へ引き戻すばね −k·(q − q0) を掛ける。⚠️ 既定（指定なし）では従来どおり（ばね無し）。
#   向きは `CNOID_CUBE_SPRING_AXIS`（y＝`cube_slide2`〔既定〕、x＝`cube_slide`）。既定が y なのは、縦型で x のばねは
#   まっすぐな腕がトルクなしで保てて第2層の正解が置けないため（系譜 9-354、11-19 ユーザー「全部いいよ」）。自然長 q0 は**各話の初期位置**
#   （`set_state`＝話の頭の `reset_state` のたびに取り直す。初期位置のくじ ±0.1 でばねが最初から効かないように。11-19 ユーザー）。
#   変換器は XML の `stiffness` を読まず、Choreonoid（AIST）は受動の関節の力を無視するので（減衰と同じ。`_joint_decay`）、
#   減衰と同じく tick の後に速度へ入れる: q̇ ← q̇ − (k/m)·(q − q0)·Δt（m は箱の body の総質量。減衰の b/m と同じ m）。
#   1 tick で安定する条件は √(k/m)·Δt < 2
_CUBE_SPRING_K = float(os.environ.get('CNOID_CUBE_SPRING_K') or 0.0)
_CUBE_SPRING_JOINT = {'x': 'cube_slide', 'y': 'cube_slide2'}[(os.environ.get('CNOID_CUBE_SPRING_AXIS') or 'y').strip().lower()]
_SPRING_SAID = False
# ⭐ 9-362（2026-11-27、ユーザー「これをしたほうがいいならやって」）: `CNOID_PIPE_WALL`（肉厚 m、例 0.002）を与えると、カプセルの密度を
#   **そのリンクのいまの半径** r から薄肉パイプの実効密度 ρ(1 − (1 − t/r)²) で計算する（ρ は `CNOID_PIPE_RHO`、既定 2700 kg/m³ ＝ アルミ A6061）。
#   ⛔ 従来（未設定）は XML の default の density（`make_realistic_density_xml.py` が**初期の半径の平均**から 1 回だけ出した値）を全リンク・全設計に使う。
#     太さを学習すると質量が r² で増え、肉厚 2 mm のパイプ（質量 ∝ ほぼ r）と食い違う（r 0.10 m で約 2.7 倍重い）。
#   式は 9-126・9-246 と同じで、評価する半径だけが違う。慣性の式（Bug 110）は変えない。カプセル以外（台座の球・箱）には効かない。
_PIPE_WALL = float(os.environ.get('CNOID_PIPE_WALL') or 0.0)
_PIPE_RHO = float(os.environ.get('CNOID_PIPE_RHO') or 2700.0)
_PIPE_SAID = set()

class ChoreonoidSimWorld:
    def __init__(self):
        self.world_item        = None
        self.sim_item          = None
        self.body_items        = {}   # insertion-ordered: 'robot' first
        self.sim_bodies        = {}
        self._sim_body_entries = []   # [(sim_body, is_floating), ...] robot first
        self.actuators_map     = {}
        self.frame_skip        = 4
        self.is_running        = False
        self._timestep         = 0.01
        # Choreonoid AIST ignores joint_damping and joint_range (revolute) under
        # sustained torque/momentum, for EVERY body (not just "extra" ones — this
        # used to be scoped to extra bodies only, missing the robot's own arm
        # joints; see タスク設計と報酬関数.md / 進捗.md 2026-07-01 知見). Both are
        # enforced explicitly in step() using these caches.
        self._joint_damping = {}  # {(body_key, joint_name): damping_Ns_per_m}
        self._joint_limits  = {}  # {(body_key, joint_name): (lower_rad, upper_rad)}
        self._joint_decay            = []  # [(joint_obj, decay_factor)] cached for step()
        self._cube_spring            = []  # [[joint_obj, k/m, 自然長 q0]]（9-354、CNOID_CUBE_SPRING_K のときだけ）
        self._joint_limits_compiled  = []  # [(body_obj, joint_obj, lower_rad, upper_rad)]
        self._setup_world()

    def _build_sim_body_entries(self):
        entries = []
        for sb in self.sim_bodies.values():
            b           = sb.body()
            is_floating = (b.rootLink.jointType == b.rootLink.FreeJoint)
            entries.append((sb, is_floating))
        self._sim_body_entries = entries
        # Pre-compute (joint_obj, decay_factor) / (body, joint_obj, lower, upper)
        # for ALL bodies (including the robot itself) to avoid per-tick API overhead.
        decay      = []
        spring     = []   # 9-354: [(joint, k/m, 名前, m)]
        hinge_damp = []
        limits     = []
        vel_limits = []
        vel_gear_log = []   # 9-367: (関節, ギア比, 上限)
        vcap_strict = []
        arm_lim = set()
        for entry_idx, (sb, _) in enumerate(entries):
            body_key = 'robot' if entry_idx == 0 else f'extra_{entry_idx - 1}'
            eb = sb.body()
            total_m = max(1e-6, sum(eb.link(k).m for k in range(eb.numLinks)))
            for j_idx in range(eb.numJoints):
                j = eb.joint(j_idx)
                dq = self._joint_damping.get((body_key, j.jointName), 0.0)
                # ⭐ 9-244（Bug 61）: 回転関節の減衰を「速度 × exp(−b/総質量·dt)」で掛けると、減衰の強さが腕の総質量で決まる
                #   （軽い腕で MuJoCo の 9〜23 倍、実寸密度の腕で 0.24 倍）。`CNOID_HINGE_DAMP_TORQUE=1` のときは
                #   MuJoCo と同じ「トルク −b·q̇」で掛ける（腕の回転関節だけ。対象のスライドは b/m のままで正しい）
                if dq > 0 and _HINGE_DAMP_TORQUE and entry_idx == 0 and self._joint_limits.get((body_key, j.jointName)) is not None \
                        and j.isRevoluteJoint():
                    hinge_damp.append((j, dq))
                elif dq > 0:
                    decay.append((j, math.exp(-dq / total_m * self._timestep)))
                if _CUBE_SPRING_K > 0 and entry_idx > 0 and j.jointName == _CUBE_SPRING_JOINT:
                    spring.append((j, _CUBE_SPRING_K / total_m, j.jointName, total_m))   # 9-354
                rng = self._joint_limits.get((body_key, j.jointName))
                if rng is not None:
                    limits.append((eb, j, rng[0], rng[1]))
                    if entry_idx == 0:
                        arm_lim.add(id(j))       # Bug 85 の CNOID_JOINT_LIMIT_TORQUE が腕の関節を見分ける印
                vel = self._joint_vel_limits.get((body_key, j.jointName))
                # ⭐ 9-245: 腕の回転関節に実在アクチュエータの定格速度で上限を掛ける（`CNOID_JOINT_MAX_VEL` [rad/s]、既定は掛けない）。
                #   減衰を MuJoCo と同じにしたら（Bug 61）、44 g の腕に 400 N·m で最高速度が ギア÷b ＝ 最大 400 rad/s になり、
                #   NaN・リンクの重なり・素通りが出た。トルクを ±1 で切る（Bug 60）のと同じ「実在の飽和」
                if vel is None and _JOINT_MAX_VEL and entry_idx == 0 and j.isRevoluteJoint():
                    vel = _JOINT_MAX_VEL
                    if _JOINT_MAX_VEL_GEAR_REF > 0:   # 9-367: 減速比に反比例
                        _g = abs(float((self.actuators_map.get(j.jointName) or {}).get('gear', 0.0)))
                        if _g > 0:
                            vel = _JOINT_MAX_VEL * _JOINT_MAX_VEL_GEAR_REF / _g
                            vel_gear_log.append((j.jointName, round(_g, 2), round(vel, 4)))
                    if _JOINT_MAX_VEL_STRICT:
                        vcap_strict.append(j)
                if vel is not None:
                    vel_limits.append((eb, j, vel))
        # ⭐ 壁反射用にパックの body と slide 関節を掴む（9-176）
        #   ⭐ あわせて腕の body も掴む（9-184。腕の壁貫通を塞ぐため）
        self._puck_joints = None
        self._puck_body = None
        self._arm_body = entries[0][0].body() if entries else None
        # ⚠️⚠️ **末端リンクには子が無いので「親→子の原点」では本体が抜ける**（2026-09-27 に実測）。
        #   ⭐ **測定と同じ「原点 → 原点 + R·bone_offset」にそろえる**ため、
        #     `robot.bodies` の bone_offset をリンク名で引けるようにしておく。
        # ⭐ `.body` から拾ったカプセル本体を **sim のリンク名で引けるように詰め替える**。
        #   ⚠️ `_link_caps` の鍵は (body_key, joint_name)。腕は body_key='robot'。
        self._arm_caps = {}
        if self._arm_body is not None:
            eb0 = self._arm_body
            for k in range(eb0.numJoints):
                j = eb0.joint(k)
                c = self._link_caps.get(('robot', j.jointName))
                if c is not None:
                    self._arm_caps[j.name] = c
            if os.environ.get('HOCKEY_ARM_BLOCK'):
                print(f'[choreonoid] 腕のカプセル本体: {len(self._arm_caps)} / '
                      f'{eb0.numLinks} リンクを捕捉'
                      + ('（向きは軸と角度で読む、Bug 81）'
                         if os.environ.get('HOCKEY_ARM_BLOCK') == '3d_axis' else ''), flush=True)
        self._arm_block = bool(os.environ.get('HOCKEY_ARM_BLOCK'))
        self._arm_last_free = None
        if self._arm_block and getattr(self, '_wall_boxes', None):
            print(f'[choreonoid] 腕の壁貫通を塞ぐ: 有効'
                  f'（リンク {self._arm_body.numLinks} 本 / 箱 {len(self._wall_boxes)} 個 / '
                  f'掃過 {self._ARM_SWEEP} 点 / 判定 {len(self._arm_wall_boxes[0][1])} 次元）', flush=True)
        if getattr(self, '_wall_boxes', None):
            for sb, _ in entries:
                eb = sb.body()
                names = [eb.joint(k).jointName for k in range(eb.numJoints)]
                if 'cube_slide' in names and 'cube_slide2' in names:
                    self._puck_body = eb
                    self._puck_joints = (eb.joint(names.index('cube_slide')),
                                         eb.joint(names.index('cube_slide2')))
                    # ⚠️ **link(0) は `cube_fixed_root` で動かない。**
                    #   ⭐ 実体は末端リンク（`cube`）。2026-09-26 にここを読み違えて反射が発火しなかった
                    #   ＝ 9-174 の型④（別のものを測っていた）を再発防止を書いた直後に自分で踏んだ。
                    self._puck_link = eb.link(eb.numLinks - 1)
                    lnames = [eb.link(k).name for k in range(eb.numLinks)]
                    print(f'[choreonoid] 壁反射: パックを捕捉した joints={names} '
                          f'links={lnames} → 実体は "{self._puck_link.name}"', flush=True)
                    break
            if self._puck_joints is None:
                print('[choreonoid] ⛔ 壁反射: パック（cube_slide/2）が見つからない', flush=True)

        self._joint_decay            = decay
        self._cube_spring            = [[j, w2, float(j.q)] for j, w2, _n, _m in spring]   # [joint, k/m, 自然長 q0]
        self._hinge_damp             = hinge_damp
        global _HINGE_DAMP_SAID, _VCAP_SAID, _SPRING_SAID
        if _CUBE_SPRING_K > 0 and not _SPRING_SAID:   # ⑤-3-2: 何を何本掴んだか・期待の値を出す
            _SPRING_SAID = True
            if spring:
                _m = spring[0][3]
                print(f'[choreonoid] ⭐ 箱にばねを掛ける（CNOID_CUBE_SPRING_K、系譜 9-354）: k={_CUBE_SPRING_K} N/m・'
                      f'関節 {[n for _j, _w, n, _mm in spring]}（自然長は各話の初期位置）・m={_m:.4g} kg → 周期 2π√(m/k)={2 * math.pi * math.sqrt(_m / _CUBE_SPRING_K):.4g} s', flush=True)
            else:
                print('[choreonoid] ⛔ CNOID_CUBE_SPRING_K を指定したが、箱のスライド（cube_slide/2）が見つからない', flush=True)
        if _JOINT_MAX_VEL and not _VCAP_SAID:
            _VCAP_SAID = True
            nv = sum(1 for e, j, v in vel_limits if v == _JOINT_MAX_VEL)
            print(f'[choreonoid] ⭐ 腕の回転関節の速度を {_JOINT_MAX_VEL} rad/s で飽和させる: {nv} 関節（9-245）', flush=True)
        global _VCAP_GEAR_SAID
        if _JOINT_MAX_VEL_GEAR_REF > 0 and not _VCAP_GEAR_SAID:   # ⑤-3-2: 何に・何本・期待の値
            _VCAP_GEAR_SAID = True
            print(f'[choreonoid] ⭐ 速度の上限を減速比に反比例させる（CNOID_JOINT_MAX_VEL_GEAR_REF={_JOINT_MAX_VEL_GEAR_REF:g}、系譜 9-367）: '
                  f'{len(vel_gear_log)} 関節 {vel_gear_log}（名前, ギア比, 上限 [rad/s]。期待 = {_JOINT_MAX_VEL} × {_JOINT_MAX_VEL_GEAR_REF:g} / ギア比）'
                  + ('' if vel_gear_log else ' ⛔ 1 関節も掴めていない'), flush=True)
        if hinge_damp and not _HINGE_DAMP_SAID:   # 読み込みのたびに出すとログが膨らむので 1 プロセス 1 回
            _HINGE_DAMP_SAID = True
            print(f'[choreonoid] ⭐ 腕の回転関節の減衰をトルク −b·q̇ で掛ける: {len(hinge_damp)} 関節（Bug 61）'
                  f' b={sorted({round(x, 6) for _, x in hinge_damp})}'
                  f' armature={sorted({round(v, 6) for v in getattr(self, "_joint_armatures", {}).values() if v > 0})}', flush=True)
        self._limit_torque = []       # [(joint, lower, upper, k, c)]（Bug 85、CNOID_JOINT_LIMIT_TORQUE のときだけ）
        if _JOINT_LIMIT_TORQUE and entries:
            keep = []
            _why = []
            for eb, j, lo, hi in limits:
                J = float(getattr(self, '_joint_armatures', {}).get(j.jointName, 0.0))
                _why.append((j.jointName, id(j) in arm_lim, bool(j.isRevoluteJoint()), J))
                if id(j) in arm_lim and j.isRevoluteJoint() and J > 0:   # ⚠️ body の包みは呼ぶたびに別物で、`is` でも name でも比べられない
                    w = _JOINT_LIMIT_W / self._timestep
                    self._limit_torque.append((j, lo, hi, J * w * w, 2.0 * J * w))
                    keep.append((eb, j, lo - _JOINT_LIMIT_SLACK, hi + _JOINT_LIMIT_SLACK))   # 安全弁
                else:
                    keep.append((eb, j, lo, hi))
            limits = keep
            global _JLT_SAID
            if not _JLT_SAID:
                _JLT_SAID = True
                print(f'[choreonoid] ⭐ 可動域をトルクで掛ける: {len(self._limit_torque)} 関節 '
                      f'{[(j.jointName, round(k, 4), round(c, 5)) for j, _, _, k, c in self._limit_torque]}'
                      f'（名前, k [N·m/rad], c [N·m·s/rad]）、書き戻しは端 ± {math.degrees(_JOINT_LIMIT_SLACK):g}° だけ'
                      f'（CNOID_JOINT_LIMIT_TORQUE、Bug 85）。候補（名前, 腕, 回転, armature）: {_why}', flush=True)
        self._limit_overshoot = 0.0   # 端を越えた最大の角 [rad]（プローブ用）
        self._joint_limits_compiled  = limits
        self._joint_vel_limits_compiled = vel_limits
        self._vcap_strict = vcap_strict
        if vcap_strict:
            print(f'[choreonoid] ⭐ 速度の上限で位置も進め直す: {len(vcap_strict)} 関節（CNOID_JOINT_MAX_VEL_STRICT、Bug 65）', flush=True)

    def _setup_world(self):
        self.world_item = WorldItem()
        RootItem.instance.addChildItem(self.world_item)

        # ⭐ 接触材質テーブルの差し替え（2026-09-26、ホッケーの Phase 1）。
        #   ⚠️ **既定では何もしない。**`CNOID_MATERIAL_TABLE` が指定されたときだけ読む。
        #   ⛔ **既定テーブルの `[Default, Default]` は restitution 0.0** であり、
        #     変換器はリンクに物理材質を書かないので **全リンクが Default**。
        #     ＝ 実測の e ≈ 0.055 は設定値ではなく残留の数値反発である（9-143 の機序）。
        #   ⭐ ホッケー用テーブルは `[Default, Default]` に触れず、**材質を足すだけ**にしてある。
        #     既存 run の物理が変わらないことは `probe_material_table_inert.py` で実測する。
        _mt = os.environ.get('CNOID_MATERIAL_TABLE')
        if _mt:
            if not os.path.exists(_mt):
                raise FileNotFoundError(f'CNOID_MATERIAL_TABLE が無い: {_mt}')
            self.world_item.setDefaultMaterialTableFile(_mt)
            print(f'[choreonoid] 材質テーブルを差し替えた: {_mt}', flush=True)

        # ⭐ Bug 100（2026-11-08、系譜 9-342）: 内蔵の floor.body は 10 × 10 m（端は ±5 m）で、
        #   四脚は x = 5 m で床の端から落ちて話が終わっていた。腕は根元が固定なので効いたことが無い。
        #   ⚠️ **既定では何もしない。**`CNOID_FLOOR_BODY` を指定したときだけ床の .body を差し替える
        #   （例: assets/choreonoid/bodies/floor_wide/floor_wide.body、200 × 200 m）。
        _fb = os.environ.get('CNOID_FLOOR_BODY')
        if _fb and not os.path.exists(_fb):
            raise FileNotFoundError(f'CNOID_FLOOR_BODY が無い: {_fb}')
        for candidate in ((_fb,) if _fb else (
            '/choreonoid_ws/install/share/choreonoid-2.3/model/misc/floor.body',
            '/choreonoid_ws/install/share/choreonoid-2.0/model/misc/floor.body',
        )):
            if os.path.exists(candidate):
                if _fb:
                    print(f'[choreonoid] 床を差し替えた: {_fb}', flush=True)
                floor_item = BodyItem()
                floor_item.load(candidate)
                self.world_item.addChildItem(floor_item)
                # Item Tree Viewのチェックボックスが未チェックだとScene上に表示され
                # ないため、追加直後に明示的にチェックする（手動でチェックしないと
                # viewer/録画で何も映らない問題への対応、2026-07-31）。
                floor_item.setChecked(True)
                break

        self.sim_item = AISTSimulatorItem()
        self.sim_item.setTimeStep(0.01)

        # ⛔⛔ Bug 57（2026-10-09、系譜 9-227）: AIST は既定で **5 cm より深い接触を捨てる**
        #   （`ConstraintForceSolver.cpp` の `DEFAULT_CONTACT_CULLING_DEPTH = 0.05`）。
        #   腕は 1 tick に最大約 30 cm 動くので、1 tick で 5 cm を越えた接触は押し戻されない
        #   （long seed0 で離れたリンクが 53〜79 mm 重なったまま）。
        #   ⭐ 閾値は 5 cm を越えた瞬間にしか効かないので、深い接触が一度も無い run の物理は変わらない。
        #   ⚠️ **既定では何もしない。**`CNOID_CULLING_DEPTH` を指定したときだけ設定する。
        _cd = os.environ.get('CNOID_CULLING_DEPTH')
        if _cd:
            self.sim_item.setContactCullingDepth(float(_cd))
            # ⚠️ 読み返しの関数は Python に公開されていない。効いたかは再生で既知の失敗が消えるかで見る
            print(f'[choreonoid] ⭐ 接触を捨てる深さを {float(_cd)} m に設定した（既定 0.05、Bug 57）', flush=True)
        # ⭐ 2026-10-22（系譜 9-288 の追い調べ）: 接触の力を解く反復（ガウス・ザイデル法）の上限。AIST の既定は 25
        #   （`ConstraintForceSolver.cpp` の DEFAULT_MAX_NUM_GAUSS_SEIDEL_ITERATION）。ホッケーで先端が床に 30〜48 mm
        #   入ったまま残るのが、反復が足りずに接触の力が収束しないためかを確かめる口。⚠️ **既定では何もしない**（指定したときだけ）
        _mi = os.environ.get('CNOID_MAX_ITER')
        if _mi:
            self.sim_item.setMaxNumIterations(int(_mi))
            print(f'[choreonoid] ⭐ 接触の反復の上限を {int(_mi)} 回に設定した（既定 25）', flush=True)

        # ⭐⭐ 反発係数（2026-09-26、9-173）。
        #   ⛔⛔ **AISTSimulator は材質ごとの `restitution` を読まない。**
        #     `restitution` を消費しているのは AGXDynamics と PhysX のプラグインだけで、
        #     AIST は `ConstraintForceSolver::setCoefficientOfRestitution()` の
        #     **ワールド全体で 1 つのスカラー**しか持たない（AISTSimulatorItem.cpp:453）。
        #   ⭐ **摩擦は材質ごとに効く**（同 422 行で materialTable が CFS へ渡る）。
        #   ⚠️ **既定では何もしない。**`CNOID_RESTITUTION` が指定されたときだけ設定するので、
        #     プロセスが分かれている既存 run には影響しない。
        #
        #   ⛔⛔ **2026-10-02（9-198）: `setEpsilon()` が効かない理由が判明した。**
        #     `ConstraintForceSolver` の `defaultCoefficientOfRestitution` は
        #     **宣言(199) / 初期化=0.0(379) / setter(2266) / getter(2272) の 4 箇所しか無く、
        #     求解コードから一度も読まれない。**⭐ **デッドパラメータである。**
        #     ⭐ 既定 0.0（完全非弾性）が実測 0.055 とほぼ一致するのはこのため。
        #     ⚠️ **この `setEpsilon` 呼び出しは残してあるが、効果は無い。**
        #       （将来 Choreonoid 側が実装したときに効くように、かつ既定では呼ばないため無害）
        _eps = os.environ.get('CNOID_RESTITUTION')
        if _eps:
            self.sim_item.setEpsilon(float(_eps))
            print(f'[choreonoid] 反発係数（ワールド全体）を設定した: {_eps}', flush=True)
        _fr = os.environ.get('CNOID_FRICTION')
        if _fr:
            self.sim_item.setFriction(float(_fr))
            print(f'[choreonoid] 摩擦（ワールド全体）を設定した: {_fr}', flush=True)
        self.sim_item.setRealtimeSyncMode(3)  # manual / non-realtime
        # SimulatorItem::Impl::flushRecords()（SimulatorItem.cpp）は
        # isRecordingEnabled==false の時だけ毎flushでフロントエンド（Scene表示）の
        # ボディ状態を更新する（updateFrontendBodyStatelWithLastRecords）。デフォルトの
        # recordingMode（録画有効）のままだと、tickRequest()で物理は進んでいても
        # 画面表示が更新されず「見た目だけ動きが止まる」問題が起きる（2026-07-31発覚）。
        self.sim_item.setRecordingMode(SimulatorItem.REC_NONE)
        self.world_item.addChildItem(self.sim_item)

    def _tick(self, after_start=False):
        """1 tick 進めて、**計算が終わるまで**待つ（Bug 64）。

        ⚠️ `startSimulation` 直後は sim スレッドが自分で 1 tick 回す（SimulatorItem.cpp の `tickRequest = true;//???`）。
        それが終わってから要求しないと、待つべき frame の数が 1 か 2 か決まらない。
        """
        sim = self.sim_item
        if _TICK_SYNC and after_start:
            while sim.currentFrame < 1:
                pass
        f0 = sim.currentFrame
        sim.tickRequest(True)
        if _TICK_SYNC:
            while sim.currentFrame <= f0:
                pass

    def _clear_bodies(self):
        for item in list(self.body_items.values()):
            item.detachFromParentItem()
        self.body_items.clear()
        self.sim_bodies.clear()
        self._sim_body_entries = []

    def _parse_wall_boxes(self, xml_str: str):
        """⭐ 壁との反射を env 側で掛けるための箱を XML から拾う（2026-09-26、9-176）。

        ⛔⛔ **AIST は材質ごとの反発係数を読まない**（9-173。`restitution` を消費するのは
        AGXDynamics と PhysX のプラグインだけ）。`setEpsilon()` も実測で効かなかった。
        ⭐ Bullet は読むが、Python バインディングに**コンストラクタが無い**ので生成できない（9-175）。

        ⭐⭐ **そこで、関節ダンピング・速度クランプ・可動域クランプと同じ場所
        （`step()` の中）で反射を掛ける。**このファイルは元々
        「AIST が無視する量を env が明示的に適用する」設計になっており（下の `_joint_decay`）、
        **流儀としては一貫している。**

        ⚠️ **修論には「壁との接触は物理エンジンではなく速度反射としてモデル化した」と明記する。**
        ⭐ エアホッケーの壁は実際ほぼ弾性（e=0.6〜0.8）なので、モデル化として正当である。

        ⚠️ **既定では無効。**`HOCKEY_WALL_RESTITUTION` を指定したときだけ働くので、
        **既存 110 run には一切影響しない。**
        """
        from lxml import etree
        self._wall_boxes = []
        self._arm_wall_boxes = []        # 腕の壁ブロック用（Bug 71。`HOCKEY_ARM_BLOCK=3d` なら高さも持つ）
        self._puck_dq_target = None
        self._puck_joints = None
        self._puck_body = None
        self._wall_e = float(os.environ.get('HOCKEY_WALL_RESTITUTION', '0') or 0)
        if self._wall_e <= 0:
            return
        try:
            root = etree.fromstring(xml_str.encode())
        except Exception:
            return
        wb = root.find('worldbody')
        if wb is None:
            return
        for body in wb.findall('body'):
            nm = body.get('name', '')
            if not (nm.startswith('wall_') or nm == 'goal_board'):
                continue
            g = body.find('geom')
            if g is None or g.get('type') != 'box':
                continue
            pos = np.array([float(x) for x in body.get('pos', '0 0 0').split()], dtype=float)
            gp = np.array([float(x) for x in g.get('pos', '0 0 0').split()], dtype=float)
            sz = np.array([float(x) for x in g.get('size').split()], dtype=float)
            c = pos + gp
            self._wall_boxes.append((nm, c[:2] - sz[:2], c[:2] + sz[:2]))
            # ⛔ Bug 71（2026-10-19、系譜 9-263 ⑧）: xy だけだと腕にとって壁と板が高さ無限の柱になり、
            #   板の 18〜30 cm 上を通る腕を止めて話の終わりまで凍らせた。⭐ `=3d` で高さも見る。
            #   既定（`=1`）は xy のまま（過去の run の再生を変えない）。
            #   ⚠️ 下端は床まで伸ばす: 壁と板は宙に浮いた箱で、その下（台があるはずの所）を腕がくぐれた
            #   （probe_arm_block_scripted.py で z 0.06〜0.09 をくぐった）。上を越えるのだけを許す。
            # ⭐ `=3d_axis` は 3 次元に加えてカプセルの向きを正しく読む（Bug 81）
            d = 3 if os.environ.get('HOCKEY_ARM_BLOCK') in ('3d', '3d_axis') else 2
            lo, hi = c[:d] - sz[:d], c[:d] + sz[:d]
            if d == 3:
                lo[2] = -np.inf
            self._arm_wall_boxes.append((nm, lo, hi))
        # パックの半幅（反射の判定に要る）
        for body in wb.findall('body'):
            if body.get('name') != 'cube':
                continue
            g = body.find('geom')
            if g is not None and g.get('size'):
                s = [float(x) for x in g.get('size').split()]
                self._puck_half = np.array(s[:2] if len(s) >= 2 else [s[0], s[0]], dtype=float)
        print(f'[choreonoid] 壁の反射を有効化: e={self._wall_e} / 箱 {len(self._wall_boxes)} 個 '
              f'{[n for n, _, _ in self._wall_boxes]}', flush=True)

    # ⭐⭐ Bug 52 / 9-189: 腕が壁を**一跨ぎで飛び越える**のを止めるための掃過の分解能。
    #   ⛔ **実測**: 先端は 1 記録 step で最大 **1231 mm** 動く（`frame_skip=4` なので 1 tick で約 308 mm）。
    #   ⭐ 側壁の厚みは **400 mm**（y ∈ [0.50, 0.90]）。
    #   ⭐ 8 点なら 1 tick の掃過を **約 44 mm 刻み**で見るので、400 mm の壁を飛び越えられない。
    #   ⚠️ 増やすと 1 tick あたりの `calcForwardKinematics()` が線形に増える。
    #   ⭐⭐ `ARM_SWEEP_OFF=1` で **2 点（＝旧実装）** に戻る。
    #     ⭐ **既知の失敗を再現できるか確かめるため**（`probe_arm_wall_block.py`）。
    #     ⛔ 再現できないプローブの PASS は根拠にならない（CLAUDE.md §5-2 ⑤-3）。
    _ARM_SWEEP = 2 if os.environ.get('ARM_SWEEP_OFF') else 8

    def _arm_pre_tick(self):
        """tick の**前**に腕の関節角と速度を控える（9-184）。

        ⭐ 反射（9-176）と同じ設計: **tick 後には接触解決が状態を変えてしまう**ので、
        **tick 前を控えておき、壁に入っていたら差し戻す。**
        ⚠️ **位置を押し出さない。**押し出すと積分器が速度として拾う（9-176 の 2 回目の失敗）。
        """
        if not getattr(self, '_arm_body', None):
            return None
        eb = self._arm_body
        return [(eb.joint(k), eb.joint(k).q, eb.joint(k).dq) for k in range(eb.numJoints)]

    def _block_arm_on_walls(self, pre):
        """腕のリンクが壁に入ったら、**壁の外だった最後の姿勢へ差し戻して止める**。

        ⛔⛔ **9-93 の「腕が壁をすり抜ける」は 9-181 の時点でまだ直っていなかった**
        （`hockey_bank` で腕が壁の中に 1676 標本）。
        ⭐ **壁越しに押せるなら方策は反射を使う必要が無い**ので、
        **反射の効果を測る前にこれを塞ぐ必要がある。**

        ⚠️ **腕は revolute なので押し出せない**（逆運動学が要る）。
        ⭐ **代わりに「壁の外だった姿勢へ戻して速度を 0 にする」** ＝ 既存の可動域クランプと同じ流儀。

        ⭐⭐ **2026-09-30 に 2 つ直した**（9-189）。どちらも 9-185 の 14 GPU 時間を無駄にした原因。

        | ⛔ 旧 | ⭐ 新 |
        |---|---|
        | tick 前と後の**2 点**だけ見る | **掃過**を見る（関節角を補間して `SWEEP` 点） |
        | tick 前に入っていたら**何もしない** | **壁の外だった最後の姿勢**へ戻す |

        ⛔⛔ **旧①がすり抜けの正体**: 側壁の厚みは 400 mm、先端は 1 step で最大 1231 mm 動く。
        **一跨ぎで飛び越えると前後どちらも箱の外**なので、ブロックが一度も発火しない。
        ⭐ 実測で先端は壁の外面の **80 cm 外**（|y|=1.701 m）まで出ていた。

        ⛔ **旧②が「入ったら出られない」の正体**: `hockey_bank2_s2` は **975/1201 標本**が壁の中で、
        **step175 で入って 976 step 出てこなかった**。方策は「壁の中に居座る」を学習する。
        """
        if pre is None or not getattr(self, '_wall_boxes', None):
            return 0
        eb = self._arm_body
        now = [(j, j.q, j.dq) for j, _, _ in pre]

        def _apply(qs):
            for (j, _q, _d), q in zip(pre, qs):
                j.q = q
            eb.calcForwardKinematics()

        # ⭐ 掃過判定: tick 前 → 後 を関節角で補間し、途中のどこかで壁に入るなら当たり。
        #   ⚠️ **端点だけでは足りない**（上表の旧①）。
        hit = False
        if getattr(self, '_sweep_u', None) is None or len(self._sweep_u) != self._ARM_SWEEP:
            self._sweep_u = np.linspace(0.0, 1.0, self._ARM_SWEEP)   # ⭐ 毎 tick 作らない（9-210）
        for u in self._sweep_u:
            _apply([q0 + (q1 - q0) * u for (_j, q0, _d0), (_j2, q1, _d1) in zip(pre, now)])
            if self._arm_in_wall():
                hit = True
                break

        if not hit:
            # ⭐ 壁の外を通った。現状へ戻し、**この姿勢を「最後に自由だった姿勢」として控える**
            for (j, _q, _d), (_j2, q1, dq1) in zip(pre, now):
                j.q, j.dq = q1, dq1
            eb.calcForwardKinematics()
            self._arm_last_free = [q for _j, q, _d in now]
            return 0

        # ⭐ 当たった。戻す先は「tick 前」。⚠️ **tick 前も壁の中なら「最後に自由だった姿勢」へ。**
        _apply([q0 for _j, q0, _d0 in pre])
        if self._arm_in_wall():
            free = getattr(self, '_arm_last_free', None)
            if free is not None and len(free) == len(pre):
                _apply(free)
            # ⚠️ **それでも壁の中なら諦めて tick 前に置く**（初期姿勢が壁の中の場合）。
            if self._arm_in_wall():
                _apply([q0 for _j, q0, _d0 in pre])
        for j, _q0, _dq0 in pre:
            j.dq = 0.0                 # 壁で止まる
        eb.calcForwardKinematics()
        if os.environ.get('HOCKEY_WALL_DEBUG'):
            print('[arm] 壁に入ったので差し戻し、関節速度を 0 にした', flush=True)
        return 1

    # ⭐ 線分を刻む比率。⛔ 毎回 `np.linspace` を作ると最内ループで効く（9-210）
    _SEG_U = np.linspace(0.0, 1.0, 9)

    def _arm_in_wall(self):
        """腕のどれかのリンク（線分）が壁の箱に入っているか。"""
        eb = self._arm_body
        D = len(self._arm_wall_boxes[0][1])          # 2（xy）か 3（Bug 71、`HOCKEY_ARM_BLOCK=3d`）
        for k in range(eb.numLinks):
            lk = eb.link(k)
            a = np.asarray(lk.p, dtype=float)[:D]
            # ⭐ **測定（`check_obstacle_clearance` / `plot_run`）と同じ定義にそろえる**:
            #   リンクの実体は「自分の原点 → 原点 + R·bone_offset」（カプセル本体）。
            #   ⛔ **「親→子の原点」だと末端リンクの本体が丸ごと抜ける**（2026-09-27 に実測）。
            cap = self._arm_caps.get(lk.name)
            if cap is not None:
                R = np.asarray(lk.R, dtype=float).reshape(3, 3)
                o = np.asarray(lk.p, dtype=float)
                segs = [((o + R @ cap[0])[:D], (o + R @ cap[1])[:D])]
            else:
                bs = [np.asarray(eb.link(c).p, dtype=float)[:D]
                      for c in range(eb.numLinks) if eb.link(c).parent is lk]
                segs = [(a, b) for b in bs] or [(a, a)]
            for p0, p1 in segs:
                # ⭐⭐ **早期棄却**（2026-10-03、系譜 9-210）。
                #   ⛔⛔ **発火 0 回でも 1 step 24.2 ms かかっていた**（ブロック無効なら 0.59 ms）。
                #   ⭐ **「当たっていないか調べる」だけで 41 倍を払っていた。**
                #   ⭐ まず**線分の外接箱**と壁の外接箱が重なるかだけ見る。重ならなければ即棄却。
                smin = np.minimum(p0, p1)
                smax = np.maximum(p0, p1)
                for _nm, lo, hi in self._arm_wall_boxes:
                    if np.any(smax < lo) or np.any(smin > hi):
                        continue                      # ⭐ 箱が離れている。細かく見るまでもない
                    # ⛔⛔ `self.` を落として `NameError` を出した（9-210 の自作バグ、9-212 で発覚）。
                    #   ⚠️ **外接箱の早期棄却を通り抜けたときだけ踏む**ので、
                    #     発火 0 の性能測定では一度も通らなかった。
                    for u in self._SEG_U:             # ⭐ 定数化（毎回 linspace を作らない）
                        q = p0 + (p1 - p0) * u
                        if np.all(q >= lo) and np.all(q <= hi):
                            return True
        return False

    def _puck_pre_tick(self):
        """tick の**前**にパックの関節速度を控える。

        ⛔⛔ **これが要る理由（2026-09-26 に 3 回間違えた）**:
        `tickRequest()` の中で Choreonoid の接触が速度を殺すので、
        **tick の後には入射速度が残っていない。**
        ⛔ tick の内側で位置を押し出すと、積分器がそれを速度として拾って **1.74 倍に増幅**した。
        ⭐⭐ **正しくは「tick 前の速度を控え、衝突が起きたらその値から反射させる」。位置には触らない。**
        """
        if not getattr(self, '_puck_joints', None):
            return None
        jx, jy = self._puck_joints
        return (jx.dq, jy.dq)

    def _reflect_puck_on_walls(self, pre):
        """パックが壁の箱に入ったら、**tick 前の速度から** −e 倍で反射させる。

        ⚠️ **位置は動かさない。**押し出しは積分器に速度として拾われる（上記）。
        """
        if pre is None or not getattr(self, '_wall_boxes', None):
            return 0
        jx, jy = self._puck_joints
        half = getattr(self, '_puck_half', np.array([0.05, 0.05]))
        p = np.asarray(self._puck_link.p, dtype=float)[:2]
        n_hit = 0
        for _nm, lo, hi in self._wall_boxes:
            d_lo, d_hi = (p - (lo - half)), ((hi + half) - p)
            if not (np.all(d_lo > 0) and np.all(d_hi > 0)):
                continue
            depth = np.minimum(d_lo, d_hi)
            k = int(np.argmin(depth))
            j = (jx, jy)[k]
            out = -1.0 if d_lo[k] < d_hi[k] else 1.0
            before = pre[k]
            # ⚠️ **tick 前に壁へ向かっていたときだけ反射する**
            if before * out >= 0:
                continue
            j.dq = -before * self._wall_e
            # ⭐ env step の最後に当て直すため控える（2026-09-26、A'）。
            #   ⛔ **反射した直後の残り tick で、接触解決が押し出しながら速度を 2.3 倍にする。**
            #     反射の計算自体は検証済み（比 0.750）なので、**適用のタイミングだけの問題**。
            # ⛔ Bug 70（2026-10-19、系譜 9-263 ⑥）: 当て直しを env step の境で切っていたので、最後の tick で
            #   発火すると次の step の接触解決が押し出して比が 0.75 → 約 1.7 になった。
            #   ⭐ 発火した tick から 1 env step 分の tick 数だけ、step の境をまたいで当て直す。
            self._puck_dq_target = (k, j.dq, getattr(self, '_ticks_per_step', 4))
            n_hit += 1
            if os.environ.get('HOCKEY_WALL_DEBUG'):
                print(f'[wall] {_nm} 軸{"xy"[k]} 食い込み {depth[k]*1000:5.1f} mm  '
                      f'tick前 dq {before:+.4f} → {j.dq:+.4f}  '
                      f'比 {abs(j.dq / before):.3f}（期待 {self._wall_e}）', flush=True)
        return n_hit

    def _load_body_defs(self, body_defs: list, actuators_map: dict,
                        timestep: float, joint_armatures: dict) -> dict:
        """body_defs = [(name, yaml_str), ...] を Choreonoid にロードする共通処理。"""
        self.actuators_map = actuators_map
        self._joint_armatures = dict(joint_armatures or {})   # Bug 85 の CNOID_JOINT_LIMIT_TORQUE が強さを決める（読み込み直後の関節からは 0 と読める）
        if _SUBSTEPS > 1:
            print(f'[choreonoid] ⭐ 物理の刻み {timestep} s を {_SUBSTEPS} 分割 → {timestep / _SUBSTEPS:g} s（CNOID_SUBSTEPS、Bug 68）', flush=True)
            timestep = timestep / _SUBSTEPS
        self._timestep = timestep
        self.sim_item.setTimeStep(timestep)
        self._joint_damping    = {}
        self._joint_limits     = {}
        self._joint_vel_limits = {}
        self._link_caps = {}

        import re as _re
        for i, (item_name, body_yaml) in enumerate(body_defs):
            body_key = 'robot' if i == 0 else f'extra_{i-1}'
            # Parse joint_damping / joint_range from YAML for ALL bodies (including
            # the robot) — AIST ignores both under sustained torque/momentum, so we
            # enforce them ourselves in step(). joint_range is written in degrees
            # for revolute joints (angle_unit: degree) but raw units (meters) for
            # prismatic; only convert revolute ranges to radians.
            for blk in _re.split(r'\n  -\n', '\n  -\n' + body_yaml)[1:]:
                jnm = _re.search(r'joint_name:\s*(\S+)', blk)
                if not jnm:
                    continue
                dq = _re.search(r'joint_damping:\s*([\d.eE+\-]+)', blk)
                if dq:
                    self._joint_damping[(body_key, jnm.group(1))] = float(dq.group(1))
                rng = _re.search(r'joint_range:\s*\[\s*([\d.eE+\-]+)\s*,\s*([\d.eE+\-]+)\s*\]', blk)
                if rng:
                    jtype = _re.search(r'joint_type:\s*(\S+)', blk)
                    lo, hi = float(rng.group(1)), float(rng.group(2))
                    if jtype and jtype.group(1) == 'revolute':
                        lo, hi = math.radians(lo), math.radians(hi)
                    self._joint_limits[(body_key, jnm.group(1))] = (lo, hi)
                vel = _re.search(r'joint_velocity:\s*([\d.eE+\-]+)', blk)
                if vel:
                    self._joint_vel_limits[(body_key, jnm.group(1))] = float(vel.group(1))
                # ⭐⭐ リンク本体（カプセル）のローカル両端（2026-09-28、9-184 の是正）。
                #   ⛔⛔ **`self.robot` はこのクラスに無い**ので bone_offset は引けなかった
                #     （try/except が AttributeError を飲み込み、**先端リンクの本体が
                #     壁の判定から丸ごと抜けていた**。9-174 型④の 4 回目）。
                #   ⭐ **`.body` の記述から直接取る。**カプセルはローカル Y 軸に沿い、
                #     `translation` が中心、`height` が軸方向の長さ、`rotation` が向き。
                cap = _re.search(r'translation:\s*\[([^\]]+)\][\s\S]{0,240}?'
                                 r'type:\s*Capsule,\s*radius:\s*([\d.eE+\-]+),\s*'
                                 r'height:\s*([\d.eE+\-]+)', blk)
                if os.environ.get('HOCKEY_ARM_BLOCK') == '3d_axis':
                    # ⭐ Bug 81（2026-10-26、系譜 9-309）: カプセルの Shape の中の rotation を軸と角度で読む。
                    #   書く側（`rot_y_to_vec`）は Y から骨の向きへの回転を書くので、y 成分が 0 の骨は
                    #   傾きによらず 90° で、軸だけが変わる。下の旧い読み方（90° なら Z）は傾いた骨を
                    #   真上向きの線分にしていた（端で 4〜7 cm）。`HOCKEY_ARM_BLOCK=3d_axis` のときだけ使う
                    #   （`=1`・`=3d` の過去の run の再生を変えない）。
                    cap = _re.search(r'translation:\s*\[([^\]]+)\]\s*'
                                     r'(?:rotation:\s*\[([^\]]+)\]\s*)?'
                                     r'geometry:\s*\{\s*type:\s*Capsule,\s*radius:\s*([\d.eE+\-]+),\s*'
                                     r'height:\s*([\d.eE+\-]+)', blk)
                    if cap:
                        ctr = np.array([float(v) for v in cap.group(1).split(',')], dtype=float)
                        h = float(cap.group(4))
                        ax = _capsule_axis(cap.group(2))
                        self._link_caps[(body_key, jnm.group(1))] = (
                            ctr - 0.5 * h * ax, ctr + 0.5 * h * ax)
                    continue
                if cap:
                    ctr = np.array([float(v) for v in cap.group(1).split(',')], dtype=float)
                    h = float(cap.group(3))
                    ax = np.array([0.0, 1.0, 0.0])
                    rot = _re.search(r'rotation:\s*\[([^\]]+)\]', blk)
                    if rot:
                        v = [float(x) for x in rot.group(1).split(',')]
                        if len(v) == 4 and abs(abs(v[3]) - 90.0) < 1e-6:
                            ax = np.array([0.0, 0.0, 1.0])   # X 軸まわり 90° で Y → Z（⛔ Bug 81: 軸を見ていない）
                    self._link_caps[(body_key, jnm.group(1))] = (
                        ctr - 0.5 * h * ax, ctr + 0.5 * h * ax)

            with tempfile.NamedTemporaryFile(suffix='.body', mode='w', delete=False) as f:
                f.write(body_yaml)
                body_path = f.name

            body_item = BodyItem()
            loaded = body_item.load(body_path)
            os.unlink(body_path)
            if not loaded:
                raise RuntimeError(f"Failed to load .body for '{item_name}'")

            b = body_item.body
            for j in range(b.numJoints):
                jnt = b.joint(j)
                arm = joint_armatures.get(jnt.jointName, 0.0)
                if arm > 0:
                    jnt.setEquivalentRotorInertia(arm)

            # ⭐ 腕のリンクどうしの当たり判定（自己干渉）。**`CNOID_SELF_COLLISION` を指定したときだけ**（2026-10-05、系譜 9-222）。
            #   ⛔ 既定（学習の全 run）は無効で、185 run 中 118 run でリンクどうしがすり抜けていた（9-221）。
            #   ⚠️ Choreonoid は**隣り合うリンクの組を既定で除外**する（`BodyCollisionLinkFilter`。関節で必ず重なるため）。
            #     → 離れた組のすり抜けは止まるが、**子が親へ折り返す重なりは止まらない**
            if body_key == 'robot' and os.environ.get('CNOID_SELF_COLLISION'):
                body_item.setSelfCollisionDetectionEnabled(True)
                if not getattr(self, '_self_col_announced', False):
                    print('[choreonoid] ⭐ 腕の自己干渉を有効にした（隣り合うリンクは除外）', flush=True)
                    self._self_col_announced = True
            # ⭐ 接触点の記録（`CNOID_CONTACT_LOG=1`、`probe_contact_log.py` 用。系譜 9-264 の NaN 調べ）。
            #   ConstraintForceSolver は開始時に印を見るので、開始前に付ける。記録するだけで物理は変えない
            if os.environ.get('CNOID_CONTACT_LOG'):
                for _k in range(b.numLinks):
                    b.link(_k).mergeSensingMode(Link.LinkContactState)
            body_item.storeInitialState()
            self.world_item.addChildItem(body_item)
            # floor_itemと同様、追加直後にチェックしないとScene上に表示されない。
            body_item.setChecked(True)
            self.body_items[body_key] = body_item

        if self.is_running:
            self.sim_item.stopSimulation()
            IU.processEvent()  # flush stop signal before restart
        self.sim_item.startSimulation(doReset=True)
        self.is_running = True

        self._tick(after_start=True)
        IU.processEvent()

        for key, item in self.body_items.items():
            sb = self.sim_item.findSimulationBody(item.name)
            if sb is None:
                raise RuntimeError(f"SimulationBody not found for '{key}'")
            self.sim_bodies[key] = sb

        self._build_sim_body_entries()
        return _get_model_info(
            [e[0] for e in self._sim_body_entries], actuators_map, timestep
        )

    def load_model(self, xml_str: str, frame_skip: int) -> dict:
        self.frame_skip = frame_skip
        self._clear_bodies()
        self._parse_wall_boxes(xml_str)

        body_defs, _all_order, actuators_map, timestep, joint_armatures = \
            mujoco_xml_to_body(xml_str)
        return self._load_body_defs(body_defs, actuators_map, timestep, joint_armatures)

    def load_model_from_body_defs(self, body_defs: list, frame_skip: int,
                                   actuators_map: dict = None,
                                   timestep: float = 0.01,
                                   joint_armatures: dict = None) -> dict:
        """
        DynamicBodyUpdater.generate_body_defs() の出力を直接受け取ってロードする。
        actuators_map: {joint_name: {ctrlrange, gear, name}} （省略可）
        """
        self.frame_skip = frame_skip
        self._clear_bodies()
        return self._load_body_defs(
            body_defs,
            actuators_map or {},
            timestep,
            joint_armatures or {},
        )

    def reset(self) -> dict:
        self._puck_dq_target = None      # 反射の当て直しを話の境で持ち越さない（Bug 70）
        self._ctrl_hist = []             # 指令の遅れ（CNOID_ACT_DELAY）を話の境で持ち越さない（9-332）
        _ts = getattr(self, '_ts_stats', None)
        if _TORQUE_SPEED and _ts and _ts[0]:
            # ⭐ 効いたことを話ごとに出す（⑤-3-2）: 回る向きに出そうとした tick のうち削った割合と、削った tick の出せた割合の中央値
            print(f'[choreonoid] ⭐ トルクと速さの特性（ω0 {_TORQUE_SPEED} rad/s）: 関節×tick {_ts[0]} のうち、指令を削った {_ts[1]}（{100 * _ts[1] / _ts[0]:.0f} %）・'
                  f'削った tick で指令の何割を出せたか 中央値 {np.median(_ts[2]) if _ts[2] else float("nan"):.2f}', flush=True)
        self._ts_stats = [0, 0, []]
        self.sim_item.stopSimulation()
        IU.processEvent()  # flush stop signal before restart
        for item in self.body_items.values():
            item.restoreInitialState(True)
        self.sim_item.startSimulation(doReset=True)
        self._tick(after_start=True)
        IU.processEvent()

        for key, item in self.body_items.items():
            sb = self.sim_item.findSimulationBody(item.name)
            if sb is not None:
                self.sim_bodies[key] = sb

        self._build_sim_body_entries()
        if not self._sim_body_entries:
            return {'qpos': [], 'qvel': [], 'body_xpos': {}, 'body_xmat': {}}
        return _get_state_dict(self._sim_body_entries)

    def _pretick_cap(self):
        """Bug 106: tick の前に、そのトルクだけでは速度の上限を超えない大きさまでモータのトルクを絞る。
        加速を回転子の慣性 J だけで見積もる（実際の実効慣性は J 以上なので、モータ由来の超えは防げる側）。
        上限に達している向きへの加速は 0 にし、止める向きのトルクはそのまま通す。J が 0 の関節（対象のスライド）は触らない。"""
        dt = self._timestep
        arm = self._joint_armatures
        st = getattr(self, '_pretick_stats', None)
        if st is None:
            st = self._pretick_stats = [0, 0]
            used = [(j.jointName, round(v, 3), round(float(arm.get(j.jointName, 0.0)), 3))
                    for _, j, v in self._joint_vel_limits_compiled if arm.get(j.jointName, 0.0) > 0]
            print(f'[choreonoid] ⭐ tick の前にトルクを絞って速度の上限を守る: {len(used)} 関節 {used}'
                  f'（名前, 上限 [rad/s], 回転子の慣性 J）・刻み {dt}（CNOID_JOINT_MAX_VEL_PRETICK、Bug 106）', flush=True)
        for _, j, vmax in self._joint_vel_limits_compiled:
            J = float(arm.get(j.jointName, 0.0))
            if J <= 0.0:
                continue
            dq, u = j.dq, j.u
            hi = (vmax - dq) * J / dt
            lo = (-vmax - dq) * J / dt
            st[0] += 1
            if u > hi:
                j.u = min(u, max(hi, 0.0)); st[1] += 1
            elif u < lo:
                j.u = max(u, min(lo, 0.0)); st[1] += 1

    def step(self, ctrl: list, n_frames: int) -> dict:
        if not self._sim_body_entries:
            return {'qpos': [], 'qvel': [], 'body_xpos': {}, 'body_xmat': {}}

        # Apply ctrl to the robot body only (first entry)
        if _ACT_DELAY:
            hist = getattr(self, '_ctrl_hist', [])
            hist.append(list(ctrl))
            self._ctrl_hist = hist[-(_ACT_DELAY + 1):]
            ctrl = self._ctrl_hist[0] if len(self._ctrl_hist) > _ACT_DELAY else [0.0] * len(ctrl)
        self._base_u = {}
        _ts_j = []                       # CNOID_TORQUE_SPEED を掛ける (関節, 停動トルク)
        robot_sb, _ = self._sim_body_entries[0]
        b = robot_sb.body()
        for i, (jname, ainfo) in enumerate(self.actuators_map.items()):
            j = b.joint(jname)
            if j is not None and i < len(ctrl):
                u = float(ctrl[i])
                # ⭐ 系譜 9-240: MuJoCo は ctrllimited で ctrl を ctrlrange に切るが、この変換器は切っていなかった
                #   （トルクが gear を超えうる）。`CNOID_CTRL_CLIP=1` のときだけ切る（既定は従来どおり＝走っている学習と同じ）
                if _CTRL_CLIP:
                    lo, hi = ainfo.get('ctrlrange', (-1.0, 1.0))
                    u = min(max(u, lo), hi)
                j.u = u * ainfo['gear']
                self._base_u[id(j)] = j.u
                if _TORQUE_SPEED:
                    _ts_j.append((j, abs(ainfo['gear']) * max(abs(x) for x in ainfo.get('ctrlrange', (-1.0, 1.0)))))

        self._ticks_per_step = n_frames * _SUBSTEPS     # 反射の当て直しの長さ（Bug 70）
        for _ in range(n_frames * _SUBSTEPS):
            _bu = self._base_u
            if _TORQUE_SPEED:
                global _TS_SAID
                if not _TS_SAID:
                    _TS_SAID = True
                    print(f'[choreonoid] ⭐ トルクと速さの特性を掛ける: {len(_ts_j)} 関節 {[(j.jointName, round(ts, 3)) for j, ts in _ts_j]}'
                          f'（名前, 停動トルク [N·m]）・無負荷回転数 {_TORQUE_SPEED} rad/s（CNOID_TORQUE_SPEED）', flush=True)
                _bu = dict(self._base_u)
                st = getattr(self, '_ts_stats', None) or [0, 0, []]
                self._ts_stats = st
                for j, ts in _ts_j:
                    u0, dq = _bu[id(j)], j.dq
                    if u0 * dq > 0:
                        st[0] += 1
                        cap = ts * max(0.0, 1.0 - abs(dq) / _TORQUE_SPEED)
                        if abs(u0) > cap:
                            st[1] += 1
                            st[2].append(cap / abs(u0))
                            _bu[id(j)] = math.copysign(cap, u0)
                    j.u = _bu[id(j)]
            for j, b in getattr(self, '_hinge_damp', ()):
                j.u = _bu.get(id(j), 0.0) - b * j.dq
            if getattr(self, '_limit_torque', None):
                _hd = {id(j): b for j, b in self._hinge_damp}
                for j, lo, hi, k, c in self._limit_torque:      # Bug 85: 端を越えた分だけ戻すトルク
                    q, dq = j.q, j.dq
                    if q > hi:
                        t = -k * (q - hi) - c * max(dq, 0.0)
                    elif q < lo:
                        t = -k * (q - lo) - c * min(dq, 0.0)
                    else:
                        t = 0.0
                    if t:
                        self._limit_overshoot = max(self._limit_overshoot, (q - hi) if q > hi else (lo - q))
                    j.u = _bu.get(id(j), 0.0) - _hd.get(id(j), 0.0) * dq + t
            if _JOINT_FRICTION:
                global _FRICTION_SAID
                if not _FRICTION_SAID:
                    _FRICTION_SAID = True
                    print(f'[choreonoid] ⭐ 腕の回転関節に摩擦 {_JOINT_FRICTION} N·m（速さ {_JOINT_FRICTION_VS} rad/s 以下は直線）を足す: '
                          f'{len(getattr(self, "_hinge_damp", ()))} 関節（CNOID_JOINT_FRICTION、系譜 9-332）', flush=True)
                for j, _b in getattr(self, '_hinge_damp', ()):
                    j.u -= _JOINT_FRICTION * max(-1.0, min(1.0, j.dq / _JOINT_FRICTION_VS))
            if _JOINT_MAX_VEL_PRETICK and self._joint_vel_limits_compiled:
                self._pretick_cap()
            _pre = self._puck_pre_tick()
            _apre = self._arm_pre_tick() if getattr(self, '_arm_block', False) else None
            _vq = {id(j): j.q for j in self._vcap_strict} if getattr(self, '_vcap_strict', None) else None
            self._tick()
            IU.processEvent()
            # Choreonoid AIST ignores joint_damping (all bodies) and joint_range
            # (revolute joints) once a joint has nonzero residual velocity, even
            # with zero commanded torque — confirmed via a controlled probe where
            # an undamped shoulder joint span >400 rad (60+ full revolutions)
            # despite a ±90° XML range (進捗.md 2026-07-01 知見). Both are
            # enforced explicitly here; caches built in _build_sim_body_entries.
            for j, factor in self._joint_decay:
                j.dq *= factor
            for j, w2, q0 in self._cube_spring:   # 9-354（既定は空）
                j.dq -= w2 * (j.q - q0) * self._timestep
            clamped_bodies = {}
            # 速度クランプ: joint limit より先にチェック（高速接触による impulse 防止）
            for eb, j, max_vel in self._joint_vel_limits_compiled:
                if abs(j.dq) > max_vel:
                    j.dq = math.copysign(max_vel, j.dq)
                    if _vq is not None and id(j) in _vq:
                        j.q = _vq[id(j)] + j.dq * self._timestep   # Bug 65: 位置も上限の速さで
                    clamped_bodies[id(eb)] = eb
            for eb, j, lower, upper in self._joint_limits_compiled:
                if j.q > upper:
                    j.q, j.dq = upper, 0.0
                    clamped_bodies[id(eb)] = eb
                elif j.q < lower:
                    j.q, j.dq = lower, 0.0
                    clamped_bodies[id(eb)] = eb
            for eb in clamped_bodies.values():
                eb.calcForwardKinematics()
            self._wall_hits = (getattr(self, '_wall_hits', 0)
                               + self._reflect_puck_on_walls(_pre))
            # ⭐⭐ **反射した速度を「この env step の残り tick すべて」で当て直す**
            #   （2026-10-02、系譜 9-200。借用策 ③）。
            #   ⛔⛔ **旧実装は env step の最後に 1 回だけ当て直していた。**
            #     反射が tick 1 で発火すると、**残り 3 tick は接触解決が押し出し続け、
            #     その変位が積算される。**最後に速度だけ直しても**変位は戻らない。**
            #   ⛔ プローブは**変位**で e を測るので、設定 0.75 に対し実測 2.0593 が出ていた。
            #   ⭐ **他エンジンの定石は「反発を非貫通拘束と一緒に解く」**（Bullet / ODE）。
            #     ⭐ **各 tick で速度を固定するのは、その近似にあたる。**
            _tgt = getattr(self, '_puck_dq_target', None)
            if _tgt is not None:
                _k, _want, _left = _tgt
                self._puck_joints[_k].dq = _want
                self._puck_dq_target = (_k, _want, _left - 1) if _left > 1 else None
            if _apre is not None:
                self._arm_blocks = (getattr(self, '_arm_blocks', 0)
                                    + self._block_arm_on_walls(_apre))

        # ⭐ 当て直しが次の env step へ持ち越されるとき（Bug 70。tick の中で当て直し済みなので、ここでは消さない）
        tgt = getattr(self, '_puck_dq_target', None)
        if tgt is not None and os.environ.get('HOCKEY_WALL_DEBUG'):
            print(f'[wall] 当て直しを次の step へ持ち越す 軸{"xy"[tgt[0]]} {tgt[1]:+.4f} 残り {tgt[2]} tick', flush=True)

        return _get_state_dict(self._sim_body_entries)

    def set_state_cmd(self, qpos: list, qvel: list) -> dict:
        self._puck_dq_target = None      # 外から入れた速度を反射の当て直しで上書きしない（Bug 70）
        if not self._sim_body_entries:
            return {'qpos': qpos, 'qvel': qvel, 'body_xpos': {}, 'body_xmat': {}}
        _set_state(self._sim_body_entries, qpos, qvel)
        for sp in self._cube_spring:   # 9-354: 自然長は各話の初期位置（話の頭の reset_state がここを通る）
            sp[2] = float(sp[0].q)
        return _get_state_dict(self._sim_body_entries)

    def _robot_link(self, link_name):
        b = self._sim_body_entries[0][0].body()
        for k in range(b.numLinks):
            if b.link(k).name == link_name:
                return b.link(k)
        raise KeyError(f'腕のリンク {link_name} が無い')

    def get_link_inertia(self, link_name):
        """シミュレーション中の腕のリンクの (質量, 重心〔局所〕, 重心まわりの慣性〔局所〕)。"""
        L = self._robot_link(link_name)
        return float(L.m), np.asarray(L.c, float).copy(), np.asarray(L.I, float).copy()

    def set_link_inertia(self, link_name, m, c, I):
        """⭐ 仮想の吸盤（2026-12-15、タスク設計と報酬関数.md「仮想の吸盤」）: 話の途中でリンクの質量・重心・慣性を書き換える。
        AIST の ABM は毎 tick これを読み直す（`probe_suction_mass.py` の (a) で、XML に書いた質量と 2 秒で 0.0005° 以内）。
        ⚠️ 書いた後の 1 tick は書く前の量で加速度が出る（Bug 135）。reset でシミュレーション用の体が作り直されると元に戻る（同 (b)）。"""
        L = self._robot_link(link_name)
        L.setMass(float(m))
        L.setCenterOfMass(np.asarray(c, float))
        L.setInertia(np.asarray(I, float))


# ---------------------------------------------------------------------------
# Public ChoreonoidEnv  (MujocoEnv-compatible public API)
# ---------------------------------------------------------------------------

class ChoreonoidEnv:
    def __init__(self, fullpath, frame_skip, mujoco_xml=None):
        self.frame_skip = frame_skip
        self._world = ChoreonoidSimWorld()

        if mujoco_xml is not None:
            xml_str = mujoco_xml
        else:
            if not os.path.exists(fullpath):
                fullpath = os.path.join(
                    Path(__file__).parent.parent.parent.parent,
                    'assets/mujoco_models', os.path.basename(fullpath)
                )
            with open(fullpath, 'r') as f:
                xml_str = f.read()

        self._last_xml = xml_str
        info = self._world.load_model(xml_str, frame_skip)
        self._apply_model_info(info)

        self.viewer    = None
        self._viewers  = {}
        self.np_random = None
        self.is_inited = False

        self._set_action_space()
        action = self.action_space.sample()
        observation, _reward, term, trunc, _info = self.step(action)
        assert not (term or trunc)
        self._set_observation_space(observation)
        self.seed()
        self.is_inited = True

    # ------------------------------------------------------------------
    # Internal helpers

    def _apply_model_info(self, info: dict):
        self.nq = info['nq']
        self.nv = info['nv']
        self._actuator_names    = info['actuator_names']
        self._actuator_ctrlrange = np.array(info['ctrlrange'], dtype=np.float64)
        self._timestep          = info['timestep']
        self.init_qpos          = np.array(info['init_qpos'], dtype=np.float64)
        self.init_qvel          = np.array(info['init_qvel'], dtype=np.float64)
        self._body_names        = info['body_names']
        self._body_jntadr       = info['body_jntadr']
        self._body_jntnum       = info['body_jntnum']
        self._jnt_qposadr       = info['jnt_qposadr']
        self._qpos     = np.zeros(self.nq)
        self._qvel     = np.zeros(self.nv)
        self._ctrl     = np.zeros(len(self._actuator_names))
        self._body_xpos = {n: np.zeros(3)  for n in self._body_names}
        self._body_xmat = {n: np.eye(3)    for n in self._body_names}

    def _cache_state(self, resp: dict):
        self._qpos      = np.array(resp['qpos'], dtype=np.float64)
        self._qvel      = np.array(resp['qvel'], dtype=np.float64)
        self._body_xpos = {k: np.array(v)              for k, v in resp.get('body_xpos', {}).items()}
        self._body_xmat = {k: np.array(v).reshape(3,3) for k, v in resp.get('body_xmat', {}).items()}
        self._ctrl      = np.array(resp.get('ctrl', [0.0]*len(self._actuator_names)))

    # ------------------------------------------------------------------
    # MujocoEnv-compatible properties

    @property
    def dt(self):
        return self._timestep * self.frame_skip

    @property
    def model(self):
        return _ModelProxy(self)

    @property
    def data(self):
        return _DataProxy(self)

    # ------------------------------------------------------------------
    # Public API

    def _set_action_space(self):
        low  = self._actuator_ctrlrange[:, 0].astype(np.float32)
        high = self._actuator_ctrlrange[:, 1].astype(np.float32)
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        return self.action_space

    def _set_observation_space(self, observation):
        from collections import OrderedDict
        if isinstance(observation, dict):
            self.observation_space = spaces.Dict(OrderedDict([
                (k, self._box_from_array(v)) for k, v in observation.items()
            ]))
        elif isinstance(observation, np.ndarray):
            low  = np.full(observation.shape, -np.inf, dtype=np.float32)
            high = np.full(observation.shape,  np.inf, dtype=np.float32)
            self.observation_space = spaces.Box(low, high, dtype=observation.dtype)
        elif isinstance(observation, list):
            self.observation_space = None
        return self.observation_space

    def _box_from_array(self, arr):
        arr = np.asarray(arr)
        low  = np.full(arr.shape, -np.inf, dtype=np.float32)
        high = np.full(arr.shape,  np.inf, dtype=np.float32)
        return spaces.Box(low, high, dtype=arr.dtype)

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def reset(self):
        resp = self._world.reset()
        self._cache_state(resp)
        return self.reset_model()

    def set_state(self, qpos, qvel):
        assert qpos.shape == (self.nq,) and qvel.shape == (self.nv,)
        resp = self._world.set_state_cmd(qpos.tolist(), qvel.tolist())
        self._cache_state(resp)

    def do_simulation(self, ctrl, n_frames):
        resp = self._world.step(ctrl.tolist(), n_frames)
        self._cache_state(resp)

    def reload_sim_model(self, xml_str: str):
        self._last_xml = xml_str
        info = self._world.load_model(xml_str, self.frame_skip)
        self._apply_model_info(info)
        self._set_action_space()

    def state_vector(self):
        return np.concatenate([self._qpos, self._qvel])

    def get_body_com(self, body_name: str) -> np.ndarray:
        return self._body_xpos[body_name]

    def vec_body2world(self, body_name: str, vec: np.ndarray) -> np.ndarray:
        return (self._body_xmat[body_name] @ vec[:, None]).ravel()

    def pos_body2world(self, body_name: str, pos: np.ndarray) -> np.ndarray:
        xpos = self._body_xpos[body_name]
        xmat = self._body_xmat[body_name]
        return (xmat @ pos[:, None]).ravel() + xpos

    def close(self):
        if self._world.is_running:
            self._world.sim_item.stopSimulation()
            self._world.is_running = False

    def render(self, mode='human', width=DEFAULT_SIZE, height=DEFAULT_SIZE):
        pass

    # ------------------------------------------------------------------
    # Subclass hooks

    def step(self, action):
        raise NotImplementedError

    def reset_model(self):
        raise NotImplementedError

    def viewer_setup(self):
        pass


# ---------------------------------------------------------------------------
# Proxies so env code using self.model.nq / self.data.qpos keeps working
# ---------------------------------------------------------------------------

class _ModelProxy:
    def __init__(self, env: ChoreonoidEnv):
        self._env = env

    @property
    def nq(self):                   return self._env.nq
    @property
    def nv(self):                   return self._env.nv
    @property
    def nu(self):                   return len(self._env._actuator_names)
    @property
    def actuator_names(self):       return self._env._actuator_names
    @property
    def actuator_ctrlrange(self):   return self._env._actuator_ctrlrange
    @property
    def body_names(self):           return self._env._body_names
    @property
    def body_jntadr(self):          return self._env._body_jntadr
    @property
    def body_jntnum(self):          return self._env._body_jntnum
    @property
    def jnt_qposadr(self):          return self._env._jnt_qposadr

    class _Opt:
        def __init__(self, timestep): self.timestep = timestep
    @property
    def opt(self): return self._Opt(self._env._timestep)

    def _camera_name2id(self): return {}

    @property
    def _body_name2id(self):
        return {n: i for i, n in enumerate(self._env._body_names)}


class _DataProxy:
    def __init__(self, env: ChoreonoidEnv):
        self._env = env

    @property
    def qpos(self): return self._env._qpos
    @property
    def qvel(self): return self._env._qvel
    @property
    def ctrl(self): return self._env._ctrl

    @property
    def body_xpos(self):
        names = self._env._body_names
        arr = np.zeros((len(names), 3))
        for i, n in enumerate(names):
            if n in self._env._body_xpos:
                arr[i] = self._env._body_xpos[n]
        return arr

    def get_body_xpos(self, name: str) -> np.ndarray:
        return self._env._body_xpos.get(name, np.zeros(3))

    def get_body_xmat(self, name: str) -> np.ndarray:
        return self._env._body_xmat.get(name, np.eye(3))
