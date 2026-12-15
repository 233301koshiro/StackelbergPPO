#!/usr/bin/env python3
"""仮想の吸盤（話の途中で先端に荷物の質量を足す）が Choreonoid の AIST で正しく効くかを確かめる（2026-12-15、
タスク設計と報酬関数.md「検討中: 仮想の吸盤」）。学習なし・GPU なし。1 モード数十秒。

  (a) 既知の答えの再現: 荷物 0 kg の XML で、開始の直後に先端のリンクの質量・重心・慣性を「15 kg を点質量で足した値」へ
      書き換えたもの（runtime）と、15 kg を XML に書いたもの（baked）を、同じ初期姿勢・同じ指令で回し、
      ① 先端のリンクの m・c・I が一致するか ② 関節角の軌跡が一致するか を見る
  (b) 話をやり直す（reset）と 0 kg に戻るか
  (c) 動いている途中で吸わせたときの運動エネルギーの跳び（質量だけ書き換えると速さが保たれるので、½ m |v_先端|² ほど増えるはず）

腕・物理は読み 72 の 15 kg（`e2e_a1v_armA_p15_fl_vp_nxag`）にそろえる: XML e2e_a1v_phys_arm171、cfg pusher_tripo_v3_reallen_pay15_fixlen_nxag の robot、
初期姿勢 A（arm_init_qpos）、箱は x+100 m へ退避。環境変数はその run の launch_env.json を起動行で与える。

    E="$(python3 -c 'import json;print(" ".join(f"{k}={v}" for k,v in json.load(open("single_run/e2e_a1v_armA_p15_fl_vp_nxag/launch_env.json")).items()))')"
    for m in baked runtime; do env $E USE_CHOREONOID=1 OMP_NUM_THREADS=1 SUCTION_MODE=$m timeout -k 10 300 \\
        /choreonoid_ws/install/bin/choreonoid --no-window --python scripts/probe_suction_mass.py > out/probe_suction_$m.log 2>&1; done
    python3 scripts/probe_suction_mass.py --compare
"""
import copy
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CFG = os.path.join(ROOT, 'design_opt/cfg/pusher_tripo_v3_reallen_pay15_fixlen_nxag.yml')
XML = os.path.join(ROOT, 'assets/mujoco_envs/e2e_a1v_phys_arm171.xml')
PAY = 15.0
Q_A = [2.9671, 1.2770, -0.5411, 0.0328]     # 読み 72 の arm_init_qpos
FRAME_SKIP = 4
N_STEP = 50
MID_STEP = 12                                # (c) で吸わせる step
OUT = os.path.join(ROOT, 'out')


def build(payload):
    from khrylib.robot.xml_robot import Robot
    cfg = copy.deepcopy(yaml.safe_load(open(CFG))['robot'])
    cfg['payload_mass'] = payload
    r = Robot(cfg, XML)
    r.sync_node()
    tip = r.bodies[-1]
    caps = [g for g in tip.geoms if g.type == 'capsule']
    r_p = np.asarray(caps[0].end - tip.pos, float)          # 荷物の点（先端の body の局所座標。xml_robot と同じ置き方）
    return r.export_xml_string().decode(), tip.name, r_p


def add_point_mass(m, c, I, mp, rp):
    """リンクの (m, 重心 c, 重心まわりの慣性 I) に点質量 mp を局所座標 rp に足した値。平行軸の定理。"""
    m2 = m + mp
    c2 = (m * c + mp * rp) / m2
    def shift(mass, d):
        return mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    I2 = I + shift(m, c - c2) + shift(mp, rp - c2)
    return m2, c2, I2


def ctrl_at(k, n):
    """最初の step は指令 0。⚠️ AIST の ABM は、tick の加速度を前の tick の終わりに計算した量で出す（ForwardDynamicsABM::calcNextState が
    calcABMLastHalf → 積分 → calcABMFirstHalf の順）。Python から q・dq・質量を書き換えると、次の 1 tick だけ書き換える前の量で動く。
    開始は reset の姿勢（まっすぐ上・速さ 0）の量が残るので、指令 0 なら質量に依らず加速度 0 になり、2 つのモードの差がこの遅れから出ない。"""
    if k == 0:
        return np.zeros(n)
    ph = np.arange(n) * 1.3
    return np.clip(0.8 * np.sin(2 * np.pi * k / 25.0 + ph), -1, 1)


def tip_link(world, tipname):
    b = world._sim_body_entries[0][0].body()
    for k in range(b.numLinks):
        if b.link(k).name == tipname:
            return b, b.link(k)
    raise RuntimeError(f'先端のリンク {tipname} が無い: {[b.link(k).name for k in range(b.numLinks)]}')


def kinetic(b):
    """全リンクの運動エネルギー（並進は重心の速さ、回転は世界座標の慣性）。"""
    e = 0.0
    for k in range(b.numLinks):
        L = b.link(k)
        R = np.asarray(L.R, float)
        w = np.asarray(L.w, float)
        vc = np.asarray(L.v, float) + np.cross(w, R @ np.asarray(L.c, float))
        Iw = R @ np.asarray(L.I, float) @ R.T
        e += 0.5 * L.m * vc @ vc + 0.5 * w @ Iw @ w
    return e


def run(mode):
    from khrylib.rl.envs.common.mujoco_env_choreonoid import ChoreonoidSimWorld
    xml, tipname, r_p = build(PAY if mode == 'baked' else 0.0)
    w = ChoreonoidSimWorld()
    info = w.load_model(xml, FRAME_SKIP)
    nq, nu = info['nq'], len(w.actuators_map)
    print(f'[probe] モード {mode}: nq {nq}・駆動 {nu}・先端 {tipname}・荷物の点（局所）{np.round(r_p, 4).tolist()}', flush=True)

    def reset_to_A():
        resp = w.reset()
        q = np.array(resp['qpos'], float)
        q[:len(Q_A)] = Q_A
        q[nq - 2] += 100.0                               # 箱を退避（cube_x_offset=100 と同じ）
        w.set_state_cmd(q.tolist(), [0.0] * nq)

    out = {}
    reset_to_A()
    b, L = tip_link(w, tipname)
    m0, c0, I0 = float(L.m), np.asarray(L.c, float).copy(), np.asarray(L.I, float).copy()
    out['link_m'], out['link_c'], out['link_I'] = m0, c0, I0
    print(f'[probe] 先端のリンク（開始時）: m {m0:.6f}・c {np.round(c0, 6).tolist()}・I の対角 {np.round(np.diag(I0), 6).tolist()}', flush=True)

    if mode == 'runtime':
        m2, c2, I2 = add_point_mass(m0, c0, I0, PAY, r_p)
        L.setMass(m2); L.setCenterOfMass(c2); L.setInertia(I2)
        print(f'[probe] ⭐ 書き換えた: m {m0:.4f} → {float(L.m):.6f}・c → {np.round(np.asarray(L.c), 6).tolist()}・'
              f'I の対角 → {np.round(np.diag(np.asarray(L.I)), 6).tolist()}', flush=True)
        out['link_m'], out['link_c'], out['link_I'] = float(L.m), np.asarray(L.c, float).copy(), np.asarray(L.I, float).copy()

    traj = []
    for k in range(N_STEP):
        resp = w.step(ctrl_at(k, nu).tolist(), FRAME_SKIP)
        traj.append(np.array(resp['qpos'][:len(Q_A)], float))
    out['traj'] = np.array(traj)
    print(f'[probe] (a) 軌跡 {N_STEP} step: 最後の関節角 {np.round(np.degrees(traj[-1]), 3).tolist()} [deg]', flush=True)

    if mode == 'runtime':
        # (b) reset で 0 kg に戻るか
        reset_to_A()
        b, L = tip_link(w, tipname)
        out['reset_m'] = float(L.m)
        print(f'[probe] (b) reset の後の先端のリンクの質量 {float(L.m):.6f}（期待 {m0:.6f}）'
              f' {"✅ 戻った" if abs(float(L.m) - m0) < 1e-9 else "⛔ 戻っていない"}', flush=True)
        # (c) 動いている途中で吸わせる
        e_hist = []
        for k in range(N_STEP):
            if k == MID_STEP:
                b, L = tip_link(w, tipname)
                R = np.asarray(L.R, float)
                v_tip = np.asarray(L.v, float) + np.cross(np.asarray(L.w, float), R @ r_p)
                e0 = kinetic(b)
                m2, c2, I2 = add_point_mass(float(L.m), np.asarray(L.c, float), np.asarray(L.I, float), PAY, r_p)
                L.setMass(m2); L.setCenterOfMass(c2); L.setInertia(I2)
                e1 = kinetic(b)
                exp = 0.5 * PAY * v_tip @ v_tip
                out['mid'] = np.array([e0, e1, exp, np.linalg.norm(v_tip)])
                print(f'[probe] (c) step {k} で吸わせた: 先端の速さ {np.linalg.norm(v_tip):.3f} m/s・運動エネルギー {e0:.3f} → {e1:.3f} J'
                      f'（跳び {e1 - e0:.3f} J、期待 ½ m |v|² = {exp:.3f} J）', flush=True)
            resp = w.step(ctrl_at(k, nu).tolist(), FRAME_SKIP)
            e_hist.append(kinetic(tip_link(w, tipname)[0]))
        q = np.array(resp['qpos'][:len(Q_A)], float)
        out['mid_finite'] = bool(np.isfinite(q).all())
        print(f'[probe] (c) 吸わせた後も有限か: {"✅" if np.isfinite(q).all() else "⛔ NaN"}・最後の関節角 {np.round(np.degrees(q), 2).tolist()}', flush=True)

    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f'probe_suction_{mode}.npz'), **out)
    print(f'[probe] 書いた: out/probe_suction_{mode}.npz', flush=True)


def compare():
    a = np.load(os.path.join(OUT, 'probe_suction_baked.npz'))
    b = np.load(os.path.join(OUT, 'probe_suction_runtime.npz'))
    dm = abs(float(a['link_m']) - float(b['link_m']))
    dc = np.abs(a['link_c'] - b['link_c']).max()
    dI = np.abs(a['link_I'] - b['link_I']).max()
    print(f'(a)① 先端のリンク baked m {float(a["link_m"]):.6f} / runtime {float(b["link_m"]):.6f}（差 {dm:.2e}）・c の差の最大 {dc:.2e} m・I の差の最大 {dI:.2e} kg·m²'
          f' {"✅" if dm < 1e-4 and dc < 1e-5 and dI < 1e-5 else "❌"}（XML の inertial は小数 4 桁に丸めるので 1e-4 まで許す）')
    d = np.degrees(np.abs(a['traj'] - b['traj']))
    print(f'(a)② 関節角の差（{len(d)} step）: 最大 {d.max():.3e}°（step {int(d.max(1).argmax())}）・最後の step {d[-1].max():.3e}°'
          f'・関節角の動いた幅 {np.degrees(np.ptp(a["traj"], 0)).round(1).tolist()}° {"✅" if d.max() < 1e-3 else "❌"}')
    print(f'(b) reset の後の質量 {float(b["reset_m"]):.6f}')
    e0, e1, exp, v = b['mid']
    print(f'(c) 先端 {v:.3f} m/s で吸わせた: 運動エネルギー {e0:.3f} → {e1:.3f} J（跳び {e1 - e0:.3f}、期待 {exp:.3f}）・有限 {bool(b["mid_finite"])}')


if __name__ == '__main__':
    if '--compare' in sys.argv:
        compare()
    else:
        try:
            run(os.environ.get('SUCTION_MODE', 'baked'))
        except Exception as e:
            import traceback; traceback.print_exc(); print(f'⛔ 例外 {e!r}', flush=True)
        os._exit(0)
