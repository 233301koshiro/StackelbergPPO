#!/usr/bin/env python3
"""仮想の吸盤を入れた到達の環境（`pusher.py` の `suction_pick`）が、意図どおりに吸う・報酬がつながる・観測に立つ・元に戻るかを、
学習なしで確かめる（2026-12-15、タスク設計と報酬関数.md「仮想の吸盤」）。GPU なし。約 1 分。

雛形は読み 74 の試運転 `smoke_armA90_p0` の設定（荷物 0 kg・ギア比 100）。出発を B の姿勢（旋回 −45°）、P を読み 74 の A の先端
(0.5657, 0.5657, 0.8)、目標を B (0.5657, −0.5657, 0.8) にする。荷物 15 kg・半径 0.01 m・速さ 0.05 m/s。

  ① 速い先端は吸わない: P の姿勢に旋回 1 rad/s の速さで置いて 1 step
  ② 止まっていれば吸う: P の姿勢で関節の PD で保ち、吸った step・距離・速さ・質量
  ③ 吸う前後の報酬（fwd_cube）がつながるか（差は半径以内のはず）・観測の吸った印
  ④ 吸った後に保つと、15 kg で肩が垂れる（重さが効いた）
  ⑤ 体を作り直さない話の切り替え（reset_state）で質量が元へ戻る・⑥ 作り直す reset（reset）でも元の質量

    E="$(python3 -c 'import json;print(" ".join(f"{k}={v}" for k,v in json.load(open("single_run/smoke_armA90_p0/launch_env.json")).items()))')"
    env $E USE_CHOREONOID=1 OMP_NUM_THREADS=1 timeout -k 10 300 /choreonoid_ws/install/bin/choreonoid --no-window \\
        --python scripts/probe_suction_env.py > out/probe_suction_env.log 2>&1
"""
import os
import sys

import numpy as np
import yaml
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

SRC = 'single_run/smoke_armA90_p0'
P = [0.5657, 0.5657, 0.8]
Q_P = np.array([0.7854, 1.2770, -0.5411, 0.0328])    # 読み 74 の A（先端が P）
Q_B = [-0.7854, 1.2770, -0.5411, 0.0328]             # 先端が B


def main():
    from design_opt.utils.config import Config
    from design_opt.envs import env_dict
    d = yaml.safe_load(open(f'{SRC}/.hydra/config.yaml'))
    d.pop('restore_dir', None)
    d.setdefault('reward_specs', {})
    d['reward_specs'].update({'suction_pick': P, 'suction_mass': 15.0, 'suction_radius': 0.01, 'suction_max_speed': 0.05})
    d.setdefault('env_specs', {})['arm_init_qpos'] = Q_B
    cfg = Config(OmegaConf.create(d), ROOT, '/tmp/claude-0/s/843738245953/scratchpad/probe_suction_env_job')
    env = env_dict[cfg.env_name](cfg, None)
    env.seed(0)
    nb = len(env.robot.bodies)
    adim = env.control_action_dim + env.attr_design_dim + 1
    tip = env.robot.bodies[-1].name
    w = env._world
    m_base = w.get_link_inertia(tip)[0]
    print(f'[env] 先端のリンク {tip} の質量 {m_base:.4f} kg・body {nb}・行動の次元 {adim}', flush=True)

    def start_exec():
        env.reset()
        env.transit_attribute_transform()
        assert env.transit_execution() is not False
        assert env.stage == 'execution'

    def put(q4, dq4):
        qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
        qpos[:4], qvel[:4] = q4, dq4
        qvel[4:] = 0
        env.set_state(qpos, qvel)
        env._suction_prev_tip = np.asarray(env._arm_tip_pos, float).copy()

    def act(ctrl4):
        a = np.zeros((nb, adim))
        for i, body in enumerate(env.robot.bodies[1:], start=1):
            a[i, 0] = ctrl4[i - 1] if i - 1 < 4 else 0.0
        return a

    integ = {'e': np.zeros(4)}

    def pd(q_ref):
        # 確かめ用の PID（指令 1 = ギア比 N·m）。⚠️ 微分を強くすると刻み 0.01 s に対して不安定になる（D 1.0 で振動した）
        q, dq = env.data.qpos[:4], env.data.qvel[:4]
        e = q_ref - q
        integ['e'] = integ['e'] + e * env.dt
        return np.clip(5.0 * e + 10.0 * integ['e'] - 0.2 * dq, -1, 1)

    ok = {}
    # ① 速い先端は吸わない
    start_exec()
    put(Q_P, [1.0, 0, 0, 0])
    _, r, *_ , info = env.step(act(np.zeros(4)))
    d1 = np.linalg.norm(env._arm_tip_pos - np.array(P))
    ok['①'] = not env._suction_on
    print(f'① 旋回 1 rad/s で P に置いて 1 step: 吸った {env._suction_on}（期待 False）・P との距離 {d1 * 1000:.1f} mm', flush=True)

    # ② 止まっていれば吸う ③ 報酬がつながる
    start_exec()
    put(Q_P, [0, 0, 0, 0])
    hist = []
    tp_prev = np.asarray(env._arm_tip_pos, float)
    for k in range(120):
        ob, r, term, trunc, info = env.step(act(pd(Q_P)))
        tp = np.asarray(env._arm_tip_pos, float)
        if k < 40 and k % 3 == 0:
            print(f'   step {k} 距離 {np.linalg.norm(tp - np.array(P)) * 1000:.1f} mm・速さ {np.linalg.norm(tp - tp_prev) / env.dt:.3f} m/s', flush=True)
        tp_prev = tp
        hist.append((k, bool(env._suction_on), float(info['reward_breakdown'][0]), float(np.linalg.norm(tp - np.array(P))),
                     float(env.data.qpos[1]), float(env.get_sim_obs()[0][-3])))
        if term or trunc:
            break
    k_on = next((h[0] for h in hist if h[1]), None)
    ok['②'] = k_on is not None
    print(f'② P の姿勢で PD で保つ: 吸った step {k_on}（話の中の step {env._suction_step}）・先端のリンクの質量 {w.get_link_inertia(tip)[0]:.4f} kg', flush=True)
    for h in hist[max(0, (k_on or 0) - 3):(k_on or 0) + 3]:
        print(f'   step {h[0]:2d} 吸った {h[1]!s:5} fwd_cube {h[2]:+.4f}・P との距離 {h[3] * 1000:6.1f} mm・肩 {np.degrees(h[4]):7.2f}°・観測の印 {h[5]:.0f}', flush=True)
    if k_on is not None and k_on > 0:
        jump = hist[k_on][2] - hist[k_on - 1][2]
        ok['③'] = abs(jump) < 0.02 and hist[k_on][5] == 1.0 and hist[k_on - 1][5] == 0.0
        print(f'③ 吸う前後の fwd_cube の差 {jump:+.4f}（|PB| = {np.linalg.norm(np.array(P) - np.array([0.5657, -0.5657, 0.8])):.4f} m。差は半径＋1 step の動き以内のはず）', flush=True)
    sh = [np.degrees(h[4]) for h in hist]
    ok['④'] = k_on is not None and abs(sh[-1] - np.degrees(Q_P[1])) > 3 * abs(sh[max(0, k_on - 1)] - np.degrees(Q_P[1]))
    print(f'④ 肩の角度: 吸う直前 {sh[max(0, (k_on or 1) - 1)]:.2f}° → 最後 {sh[-1]:.2f}°（目標 {np.degrees(Q_P[1]):.2f}°。吸った後に垂れれば重さが効いた）', flush=True)

    # ⑤ 体を作り直さない切り替え
    env.reset_state(True)
    m5 = w.get_link_inertia(tip)[0]
    ok['⑤'] = abs(m5 - m_base) < 1e-9 and not env._suction_on
    print(f'⑤ reset_state の後の質量 {m5:.4f}（期待 {m_base:.4f}）・吸った {env._suction_on}', flush=True)
    # ⑥ 作り直す reset
    start_exec(); put(Q_P, [0, 0, 0, 0])
    integ['e'] = np.zeros(4)
    for _ in range(40):
        env.step(act(pd(Q_P)))
        if env._suction_on:
            break
    m_on = w.get_link_inertia(tip)[0]
    env.reset()
    m6 = w.get_link_inertia(tip)[0]
    ok['⑥'] = abs(m6 - m_base) < 1e-9 and m_on > m_base + 10
    print(f'⑥ 吸った後 {m_on:.4f} → reset の後 {m6:.4f}（期待 {m_base:.4f}）', flush=True)
    print('判定 ' + ' '.join(f'{k}{"✅" if v else "❌"}' for k, v in ok.items()), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc(); print(f'⛔ 例外 {e!r}', flush=True)
    os._exit(0)
