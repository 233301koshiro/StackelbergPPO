#!/usr/bin/env python3
"""傾きの制約（こぼさずに運ぶ、`pusher.py` の `tilt_max_deg`）が意図どおりに働くかを、学習なしで確かめる（2026-12-18、
系譜 9-380 の ②）。GPU なし。約 1 分。雛形は読み 74 の試運転 `smoke_armA90_p0`（荷物 0 kg・出発 A）。

  ① 実行の段の始めの傾きは 0°
  ② 旋回（鉛直軸）だけを回しても傾かない（縦の 3 関節を PID で保ち、旋回 1 rad/s の初速で 10 step、傾き ＜ 3°）
  ③ 手首を始めから 40° 曲げた姿勢に置くと、次の step で 40° 前後と出て、30° を超えたのでこぼれて話が終わる。
     その step の報酬が「その step の報酬 ＋ 残りの step × その時の距離の報酬」になっている
  ④ 手首を 20° にした姿勢では終わらない
  ⑤ 吸盤と組むと、吸う前は傾きを測らず（None）、吸った時の姿勢から測る
  ⑥ 指定なしでは info に傾きが出ない（既定は何もしない）
  ⑦ `tilt_spill_fill=start`（12-22、読み 84）: 1 step 動かした後に B の側へ旋回させ手首 40° でこぼすと、残りの step を
     こぼれた所ではなく運び始め（最初の step）の距離で埋める。2 話続けて、運び始めの距離が話ごとに取り直される

    E="$(python3 -c 'import json;print(" ".join(f"{k}={v}" for k,v in json.load(open("single_run/smoke_armA90_p0/launch_env.json")).items()))')"
    env $E USE_CHOREONOID=1 OMP_NUM_THREADS=1 timeout -k 10 300 /choreonoid_ws/install/bin/choreonoid --no-window \\
        --python scripts/probe_tilt_env.py > out/probe_tilt_env.log 2>&1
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
TH = 30.0
SC = '/tmp/claude-0/s/830954292008/scratchpad/probe_tilt_env_job'
Q_A = np.array([0.7854, 1.2770, -0.5411, 0.0328])     # 読み 74 の A（先端 (0.5657, 0.5657, 0.8)）
Q_B = [-0.7854, 1.2770, -0.5411, 0.0328]


def make_env(extra, tag):
    from design_opt.utils.config import Config
    from design_opt.envs import env_dict
    d = yaml.safe_load(open(f'{SRC}/.hydra/config.yaml'))
    d.pop('restore_dir', None)
    d.setdefault('reward_specs', {}).update(extra)
    if 'suction_pick' in extra:
        d.setdefault('env_specs', {})['arm_init_qpos'] = Q_B
    cfg = Config(OmegaConf.create(d), ROOT, SC + tag)
    env = env_dict[cfg.env_name](cfg, None)
    env.seed(0)
    return env


def start(env):
    env.reset()
    env.transit_attribute_transform()
    assert env.transit_execution() is not False


def put(env, q4, dq4):
    qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
    qpos[:4], qvel[:4] = q4, dq4
    qvel[4:] = 0
    env.set_state(qpos, qvel)
    if env._suction_enabled():
        env._suction_prev_tip = np.asarray(env._arm_tip_pos, float).copy()


def zero_act(env):
    nb = len(env.robot.bodies)
    return np.zeros((nb, env.control_action_dim + env.attr_design_dim + 1))


def main():
    ok = {}
    env = make_env({'tilt_max_deg': TH}, '_a')
    start(env)
    t0 = env._tilt_now()
    ok['①'] = t0 is not None and t0 < 1e-6
    print(f'① 実行の段の始めの傾き {t0}°（初期姿勢 {np.degrees(env.data.qpos[:4]).round(2).tolist()}）', flush=True)

    q_hold = env.data.qpos[:4].copy()
    put(env, q_hold, [1.0, 0, 0, 0])
    tmax, ended = 0.0, False
    integ = np.zeros(4)
    nb = len(env.robot.bodies)
    for _ in range(10):
        # 縦の 3 関節は PID で保つ（指令 0 だと重力で垂れて傾く）。旋回は指令 0 で初速のまま回す
        q, dq = env.data.qpos[:4], env.data.qvel[:4]
        e = q_hold - q
        integ = integ + e * env.dt
        u = np.clip(5.0 * e + 10.0 * integ - 0.2 * dq, -1, 1)
        u[0] = 0.0
        a = zero_act(env)
        for i in range(1, nb):
            a[i, 0] = u[i - 1] if i - 1 < 4 else 0.0
        _, r, term, trunc, info = env.step(a)
        tmax = max(tmax, info['tilt_deg'])
        ended = ended or term
    ok['②'] = tmax < 3.0 and not ended
    print(f'② 旋回 1 rad/s を与えて 10 step: 傾きの最大 {tmax:.3f}°・話が終わった {ended}（旋回 {np.degrees(env.data.qpos[0]):.1f}°）', flush=True)

    res = {}
    for wrist in (40.0, 20.0):
        start(env)
        q = env.data.qpos[:4].copy()
        q[3] += np.radians(wrist)
        put(env, q, [0, 0, 0, 0])
        n0 = env.control_nsteps
        _, r, term, trunc, info = env.step(zero_act(env))
        rest = int(env.cfg.done_condition.get('max_nsteps', 1000)) - int(env.control_nsteps)
        # その step だけの報酬（距離＋制御コスト）
        own = float(info['reward_breakdown'][0]) + float(info['reward_ctrl'])
        exp = own + rest * float(info['reward_breakdown'][0])
        res[wrist] = (info['tilt_deg'], term, info.get('spilled', False), r, exp, rest)
        print(f'   手首 +{wrist:.0f}°: 傾き {info["tilt_deg"]:.1f}°・終わった {term}・spilled {info.get("spilled", False)}・'
              f'報酬 {r:.3f}（期待 {exp:.3f}、残り {rest} step）・step {n0}→{env.control_nsteps}', flush=True)
    t40, term40, sp40, r40, e40, _ = res[40.0]
    ok['③'] = 35 < t40 < 45 and term40 and sp40 and abs(r40 - e40) < 1e-6
    print(f'③ 手首 40°: 傾き {t40:.1f}°・こぼれて終わった {term40 and sp40}・報酬が期待どおり {abs(r40 - e40) < 1e-6}', flush=True)
    t20, term20, sp20, r20, _, _ = res[20.0]
    ok['④'] = 15 < t20 < 25 and not term20 and not sp20
    print(f'④ 手首 20°: 傾き {t20:.1f}°・終わらない {not term20}', flush=True)

    env5 = make_env({'tilt_max_deg': TH, 'suction_pick': [0.5657, 0.5657, 0.8], 'suction_mass': 15.0,
                     'suction_radius': 0.01, 'suction_max_speed': 0.05}, '_s')
    start(env5)
    before = env5._tilt_now()
    put(env5, Q_A, [0, 0, 0, 0])
    integ = np.zeros(4)
    k_on, t_after = None, None
    nb = len(env5.robot.bodies)
    for k in range(60):
        q, dq = env5.data.qpos[:4], env5.data.qvel[:4]
        e = Q_A - q
        integ = integ + e * env5.dt
        u = np.clip(5.0 * e + 10.0 * integ - 0.2 * dq, -1, 1)
        a = zero_act(env5)
        for i in range(1, nb):
            a[i, 0] = u[i - 1] if i - 1 < 4 else 0.0
        _, r, term, trunc, info = env5.step(a)
        if env5._suction_on and k_on is None:
            k_on, t_after = env5.control_nsteps, info['tilt_deg']
            break
    ok['⑤'] = before is None and k_on is not None and t_after is not None and t_after < 1.0
    print(f'⑤ 吸盤と組む: 吸う前の傾き {before}（期待 None）・吸った step {k_on}・吸った step の傾き {t_after}', flush=True)

    env6 = make_env({}, '_n')
    start(env6)
    _, r, term, trunc, info = env6.step(zero_act(env6))
    ok['⑥'] = 'tilt_deg' not in info
    print(f'⑥ 指定なし: info に傾き {"tilt_deg" in info}（期待 False）', flush=True)
    env7 = make_env({'tilt_max_deg': TH, 'tilt_spill_fill': 'start'}, '_f')
    ok7 = []
    for ep, swing in enumerate((-0.6, -1.2)):
        start(env7)
        _, r, term, trunc, info = env7.step(zero_act(env7))
        d0 = float(info['reward_breakdown'][0])
        q = env7.data.qpos[:4].copy()
        q[0] = Q_A[0] + swing
        q[3] += np.radians(40.0)
        put(env7, q, [0, 0, 0, 0])
        _, r, term, trunc, info = env7.step(zero_act(env7))
        rest = int(env7.cfg.done_condition.get('max_nsteps', 1000)) - int(env7.control_nsteps)
        here = float(info['reward_breakdown'][0])
        own = here + float(info['reward_ctrl'])
        exp = own + rest * d0
        ok7.append(bool(term and info.get('spilled', False) and abs(r - exp) < 1e-6 and abs(here - d0) > 0.05))
        print(f'   話 {ep}: 運び始めの距離 {-d0:.3f} m・こぼれた所 {-here:.3f} m・傾き {info["tilt_deg"]:.1f}°・報酬 {r:.3f}（期待 {exp:.3f}、'
              f'こぼれた所で埋めると {own + rest * here:.3f}）', flush=True)
    ok['⑦'] = all(ok7)
    print(f'⑦ start: 運び始めの距離で埋めた {ok7}', flush=True)
    print('判定 ' + ' '.join(f'{k}{"✅" if v else "❌"}' for k, v in sorted(ok.items())), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc(); print(f'⛔ 例外 {e!r}', flush=True)
    os._exit(0)
