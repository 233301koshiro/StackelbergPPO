#!/usr/bin/env python3
"""動く吸着点（コンベア、`pusher.py` の `suction_pick_vel`）が意図どおりに動くかを、学習なしで確かめる（2026-12-18、
系譜 9-380 の課題 ③）。GPU なし。約 1 分。雛形は `probe_suction_env.py`（止まった P、12-15）。

腕は P の姿勢（読み 74 の A、先端 (0.5657, 0.5657, 0.8)）に関節の PID で止めておき、吸着点のほうを動かして先端を通らせる。

  ① P(t) = P0 + v·t になっているか（実行の段の経過時間で）
  ② 遅い P（相対 0.04 m/s ≤ 0.05）は、先端の 1 cm 以内に来た step で吸う。吸った時刻が幾何の見込みと合うか
  ③ 速い P（相対 0.2 m/s ＞ 0.05）は、先端を通り過ぎても吸わない
  ④ 吸う前の報酬 fwd_cube = −(|先端−P(t)| + |P(t)−B|)
  ⑤ 観測の相対位置（body 0 の 11〜13 番）が、吸う前は P(t) − 先端、吸った後は 0
  ⑥ 指定なし（v を書かない）では P が動かない（12-15 の実装と同じ）

    E="$(python3 -c 'import json;print(" ".join(f"{k}={v}" for k,v in json.load(open("single_run/smoke_armA90_p0/launch_env.json")).items()))')"
    env $E USE_CHOREONOID=1 OMP_NUM_THREADS=1 timeout -k 10 300 /choreonoid_ws/install/bin/choreonoid --no-window \\
        --python scripts/probe_suction_moving.py > out/probe_suction_moving.log 2>&1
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
TIP_A = np.array([0.5657, 0.5657, 0.8])               # Q_P のときの先端（probe_suction_env.py と同じ）
B = np.array([0.5657, -0.5657, 0.8])
Q_P = np.array([0.7854, 1.2770, -0.5411, 0.0328])
Q_B = [-0.7854, 1.2770, -0.5411, 0.0328]
LEAD = 0.10                                           # P0 を先端から +y に 10 cm ずらし、−y へ流す


def make_env(vel, scratch):
    from design_opt.utils.config import Config
    from design_opt.envs import env_dict
    d = yaml.safe_load(open(f'{SRC}/.hydra/config.yaml'))
    d.pop('restore_dir', None)
    d.setdefault('reward_specs', {})
    P0 = (TIP_A + np.array([0.0, LEAD, 0.0])).tolist() if vel is not None else TIP_A.tolist()
    d['reward_specs'].update({'suction_pick': P0, 'suction_mass': 15.0, 'suction_radius': 0.01, 'suction_max_speed': 0.05})
    if vel is not None:
        d['reward_specs']['suction_pick_vel'] = vel
    d.setdefault('env_specs', {})['arm_init_qpos'] = Q_B
    cfg = Config(OmegaConf.create(d), ROOT, scratch)
    env = env_dict[cfg.env_name](cfg, None)
    env.seed(0)
    return env, np.array(P0)


def run_case(env, P0, vel, nstep, label):
    nb = len(env.robot.bodies)
    adim = env.control_action_dim + env.attr_design_dim + 1
    env.reset()
    env.transit_attribute_transform()
    assert env.transit_execution() is not False
    qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
    qpos[:4], qvel[:4] = Q_P, 0
    qvel[4:] = 0
    env.set_state(qpos, qvel)
    env._suction_prev_tip = np.asarray(env._arm_tip_pos, float).copy()
    integ = np.zeros(4)
    rows = []
    v = np.zeros(3) if vel is None else np.array(vel, float)
    for k in range(nstep):
        q, dq = env.data.qpos[:4], env.data.qvel[:4]
        e = Q_P - q
        integ = integ + e * env.dt
        u = np.clip(5.0 * e + 10.0 * integ - 0.2 * dq, -1, 1)
        a = np.zeros((nb, adim))
        for i in range(1, nb):
            a[i, 0] = u[i - 1] if i - 1 < 4 else 0.0
        ob, r, term, trunc, info = env.step(a)
        tip = np.asarray(env._arm_tip_pos, float)
        P_exp = P0 + v * env.control_nsteps * env.dt
        rel = np.asarray(env.get_sim_obs()[0][11:14], float)
        rows.append(dict(k=env.control_nsteps, on=bool(env._suction_on), P=env._suction_P().copy(), P_exp=P_exp, tip=tip,
                         fwd=float(info['reward_breakdown'][0]), rel=rel))
        if term or trunc:
            break
    k_on = next((r['k'] for r in rows if r['on']), None)
    print(f'[{label}] v {v.tolist()} m/s・dt {env.dt} s・{len(rows)} step・吸った step {k_on}', flush=True)
    return rows, k_on


def main():
    ok = {}
    sc = '/tmp/claude-0/s/830954292008/scratchpad/probe_suction_moving_job'
    # ② 遅い P
    env, P0 = make_env([0.0, -0.04, 0.0], sc + '_slow')
    rows, k_on = run_case(env, P0, [0.0, -0.04, 0.0], 150, '遅い P')
    errP = max(np.linalg.norm(r['P'] - r['P_exp']) for r in rows)
    ok['①'] = errP < 1e-9
    print(f'① P(t) と P0 + v·t の差の最大 {errP:.2e} m', flush=True)
    # 吸うのは |先端 − P(t)| ≤ 1 cm になった最初の step のはず（先端は PID でほぼ止まっている）
    k_geo = next((r['k'] for r in rows if np.linalg.norm(r['tip'] - r['P']) <= 0.01), None)
    ok['②'] = k_on is not None and k_on == k_geo
    if k_on is not None:
        r = rows[k_on - 1]
        print(f'② 吸った step {k_on}（|先端−P(t)| ≤ 1 cm に入った最初の step {k_geo}。時刻 {k_on * env.dt:.2f} s、'
              f'見込み (0.10 − 0.01)/0.04 = 2.25 s 前後）・その時の距離 {np.linalg.norm(r["tip"] - r["P"]) * 1000:.1f} mm', flush=True)
    pre = [r for r in rows if not r['on']]
    post = [r for r in rows if r['on']]
    err_fwd = max(abs(r['fwd'] + np.linalg.norm(r['tip'] - r['P']) + np.linalg.norm(r['P'] - B)) for r in pre)
    ok['④'] = err_fwd < 1e-6
    print(f'④ 吸う前の fwd_cube と −(|先端−P(t)|+|P(t)−B|) の差の最大 {err_fwd:.2e}（{len(pre)} step）', flush=True)
    err_rel = max(np.linalg.norm(r['rel'] - (r['P'] - r['tip'])) for r in pre)
    post_rel = max((np.linalg.norm(r['rel']) for r in post), default=float('nan'))
    ok['⑤'] = err_rel < 1e-6 and post and post_rel == 0.0
    print(f'⑤ 観測の相対位置: 吸う前 P(t)−先端 との差の最大 {err_rel:.2e}・吸った後の大きさの最大 {post_rel}', flush=True)

    # ③ 速い P（相対 0.2 m/s）は通り過ぎても吸わない
    env3, P03 = make_env([0.0, -0.2, 0.0], sc + '_fast')
    rows3, k3 = run_case(env3, P03, [0.0, -0.2, 0.0], 60, '速い P')
    dmin = min(np.linalg.norm(r['tip'] - r['P']) for r in rows3)
    ok['③'] = k3 is None and dmin <= 0.01
    print(f'③ 速い P: 吸った step {k3}（期待 None）・先端と P(t) の最小距離 {dmin * 1000:.1f} mm（1 cm 以内を通ったこと）', flush=True)

    # ⑥ 指定なし: P は動かない
    env6, P06 = make_env(None, sc + '_static')
    rows6, k6 = run_case(env6, P06, None, 20, '止まった P')
    ok['⑥'] = max(np.linalg.norm(r['P'] - P06) for r in rows6) == 0.0 and not env6._suction_moving
    print(f'⑥ 指定なし: P の移動の最大 {max(np.linalg.norm(r["P"] - P06) for r in rows6)}・動く印 {env6._suction_moving}', flush=True)
    print('判定 ' + ' '.join(f'{k}{"✅" if v else "❌"}' for k, v in sorted(ok.items())), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc(); print(f'⛔ 例外 {e!r}', flush=True)
    os._exit(0)
