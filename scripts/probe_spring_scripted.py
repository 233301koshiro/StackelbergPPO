#!/usr/bin/env python3
"""ばねの箱（系譜 9-354・9-374）で、学習した形が「物理的にできる」かを、手で書いた制御で確かめる。学習はしない。

問い（系譜 9-374 の次の手 A）: k 350 は静力学では保てるはずなのに、学習は 12 本とも目標（箱の y を 0.30 m へ）に届かなかった。
  - 手で書いた制御で届く → 形はできる。届かないのは学習が詰まったから（9-374 の (iii)）
  - 手で書いた制御でも届かない → この形では無理（(ii)）か、静力学の下界が甘い

制御（実行フェーズ）:
  - step < PROBE_SWITCH（既定 30）: 学習した方策のまま（近づいて箱に当てるところまで。best の 50 話で全話が当てている）
  - それ以降: 旋回（body `1`）は指令 +1（上限。学習した方策も +1 を超えて切られていた）。
    肩・肘・手首（`11`・`111`・`1111`）は切り替えた時点の角度を PD で保つ（学習した方策のように下へ押し付けない）。
    `PROBE_LIFT`（rad、既定 0）を肩の目標角に足す（腕を床から浮かせる向きを符号で試す。出力に手首の高さを出す）
  - `PROBE_MODE=forward`（12-14 に足した）: 学習した方策を使わず、最初から手で書く。学習した姿勢は旋回 +180°（可動域 ±180° の端）から
    腕を後ろへ反らせて箱に当てており、押し込むには端を越えて回る必要がある。そこで腕を前へ倒す姿勢（肩 +84°・肘 −60°・手首 −80°、
    上腕がほぼ水平に高さ 0.14〜0.24 m で箱の横を通る。順運動学で選んだ）を旋回 0° の近くで取る。
      0〜40 step: 腕を立てたまま、旋回を箱の −y の面の外側へ（箱の手前の角 x − 0.15 で、腕の軸が面から 上腕の半径 ＋ PROBE_MARGIN〔既定 5 cm〕。2 cm・中心で測ると下ろす途中で箱の手前の面に当たり 3 話中 2 話で箱を +x へはじいた）
      40〜100 step: 肩・肘・手首を上の姿勢へ（旋回は保つ）
      100 step〜: 旋回の指令 ＝ ばねの見込みの前向き ＋ 箱の y の誤差の比例 − 旋回の速さの減衰（±1 で切る）、肩・肘・手首は保つ
    （制御は箱の位置を見てよい。問いは「この形で物理的にできるか」で、学習の観測と同じである必要はない）
  - `PROBE_GEAR=150` で実行に入った瞬間に 4 関節のギア比を 150 に差し替える（設計の範囲の上限。既定は学習した値のまま）
  - 手で書いた制御の係数: `PROBE_KP`（関節角の誤差の比例、既定 5.0）・`PROBE_KD`（関節の速さの減衰、既定 0.5）・
    `PROBE_KB`（forward の型で旋回の指令に掛ける箱の y の誤差の比例、既定 10）。
  - forward の型で保つ姿勢: `PROBE_Q11`・`PROBE_Q111`・`PROBE_Q1111`（肩・肘・手首の目標角 deg、既定 84・−60・−80）

出すもの（話ごと）: 箱の最初と最後の xy・目標 (1.0, 0.30) までの距離 d_end（届いた ＝ ≤ 0.05 m、judge_reading59.py と同じ）・
  手首の原点の高さ（最後と最小）・旋回の角度の変化。最後に d_end の中央値。

    EVAL_RESTORE_DIR=single_run/e2e_a1v_spring350_cw1_nxagv PROBE_EPISODES=5 \\
    USE_CHOREONOID=1 OMP_NUM_THREADS=1 timeout -k 10 900 nice -n 10 /choreonoid_ws/install/bin/choreonoid \\
        --no-window --python scripts/probe_spring_scripted.py > /tmp/probe_spring_scripted.log 2>&1

⚠️ 物理の環境変数は run の `launch_env.json` から読む（学習と同じ物理。ばねの k もここから）。
⚠️ Choreonoid 経由なので引数は渡せない（Bug 36）。出力はファイルへリダイレクトする（Bug 43）。末尾は os._exit(0)。
"""
import json
import os
import sys
import traceback

sys.path.append(os.getcwd())
os.environ['USE_CHOREONOID'] = '1'
restore_dir = os.environ['EVAL_RESTORE_DIR']
_le = os.path.join(restore_dir, 'launch_env.json')
if os.path.exists(_le):
    for _k, _v in json.load(open(_le)).items():
        os.environ.setdefault(_k, _v)

TGT = (1.0, 0.30)
ARM = ['1', '11', '111', '1111']


def main():
    import numpy as np
    import yaml
    import torch
    from omegaconf import OmegaConf
    from design_opt.utils.config import Config
    from design_opt.agents.genesis_agent import BodyGenAgent, tensorfy
    from design_opt.utils.tools import set_global_seed

    n_ep = int(os.environ.get('PROBE_EPISODES', '5'))
    sw = int(os.environ.get('PROBE_SWITCH', '30'))
    lift = float(os.environ.get('PROBE_LIFT', '0'))
    kp = float(os.environ.get('PROBE_KP', '5.0'))
    kd = float(os.environ.get('PROBE_KD', '0.5'))
    gear_ovr = os.environ.get('PROBE_GEAR')
    scripted = os.environ.get('PROBE_POLICY_ONLY') != '1'
    mode = os.environ.get('PROBE_MODE', 'hold')
    import math
    POSE = {'11': math.radians(float(os.environ.get('PROBE_Q11', '84'))),
            '111': math.radians(float(os.environ.get('PROBE_Q111', '-60'))),
            '1111': math.radians(float(os.environ.get('PROBE_Q1111', '-80')))}
    kb = float(os.environ.get('PROBE_KB', '10'))   # 1 なら最後まで学習した方策（対照: 再生と同じ値が出るか）

    FLAGS = OmegaConf.create(yaml.safe_load(open(f'{restore_dir}/.hydra/config.yaml')))
    d = OmegaConf.to_container(FLAGS, resolve=True)
    d.pop('restore_dir', None)
    cfg = Config(OmegaConf.create(d), os.getcwd(), restore_dir)
    cfg.restore_dir = restore_dir
    cfg.control_prior = False
    cfg.morph_prior = False
    torch.set_default_dtype(torch.float64)
    set_global_seed(cfg.seed)
    agent = BodyGenAgent(cfg=cfg, dtype=torch.float64, device=torch.device('cpu'),
                         seed=cfg.seed, num_threads=1, training=False, checkpoint='best')
    env = agent.env
    print(f'[probe] {restore_dir}  k={os.environ.get("CNOID_CUBE_SPRING_K")}  切り替え step {sw}  肩の目標角に {lift:+.3f} rad  '
          f'PD kp={kp} kd={kd}  型 {mode}  ギア比の差し替え {gear_ovr or "なし"}  {"手で書いた制御" if scripted else "⚠️ 対照: 最後まで学習した方策"}', flush=True)

    res = []
    for k in range(n_ep):
        state = env.reset()
        t_exec = 0
        qstar = None
        c0 = None
        yaw0 = None
        wz = []
        for _ in range(cfg.skel_transform_nsteps + 2 + 1200):
            in_exec = env.stage == 'execution'
            sv = tensorfy([state])
            if agent.obs_norm is not None:
                sv = agent.normalize_observation(sv)
            with torch.no_grad():
                action = agent.policy_net.select_action(sv, mean_action=True).numpy().astype(np.float64)
            if in_exec:
                names = [b.name for b in env.robot.bodies]
                qadr = {}
                for n in ARM:
                    bid = list(env.model.body_names).index(n)
                    qadr[n] = int(env.model.jnt_qposadr[env.model.body_jntadr[bid]])
                if t_exec == 0:
                    if gear_ovr:
                        for _ai in env._world.actuators_map.values():
                            _ai['gear'] = float(gear_ovr)
                    if k == 0:
                        print('[probe] 実行時のギア比: ' + ', '.join(f"{jn} {float(a['gear']):.1f}" for jn, a in env._world.actuators_map.items()), flush=True)
                    c0 = np.asarray(env.get_body_com('cube'), float).copy()
                    yaw0 = float(env.data.qpos[qadr['1']])
                if scripted and mode == 'forward':
                    q = {n: float(env.data.qpos[qadr[n]]) for n in ARM}
                    v = {n: float(env.data.qvel[qadr[n]]) for n in ARM}
                    cb = np.asarray(env.get_body_com('cube'), float)
                    if qstar is None:
                        qstar = dict(q)          # 腕を立てた最初の角度
                        y0 = float(cb[1])         # ばねの自然長（各話の初期位置）
                        psi0 = math.atan2(y0 - 0.15 - 0.0713 - float(os.environ.get('PROBE_MARGIN', '0.05')), float(cb[0]) - 0.15)   # 箱の手前の角（x − 半寸法）で隙間を取る
                        print(f'[probe] 話 {k + 1}: 箱の初期 {cb[:2].round(3).tolist()} → 近づく旋回 {math.degrees(psi0):+.1f}°', flush=True)
                    g = {jn.split('_')[0]: float(a['gear']) for jn, a in env._world.actuators_map.items()}
                    tgt = dict(qstar)
                    if t_exec < 40:
                        tgt['1'] = psi0
                    else:
                        tgt.update(POSE)
                    for i, n in enumerate(names):
                        if n not in ARM:
                            continue
                        if n == '1' and t_exec >= 100:
                            uff = 350.0 * max(0.0, float(cb[1]) - y0) * float(cb[0]) / g['1']
                            action[i, 0] = float(np.clip(uff + kb * (TGT[1] - float(cb[1])) - kd * v['1'], -1.0, 1.0))
                        elif n == '1':
                            action[i, 0] = float(np.clip(kp * (psi0 - q['1']) - kd * v['1'], -1.0, 1.0))
                        else:
                            action[i, 0] = float(np.clip(kp * (tgt[n] - q[n]) - kd * v[n], -1.0, 1.0))
                    if t_exec in (0, 40, 100, 150, 250, 500, 999):
                        print(f'[probe]   t {t_exec}: 旋回 {math.degrees(q["1"]):+.1f}°  肩 {math.degrees(q["11"]):+.1f}°  肘 {math.degrees(q["111"]):+.1f}°  '
                              f'手首 {math.degrees(q["1111"]):+.1f}°  箱 {cb[:2].round(3).tolist()}  肘の高さ {float(np.asarray(env._body_xpos["111"], float)[2]):.3f} m', flush=True)
                elif scripted and t_exec >= sw:
                    q = {n: float(env.data.qpos[qadr[n]]) for n in ARM}
                    v = {n: float(env.data.qvel[qadr[n]]) for n in ARM}
                    if qstar is None:
                        qstar = dict(q)
                        qstar['11'] += lift
                        print(f'[probe] 話 {k + 1}: 切り替え時の角度 ' + ', '.join(f'{n} {q[n]:+.3f}' for n in ARM)
                              + f'  箱 {np.asarray(env.get_body_com("cube"), float)[:2].round(3).tolist()}', flush=True)
                    for i, n in enumerate(names):
                        if n == '1':
                            action[i, 0] = 1.0
                        elif n in ('11', '111', '1111'):
                            action[i, 0] = float(np.clip(kp * (qstar[n] - q[n]) - kd * v[n], -1.0, 1.0))
                t_exec += 1
                wz.append(float(np.asarray(env._body_xpos['1111'], float)[2]))
            state, reward, term, trunc, info = env.step(action)
            if term or trunc:
                break
        c1 = np.asarray(env.get_body_com('cube'), float)
        dend = float(np.hypot(c1[0] - TGT[0], c1[1] - TGT[1]))
        yaw1 = float(env.data.qpos[qadr['1']])
        res.append(dend)
        print(f'[probe] 話 {k + 1}: step {t_exec}  箱 {c0[:2].round(3).tolist()} → {c1[:2].round(3).tolist()}  d_end {dend:.3f} m'
              f'{"  ✅ 届いた" if dend <= 0.05 else ""}  手首の高さ 最後 {wz[-1]:.3f}・最小 {min(wz):.3f} m  '
              f'旋回 {np.degrees(yaw0):+.1f}° → {np.degrees(yaw1):+.1f}°', flush=True)
    res = np.array(res)
    print(f'[probe] d_end の中央値 {np.median(res):.3f} m [最小 {res.min():.3f}, 最大 {res.max():.3f}]  届いた {int((res <= 0.05).sum())}/{len(res)} 話', flush=True)


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stdout.flush()
finally:
    sys.stdout.flush()
    os._exit(0)
