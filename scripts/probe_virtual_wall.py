#!/usr/bin/env python3
"""仮想の仕切り（柱を越えて運ぶ、`pusher.py` の `virtual_obstacles`・`obstacle_link_radius`・`obstacle_sweep`）が
意図どおりに働くかを、学習なしで確かめる（2026-12-18、系譜 9-380 の ⑤）。GPU なし。約 1 分。
雛形は読み 74 の試運転 `smoke_armA90_p0`（荷物 0 kg・出発 A は旋回 +45°・目標 B は −45°）。

仕切り WALL は旋回 0°（x 軸）に沿った半径方向の板: x 0.15〜1.15 m・厚さ 5 cm（y ±0.025）・高さ 0〜1.0 m。
A から B へ旋回すると必ず x 軸を横切る。

  ① 出発の姿勢（旋回 +45°）では、太さを入れても食い込み 0
  ② 旋回 0° で腕を A の形のまま伸ばすと、骨の中心線だけなら 0.025（板の半厚）。12-18 より前の式（中心線・すり抜けなし）と同じ値
  ③ 同じ姿勢で太さを入れると 0.025 ＋（板の中に点があるリンクのうち最も太い半径）
  ④ 板を中心線から 4.5 cm 横へずらすと、中心線だけなら 0、太さを入れると（最も太い半径 − 0.045）
  ⑤ 旋回 +0.2 rad → −0.2 rad へ 1 step で跳ぶと、補いなしでは両端とも 0（すり抜け）、K = 8 で補うと 0.025 前後を拾う
  ⑥ 腕を真上に立てて旋回 0° に置くと、太さの上限 0.1 m でも食い込み 0（根元は x < 0.15 − 0.1、先端は高さ 1.0 m より上）
  ⑦ 仕切りはシミュレータに無い: 同じ姿勢・同じ行動で 10 step 進めた関節角が、仕切りの有無で一致する。
     info の `obstacle_pen_m` が出て、報酬の内訳の 2 つ目が −深さ
  ⑧ 指定なしでは障害物の箱は 0 個で、info に `obstacle_pen_m` が出ない（既定は何もしない）
  ⭐ 2026-12-23（読み 88、`obstacle_depth=top`）。高さ 0.4 m の仕切り（読み 83 と同じ）で:
  ⑨ 上端からの深さが、プローブの側で独立に書いた式（触れている点の 上端 ＋ 半径 − 高さ の最大）と一致する（旋回 0° で肩を 7 通り）
  ⑩ 触れているか（深さ > 0）が、いちばん近い面まで（既定）と上端から（top）で一致する（旋回 ±0.4 rad・肩 7 通りの 63 姿勢）
  ⑪ 腕を上げていくと、既定の深さは 0.025 ＋ 半径で平らなまま、上端からの深さは減っていく（平らさを直したことの確かめ）
  ⭐ 2026-12-24（読み 89、減点の係数 10）:
  ⑫ `obstacle_penalty_scale=10` で、触れている姿勢から 1 step 進めた報酬の内訳が −10 × 深さ、info の深さは係数 1 と同じ（判定器が読む値は係数に依らない）
  ⭐ 2026-12-30（読み 94、`obstacle_touch_end=true`。触れたら話を終える）:
  ⑬ 触れた step で話が終わり、報酬は「その step の報酬 ＋ 残りの step × 最初の step の距離」。触れなければ終わらず、指定なしと同じ報酬。
     次の話は最初の距離を取り直す。指定なしでは触れても終わらない。減点の係数が無いのに指定すると例外で止まる

    E="$(python3 -c 'import json;print(" ".join(f"{k}={v}" for k,v in json.load(open("single_run/smoke_armA90_p0/launch_env.json")).items()))')"
    env $E USE_CHOREONOID=1 OMP_NUM_THREADS=1 timeout -k 10 300 /choreonoid_ws/install/bin/choreonoid --no-window \\
        --python scripts/probe_virtual_wall.py > out/probe_virtual_wall.log 2>&1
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
SC = '/tmp/claude-0/s/830954292008/scratchpad/probe_virtual_wall_job'
WALL = [0.15, -0.025, 0.0, 1.15, 0.025, 1.0]
Q_A = np.array([0.7854, 1.2770, -0.5411, 0.0328])     # 読み 74 の A（先端 (0.5657, 0.5657, 0.8)）


def make_env(extra, tag):
    from design_opt.utils.config import Config
    from design_opt.envs import env_dict
    d = yaml.safe_load(open(f'{SRC}/.hydra/config.yaml'))
    d.pop('restore_dir', None)
    d.setdefault('reward_specs', {}).update(extra)
    cfg = Config(OmegaConf.create(d), ROOT, SC + tag)
    env = env_dict[cfg.env_name](cfg, None)
    env.seed(0)
    return env


def start(env):
    env.reset()
    env.transit_attribute_transform()
    assert env.transit_execution() is not False


def put(env, q4, dq4=(0, 0, 0, 0)):
    qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
    qpos[:4], qvel[:4] = q4, dq4
    qvel[4:] = 0
    env.set_state(qpos, qvel)


def zero_act(env):
    nb = len(env.robot.bodies)
    return np.zeros((nb, env.control_action_dim + env.attr_design_dim + 1))


def segs(env, n=9):
    """各リンクの骨の上の 9 点と半径（pusher.py と同じ取り方を、プローブの側で独立に書く）。"""
    out = []
    for body in env.robot.bodies:
        a = np.asarray(env._body_xpos[body.name], float)
        bo = getattr(body, 'bone_offset', None)
        b = a if bo is None else a + np.asarray(env._body_xmat[body.name]).reshape(3, 3) @ np.asarray(bo, float)
        gs = [g for g in body.geoms if g.type in ('capsule', 'sphere')]
        r = float(gs[0].size[0]) if gs else 0.0
        out.append((body.name, a[None, :] + (b - a)[None, :] * np.linspace(0, 1, n)[:, None], r))
    return out


def old_pen(env, box):
    """12-18 より前の `_obstacle_penetration`（中心線・すり抜けなし）を写したもの。"""
    lo, hi = np.asarray(box[:3]), np.asarray(box[3:])
    worst = 0.0
    for _, pts, _ in segs(env):
        inside = np.all((pts >= lo) & (pts <= hi), axis=1)
        if inside.any():
            worst = max(worst, float(np.minimum(pts - lo, hi - pts).min(axis=1)[inside].max()))
    return worst


def r_in_core(env, box, m=0.03):
    """板の内側（面から m 以上離れた所。y は問わない）に点が来るリンクのうち最も太い半径。無ければ None。"""
    lo, hi = np.asarray(box[:3]), np.asarray(box[3:])
    rs = []
    for name, pts, r in segs(env):
        ok = ((pts[:, 0] > lo[0] + m) & (pts[:, 0] < hi[0] - m) & (pts[:, 2] > lo[2] + m) & (pts[:, 2] < hi[2] - m))
        if ok.any():
            rs.append(r)
    return max(rs) if rs else None


def main():
    ok = {}
    base = {'virtual_obstacles': [WALL], 'obstacle_penalty_scale': 1.0}
    q_out = np.array([0.0, *Q_A[1:]])          # A の形のまま旋回 0° へ

    # ① ② ③
    e_r = make_env({**base, 'obstacle_link_radius': True}, '_r')
    e_c = make_env(dict(base), '_c')
    start(e_r)
    p1 = e_r._obstacle_penetration()
    ok['①'] = p1 == 0.0
    print(f'① 出発の姿勢（旋回 {np.degrees(e_r.data.qpos[0]):.1f}°）・太さあり: 食い込み {p1:.4f}（期待 0）', flush=True)
    print(f'   箱: {[(lo.round(3).tolist(), hi.round(3).tolist()) for lo, hi in e_r._obstacle_boxes]}', flush=True)
    start(e_c)
    put(e_c, q_out)
    p2, p2_old = e_c._obstacle_penetration(), old_pen(e_c, WALL)
    tip = np.asarray(e_c._arm_tip_pos, float)
    ok['②'] = abs(p2 - 0.025) < 1e-6 and abs(p2 - p2_old) < 1e-12
    print(f'② 旋回 0° で伸ばす（先端 {tip.round(3).tolist()}）・中心線: {p2:.6f}（期待 0.025）・12-18 より前の式 {p2_old:.6f}', flush=True)
    put(e_r, q_out)
    p3, rmax = e_r._obstacle_penetration(), r_in_core(e_r, WALL)
    exp3 = None if rmax is None else 0.025 + rmax
    ok['③'] = exp3 is not None and abs(p3 - exp3) < 1e-6
    print(f'③ 同じ姿勢・太さあり: {p3:.6f}（期待 0.025 ＋ 最も太い半径 {rmax} ＝ {exp3}）', flush=True)

    # ④ 板を中心線から 4.5 cm 横へ
    side = [0.15, 0.045, 0.0, 1.15, 0.095, 1.0]
    e4c = make_env({'virtual_obstacles': [side], 'obstacle_penalty_scale': 1.0}, '_4c')
    e4r = make_env({'virtual_obstacles': [side], 'obstacle_penalty_scale': 1.0, 'obstacle_link_radius': True}, '_4r')
    for e in (e4c, e4r):
        start(e); put(e, q_out)
    p4c, p4r = e4c._obstacle_penetration(), e4r._obstacle_penetration()
    r4 = r_in_core(e4r, side, m=0.0)          # 外から測るので、x と z の範囲に入っていればよい
    exp4 = None if r4 is None else max(r4 - 0.045, 0.0)
    ok['④'] = p4c == 0.0 and exp4 is not None and exp4 > 0 and abs(p4r - exp4) < 1e-6
    print(f'④ 板を y 0.045〜0.095 へ: 中心線 {p4c:.6f}（期待 0）・太さあり {p4r:.6f}（期待 最も太い半径 {r4} − 0.045 ＝ {exp4}）', flush=True)

    # ⑤ 1 step で x 軸を跳び越える
    res = {}
    for K in (1, 8):
        e = make_env({**base, 'obstacle_sweep': K}, f'_s{K}')
        start(e)
        put(e, np.array([0.2, *Q_A[1:]]))
        pa = e._obstacle_penetration()
        put(e, np.array([-0.2, *Q_A[1:]]))
        pb = e._obstacle_penetration()
        res[K] = (pa, pb)
        print(f'   補い K = {K}: 旋回 +0.2 rad で {pa:.4f}・−0.2 rad へ跳んで {pb:.4f}', flush=True)
    ok['⑤'] = res[1] == (0.0, 0.0) and res[8][0] == 0.0 and 0.02 < res[8][1] <= 0.025 + 1e-9
    print(f'⑤ すり抜け: 補いなし {res[1]}（期待 0, 0）・K = 8 {tuple(round(x, 4) for x in res[8])}（期待 0, 0.025 前後）', flush=True)

    # ⑥ 真上に立てる（太さを上限 0.1 m にしても当たらない）
    start(e_r)
    put(e_r, np.zeros(4))
    for body in e_r.robot.bodies:
        for g in body.geoms:
            g._probe_size0 = g.size.copy()
            g.size[0] = 0.1
    p6 = e_r._obstacle_penetration()
    for body in e_r.robot.bodies:
        for g in body.geoms:
            g.size[:] = g._probe_size0
    tip6 = np.asarray(e_r._arm_tip_pos, float)
    ok['⑥'] = p6 == 0.0 and tip6[2] > 1.0
    print(f'⑥ 真上に立てる・半径を全部 0.1 m: 食い込み {p6:.4f}（期待 0）・先端 {tip6.round(3).tolist()}', flush=True)

    # ⑦ シミュレータには無い
    e_n = make_env({}, '_n')
    qs = {}
    for name, e in (('仕切りあり', e_c), ('指定なし', e_n)):
        start(e)
        put(e, q_out)
        last = None
        for _ in range(10):
            _, r, term, trunc, info = e.step(zero_act(e))
            last = info
        qs[name] = (e.data.qpos[:4].copy(), last)
    dq = float(np.max(np.abs(qs['仕切りあり'][0] - qs['指定なし'][0])))
    inf = qs['仕切りあり'][1]
    pen7 = inf.get('obstacle_pen_m')
    ok['⑦'] = dq == 0.0 and pen7 is not None and abs(float(inf['reward_breakdown'][1]) + pen7) < 1e-12
    print(f'⑦ 10 step 後の関節角の差 {dq:.3e}（期待 0）・info の深さ {pen7}・内訳 {np.asarray(inf["reward_breakdown"]).round(4).tolist()}', flush=True)

    # ⑧ 既定
    nbox = len(e_n._obstacle_boxes)
    ok['⑧'] = nbox == 0 and 'obstacle_pen_m' not in qs['指定なし'][1]
    print(f'⑧ 指定なし: 箱 {nbox} 個・info に深さ {"obstacle_pen_m" in qs["指定なし"][1]}（期待 0 個・False）', flush=True)

    # ⑨ ⑩ ⑪ 上端からの深さ（2026-12-23、読み 88）
    w4 = [0.15, -0.025, 0.0, 1.15, 0.025, 0.4]
    b4 = {'virtual_obstacles': [w4], 'obstacle_penalty_scale': 1.0, 'obstacle_link_radius': True}
    e_near = make_env(dict(b4), '_near4')
    e_top = make_env({**b4, 'obstacle_depth': 'top'}, '_top4')
    lo4, hi4 = np.asarray(w4[:3]), np.asarray(w4[3:])

    def top_ref(env):
        worst = 0.0
        for _, pts, r in segs(env):
            out = np.linalg.norm(np.maximum(lo4 - pts, 0) + np.maximum(pts - hi4, 0), axis=1)
            din = np.minimum(pts - lo4, hi4 - pts).min(axis=1)
            hit = (r - np.where(out > 0, out, -din)) > 0
            if hit.any():
                worst = max(worst, float(np.max(hi4[2] + r - pts[hit, 2])))
        return worst
    for e in (e_near, e_top):
        start(e)
    q1s = np.linspace(Q_A[1] - 0.6, Q_A[1] + 0.6, 7)
    rows, same, exact = [], True, True
    for yaw in (-0.4, 0.0, 0.4):
        for q1 in q1s:
            q = np.array([yaw, q1, *Q_A[2:]])
            put(e_near, q); put(e_top, q)
            pn, pt, pr = e_near._obstacle_penetration(), e_top._obstacle_penetration(), top_ref(e_top)
            same &= (pn > 0) == (pt > 0)
            exact &= abs(pt - pr) < 1e-9
            if yaw == 0.0:
                zmin = min(float(pts[:, 2].min()) for _, pts, _ in segs(e_top)[2:])
                rows.append((q1, pn, pt, zmin))
    ok['⑨'] = exact
    ok['⑩'] = same
    print('⑨⑪ 旋回 0°・肩の角度を変える（上腕より先の点の最も低い高さ z）: 既定の深さ / 上端からの深さ', flush=True)
    for q1, pn, pt, zmin in rows:
        print(f'   肩 {q1:+.3f} rad  z の最小 {zmin:.3f} m  既定 {pn*1000:6.1f} mm  上端から {pt*1000:6.1f} mm', flush=True)
    # 既定の深さが頭打ち（0.025 ＋ 触れているリンクの半径。この雛形は太さの初期値 0.0535 なので約 78.5 mm）の姿勢どうしで、
    # 肩を下げる（角度が大きい）ほど上端からの深さは大きく、5 cm 以上ひらく。⛔ 初稿は頭打ちを 55 mm（半径 30 mm の run）と決め打ちして ❌ になった
    pmax = max(pn for _, pn, _, _ in rows)
    plateau = sorted((q1, pn, pt) for q1, pn, pt, _ in rows if pn > pmax - 0.005)
    flat = len(plateau) >= 3
    dec = flat and all(plateau[i + 1][2] > plateau[i][2] for i in range(len(plateau) - 1)) \
        and plateau[-1][2] - plateau[0][2] > 0.05
    touching = plateau
    ok['⑪'] = flat and dec
    print(f'⑨ 独立に書いた式との一致 {exact}・⑩ 触れているかの一致（63 姿勢） {same}・'
          f'⑪ 既定が頭打ち（{pmax*1000:.1f} mm から 5 mm 以内）の姿勢 {len(touching)} 個・その中で肩を下げるほど上端からの深さが大きく 5 cm 以上ひらく {dec}', flush=True)
    # ⑫ 減点の係数 10（2026-12-24、読み 89）
    e_10 = make_env({**b4, 'obstacle_depth': 'top', 'obstacle_penalty_scale': 10.0}, '_top4x10')
    q12, got = np.array([0.0, *Q_A[1:]]), {}
    for name, e in (('1', e_top), ('10', e_10)):
        start(e)
        put(e, q12)
        _, _, _, _, info = e.step(zero_act(e))
        got[name] = (float(info['obstacle_pen_m']), float(info['reward_breakdown'][1]))
    ok['⑫'] = got['1'][0] > 0 and abs(got['1'][0] - got['10'][0]) < 1e-9 and abs(got['10'][1] + 10 * got['10'][0]) < 1e-9
    print(f'⑫ 係数 1: 深さ {got["1"][0]:.5f}・内訳 {got["1"][1]:.5f} / 係数 10: 深さ {got["10"][0]:.5f}・内訳 {got["10"][1]:.5f}（期待 深さは同じ・内訳は −10 × 深さ）', flush=True)
    # ⑬ 触れたら話を終える（2026-12-30、読み 94）
    b13 = {**b4, 'obstacle_depth': 'top', 'obstacle_penalty_scale': 10.0}
    e_t, e_o = make_env({**b13, 'obstacle_touch_end': True}, '_touch'), make_env(dict(b13), '_notouch')
    ok13, d0s = [], []
    for ep, dyaw in enumerate((0.0, 0.3)):
        q_s = np.array([Q_A[0] + dyaw, *Q_A[1:]])       # 話ごとに出発の旋回を変え、最初の距離が取り直されるかを見る
        r1 = {}
        for name, e in (('t', e_t), ('o', e_o)):
            start(e)
            put(e, q_s)
            _, r, term, _, info = e.step(zero_act(e))
            r1[name] = (float(r), bool(term), float(info['reward_breakdown'][0]), float(info['obstacle_pen_m']))
        d0 = r1['t'][2]
        d0s.append(d0)
        r2 = {}
        for name, e in (('t', e_t), ('o', e_o)):
            put(e, q12)
            _, r, term, _, info = e.step(zero_act(e))
            r2[name] = (float(r), bool(term), bool(info.get('touched', False)), float(info['obstacle_pen_m']))
        rest = int(e_t.cfg.done_condition.get('max_nsteps', 1000)) - int(e_t.control_nsteps)
        exp = r2['o'][0] + rest * d0
        ok13.append(r1['t'] == r1['o'] and not r1['t'][1] and r1['t'][3] == 0.0 and r2['t'][1] and r2['t'][2] and r2['t'][3] > 0
                    and abs(r2['t'][0] - exp) < 1e-6 and not r2['o'][1] and not r2['o'][2])
        print(f'   ⑬ 話 {ep}: 触れない step は指定なしと同じ {r1["t"] == r1["o"]}・触れた step（深さ {r2["t"][3]*1000:.1f} mm）で終わる {r2["t"][1]}（指定なし {r2["o"][1]}）・'
              f'報酬 {r2["t"][0]:.3f}（期待 {exp:.3f} ＝ {r2["o"][0]:.3f} ＋ {rest} × {d0:.3f}）', flush=True)
    try:
        start(make_env({'virtual_obstacles': [w4], 'obstacle_touch_end': True}, '_bad')); bad = False
    except ValueError as ex:
        bad = 'obstacle_penalty_scale' in str(ex)
    ok['⑬'] = all(ok13) and abs(d0s[0] - d0s[1]) > 0.01 and bad
    print(f'⑬ 触れたら終える {ok13}・話ごとに最初の距離を取り直す {[round(-x, 3) for x in d0s]}・係数なしの指定は例外 {bad}', flush=True)
    print('判定 ' + ' '.join(f'{k}{"✅" if v else "❌"}' for k, v in sorted(ok.items())), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc(); print(f'⛔ 例外 {e!r}', flush=True)
    os._exit(0)
