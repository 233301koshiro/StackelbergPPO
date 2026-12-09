#!/usr/bin/env python3
"""荷物を運ぶ課題で「補正なしで通る／補正すれば通る／補正しても通らない」の 3 段が、荷物の質量と時間の仕様のどこに出るかを計算する（系譜 9-373）。学習なし・GPU なし。約 30 秒。

発端: 予備審査（12-07）の講評「タスクが簡単すぎ・トレードオフのあるものを」と、12-09 の決定「時間は成果でなく仕様として入れる」
（研究方針「利用者の想定と時間の扱い」、議事録 予備審査_2026-12-07_講評と方針.md）。

物理は agv（系譜 9-367 の `CNOID_JOINT_MAX_VEL_GEAR_REF=150` と回転子 ∝ ギア比²）: 関節ごとに
  トルクの上限 = g [N·m]（この系では 1 ギア = 1 N·m）・速度の上限 = 3.1416 × 150 / g・回転子の慣性 = max(0.05, 1.71 × (g/150)²)。
補正なし = XML のギア比 100（`e2e_a1v_phys_arm171.xml` の 4 関節とも 100）。補正の範囲は縦型の 25〜150（cfg の lb/ub）。
腕は arm171（probe_vertical_payload.py の BASE と半径。太さは XML のまま固定）、荷物は先端の点質量。

A. 縦の面（ピッチ 3 関節、まっすぐ上から目標 (0.8, 高さ 0.8) へ。読み 67 と同じ目標）:
   静力学: 目標での逆運動学の解のどれかで、全関節の重力のトルク ≤ g か（tau_need = 最も楽な解の最大の関節トルク）
   t_pd: 重力補償つき PD の総当たり（probe_vertical_payload の D と同じ家族）で、35.5 mm 以内に入って以後出ない最初の時刻。
         家族の中の最良なので真の最短の上界。t_lb: 速度の上限だけの下界
B. 旋回（鉛直軸の関節で、目標の姿勢のまま 180° 回す。A から B への搬送の主な動き）:
   最短時間 = 一定のトルク g で加速・減速（速度の上限で頭打ち）。慣性は目標の姿勢の腕＋荷物（半径 0.8 m）＋回転子。減衰・重力は無視

⚠️ 自前の剛体の式（Choreonoid ではない）。可動域は角を切るだけ、床・自己接触は見ない。学習した方策は最短時間で動くとは限らない。

  python3 scripts/probe_payload_tiers.py              # A（質量 8 通り × ギア比 6 通り）と B
  python3 scripts/probe_payload_tiers.py --yaw-only   # B だけ（1 秒）
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_vertical_payload as P   # noqa: E402

P.TGT = np.array([0.8, 0.8])
L = P.BASE
R_TOL = 0.0355           # 読み 66・67 の判定の半径
DAMP = 1.0
DT_SIM, DT_STEP = 0.005, 0.04
GEARS = [25, 50, 75, 100, 125, 150]
G_FROZEN = 100


def wmax(g):
    return 3.1416 * 150 / np.asarray(g, float)


def rotor(g):
    return np.maximum(0.05, 1.71 * (np.asarray(g, float) / 150) ** 2)


def dyn(q, mp, arm):
    M, Gv, Pt = P.dyn_terms(L, q, mp)
    M = M - np.eye(3) * P.ARM + np.einsum('ni,ij->nij', arm, np.eye(3))
    return M, Gv, Pt


def accel(q, dq, tau, mp, arm, eps=1e-5):
    M, Gv, _ = dyn(q, mp, arm)
    dM = [(dyn(q + eps * np.eye(3)[k], mp, arm)[0] - dyn(q - eps * np.eye(3)[k], mp, arm)[0]) / (2 * eps) for k in range(3)]
    Mdot = sum(dM[k] * dq[:, k, None, None] for k in range(3))
    h = np.einsum('nij,nj->ni', Mdot, dq) - 0.5 * np.stack([np.einsum('ni,nij,nj->n', dq, dM[k], dq) for k in range(3)], 1)
    return np.linalg.solve(M, (tau - DAMP * dq - h - Gv)[..., None])[..., 0]


def pitch(mp, g, n_ik=24, t_scales=(1.0, 1.3, 1.7, 2.3, 3.0), gains=((200, 40), (800, 80), (2000, 150)), T_SIM=3.0):
    g = np.full(3, float(g)); W = wmax(g); arm = rotor(g)
    S = P.ik_all(L)
    _, Gv, _ = P.dyn_terms(L, S, mp)
    ok = np.all(np.abs(Gv) <= g, axis=1)
    tau_need = float(np.abs(Gv).max(1).min())
    t_lb = float((np.abs(S) / W).max(1).min())
    if not ok.any():
        return dict(static=False, tau_need=tau_need, t_lb=t_lb, t_pd=None)
    S = S[ok]; S = S[np.linspace(0, len(S) - 1, min(n_ik, len(S))).astype(int)]
    cand = [(q, ts, kp, kd) for q in S for ts in t_scales for kp, kd in gains]
    Q = np.array([c[0] for c in cand]); TS = np.array([c[1] * (np.abs(c[0]) / W).max() for c in cand])
    KP = np.array([c[2] for c in cand], float)[:, None]; KD = np.array([c[3] for c in cand], float)[:, None]
    N = len(cand); q = np.zeros((N, 3)); dq = np.zeros((N, 3)); A = np.tile(arm, (N, 1))
    nsub = int(round(DT_STEP / DT_SIM)); ns = int(T_SIM / DT_STEP); inside = np.zeros((N, ns), bool)
    for s in range(ns):
        for k in range(nsub):
            t = (s * nsub + k) * DT_SIM; f = np.clip(t / TS, 0, 1)[:, None]
            qr = f * Q; dqr = np.where(f < 1, Q / TS[:, None], 0.0)
            _, Gq, _ = dyn(q, mp, A)
            tau = np.clip(Gq + KP * (qr - q) + KD * (dqr - dq), -g, g)
            ddq = accel(q, dq, tau, mp, A)
            dq = np.clip(dq + ddq * DT_SIM, -W, W); q = q + dq * DT_SIM
            hit = np.abs(q) > P.LIM; q = np.clip(q, -P.LIM, P.LIM); dq[hit] = 0.0
        inside[:, s] = np.linalg.norm(P.pts(L, q)[:, 3] - P.TGT, axis=1) <= R_TOL
    best = None
    for n in range(N):
        if not inside[n, -12:].all():          # 最後の約 0.5 s は入っていること
            continue
        out = np.where(~inside[n])[0]; t = ((out[-1] + 1) if len(out) else 0) * DT_STEP + DT_STEP
        best = t if best is None else min(best, t)
    return dict(static=True, tau_need=tau_need, t_lb=t_lb, t_pd=best)


def yaw_inertia(mp):
    S = P.ik_all(L); Pt = P.pts(L, S[:1]); ms = P.link_mass(L); I = 0.0
    for j in range(3):
        xs = np.linspace(Pt[0, j, 0], Pt[0, j + 1, 0], 21); I += ms[j] * np.mean(xs ** 2)
    return I + mp * Pt[0, 3, 0] ** 2, float(Pt[0, 3, 0])


def yaw_time(g, mp, dth=np.pi):
    I, _ = yaw_inertia(mp); a = g / (I + rotor(g)); W = wmax(g)
    return float(2 * np.sqrt(dth / a) if np.sqrt(a * dth) <= W else dth / W + W / a)


if __name__ == '__main__':
    if '--yaw-only' not in sys.argv:
        print('A. 縦の面（まっすぐ上 → 目標 (0.8, 高さ 0.8) で止まる）。static: 目標で止まれるか / tau_need: 最も楽な解の最大の関節トルク')
        for mp in [0, 2.5, 5, 10, 12.5, 15, 17.5, 20]:
            for g in GEARS:
                r = pitch(mp, g)
                tp = '-' if r['t_pd'] is None else f"{r['t_pd']:.2f}s"
                print(f"  m={mp:5.1f} kg  g={g:4d}{' (補正なし)' if g == G_FROZEN else '          '}  static={'ok' if r['static'] else 'NG'}"
                      f"  tau_need={r['tau_need']:6.1f}  t_lb={r['t_lb']:.2f}s  t_pd={tp}", flush=True)
    I0, r0 = yaw_inertia(0)
    print(f'B. 旋回 180° の最短時間 [s]（荷物の半径 {r0:.3f} m、腕の鉛直軸まわりの慣性 {I0:.3f} kg·m²。一定トルクの加減速＋速度の上限）')
    print('  m [kg] \\ g ' + ''.join(f'{g:>7}' for g in GEARS) + '   最速の g')
    for mp in [0, 2.5, 5, 10, 15]:
        t = [yaw_time(g, mp) for g in GEARS]
        print(f'  {mp:9.1f}  ' + ''.join(f'{x:7.2f}' for x in t) + f'   {GEARS[int(np.argmin(t))]}')
