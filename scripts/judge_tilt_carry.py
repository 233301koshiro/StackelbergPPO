#!/usr/bin/env python3
"""こぼさずに運ぶ課題（系譜 9-380 の ②、読み 80）の合否を、再生した軌跡から数える。

  python3 scripts/judge_tilt_carry.py <run名> [<run名> ...]

合格の線（読み 80 の登録、2026-12-18。結果を見てから変えない）:
  best の全 5 話（record_arm_trace.py の既定、決定的な行動）のそれぞれで
    ① こぼれずに最後まで続く（env が傾き θ を超えて話を終えた印 `ep_spilled` が立っていない）
    ② 最後の 1 秒（25 step）ずっと、先端が目標 B から 35.5 mm 以内
  の両方を満たす話が 5 話 → 合格。

確かめのために、軌跡の先端の姿勢から傾きを測り直した値も並べる（運び始め＝実行の段の最初の step を基準）。
env の傾き `ep_tilt` との差が 0.5° を超えたら ⚠️（基準の取り方か記録の食い違い）。
"""
import os
import sys
import numpy as np
import yaml

LAST = 25              # 最後の 1 秒 = 25 step（0.04 s × 25）
REACH_M = 0.0355       # 目標からの距離の線（読み 70 と同じ）


def judge(run):
    p = f'single_run/{run}/trace/arm_trace.npz'
    print(f'=== {run}')
    if not os.path.exists(p):
        print(f'  ⛔ 軌跡が無い: {p}（record_arm_trace.py で再生する）')
        return None
    c = yaml.safe_load(open(f'single_run/{run}/.hydra/config.yaml'))
    th = (c.get('reward_specs') or {}).get('tilt_max_deg')
    if th is None:
        print('  ⛔ この run の設定に tilt_max_deg が無い（こぼさずに運ぶ課題の run ではない）')
        return None
    print(f'  許す傾き {th}°')
    d = np.load(p, allow_pickle=True)
    if 'ep_spilled' not in d.files or 'ep_tilt' not in d.files:
        print('  ⛔ 軌跡に ep_spilled・ep_tilt が無い（2026-12-18 より前の record_arm_trace.py で再生した）。再生し直す')
        return None
    target = np.asarray(d['target'], float)
    n = int(d['ep_count'])
    ok_all = 0
    for k in range(n):
        xpos = np.asarray(d['ep_xpos'][k], float)
        xmat = np.asarray(d['ep_xmat'][k], float)
        cap = np.asarray(d['ep_cap'][k], float)
        tilt = np.asarray(d['ep_tilt'][k], float)
        sp = bool(d['ep_spilled'][k])
        if tilt.shape[0] != xpos.shape[0]:
            print(f'  ⛔ 話 {k+1}: 傾きの列が軌跡と合わない（{tilt.shape[0]} 対 {xpos.shape[0]} step）')
            return None
        tip = xpos[:, -1] + np.einsum('tij,j->ti', xmat[:, -1], cap[-1][3:])
        dist = np.linalg.norm(tip - target, axis=1)
        last = dist[-LAST:].max()
        u = xmat[0, -1].T @ np.array([0.0, 0.0, 1.0])
        re = np.degrees(np.arccos(np.clip(np.einsum('tij,j->ti', xmat[:, -1], u)[:, 2], -1.0, 1.0)))
        fin = np.isfinite(tilt)
        gap = float(np.abs(re[fin] - tilt[fin]).max()) if fin.any() else float('nan')
        c1 = not sp
        c2 = (dist.shape[0] >= LAST) and last <= REACH_M
        ok = c1 and c2
        ok_all += ok
        print(f'  話 {k+1}: {"✅" if ok else "❌"}  {"こぼれた" if sp else "こぼれず"}（{xpos.shape[0]} step）'
              f'  傾きの最大 {np.nanmax(tilt):.1f}°  測り直し {re.max():.1f}°（差の最大 {gap:.2f}°）'
              f'  最後の 1 秒の最大 {last*1000:.1f} mm'
              + ('  ⚠️ 測り直しと env の傾きが 0.5° より食い違う' if not (gap <= 0.5) else ''))
    print(f'  → {ok_all} / {n} 話  {"✅ 合格" if (ok_all == n and n == 5) else "❌ 不合格"}'
          + ('' if n == 5 else f'  ⚠️ 話の数が 5 でない（{n}）'))
    return ok_all


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    for r in sys.argv[1:]:
        judge(r)
