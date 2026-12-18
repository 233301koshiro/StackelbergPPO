#!/usr/bin/env python3
"""吸盤で取りに行って運ぶ課題（読み 79）と動くコンベアから拾う課題（読み 81）の合否を、再生した軌跡から数える
（系譜 9-380 の ①③）。

  python3 scripts/judge_suction_carry.py <run名> [<run名> ...]

合格の線（系譜 9-380「① の試運転」の本番の線、2026-12-18 に試運転より前に登録。結果を見てから変えない）:
  best の全 5 話（record_arm_trace.py の既定、決定的な行動）のそれぞれで
    ① 吸った（env の info['suction_on'] が一度でも 1 になった。`ep_suction`）
    ② 最後の 1 秒（25 step）ずっと、先端が目標 B から 35.5 mm 以内
  の両方を満たす話が 5 話 → 合格。

確かめのために、吸った step の先端と吸う点 P(t)（コンベアなら P0 + v·t）の距離を並べる。
吸う半径（suction_radius）を上回ったら ⚠️（吸う条件の判定か記録の食い違い）。
"""
import os
import sys
import numpy as np
import yaml

LAST = 25              # 最後の 1 秒 = 25 step（0.04 s × 25）
REACH_M = 0.0355       # 目標からの距離の線（読み 70 と同じ）
DT = 0.04              # 実行の段の 1 step [s]


def judge(run):
    p = f'single_run/{run}/trace/arm_trace.npz'
    print(f'=== {run}')
    if not os.path.exists(p):
        print(f'  ⛔ 軌跡が無い: {p}（record_arm_trace.py で再生する）')
        return None
    rs = yaml.safe_load(open(f'single_run/{run}/.hydra/config.yaml')).get('reward_specs') or {}
    if rs.get('suction_pick') is None:
        print('  ⛔ この run の設定に suction_pick が無い（吸盤の課題の run ではない）')
        return None
    P0 = np.asarray(rs['suction_pick'], float)
    v = np.asarray(rs.get('suction_pick_vel') or [0.0, 0.0, 0.0], float)
    rad = float(rs.get('suction_radius', 0.01))
    print(f'  吸う点 P0 {P0.tolist()}  流れ {v.tolist()} m/s  吸う半径 {rad} m・速さ {rs.get("suction_max_speed")} m/s  荷物 {rs.get("suction_mass")} kg')
    d = np.load(p, allow_pickle=True)
    if 'ep_suction' not in d.files:
        print('  ⛔ 軌跡に ep_suction が無い（2026-12-18 夜より前の record_arm_trace.py で再生した）。再生し直す')
        return None
    target = np.asarray(d['target'], float)
    n = int(d['ep_count'])
    ok_all = 0
    for k in range(n):
        xpos = np.asarray(d['ep_xpos'][k], float)
        xmat = np.asarray(d['ep_xmat'][k], float)
        cap = np.asarray(d['ep_cap'][k], float)
        su = np.asarray(d['ep_suction'][k], int)
        if su.shape[0] != xpos.shape[0] or (su < 0).any():
            print(f'  ⛔ 話 {k+1}: 吸った印の列が軌跡と合わない／吸盤の印が無い step がある（{su.shape[0]} 対 {xpos.shape[0]} step）')
            return None
        tip = xpos[:, -1] + np.einsum('tij,j->ti', xmat[:, -1], cap[-1][3:])
        dist = np.linalg.norm(tip - target, axis=1)
        last = dist[-LAST:].max()
        on = np.flatnonzero(su == 1)
        sucked = on.size > 0
        if sucked:
            s0 = int(on[0])
            # 記録は step の後の姿勢。env の吸う判定は control_nsteps × dt の P(t) で行うので、前後 1 step の近い方を見る
            gaps = [np.linalg.norm(tip[s0] - (P0 + v * (s0 + j) * DT)) for j in (0, 1)]
            gap = min(gaps)
            released = bool((su[s0:] == 0).any())
            # 表示は env のログと同じ数え方（実行の段の step を 1 から。記録の 0 番目は env の step 1 の後）
            info = (f'吸った step {s0+1}（{(s0+1)*DT:.2f} s）・その時の先端と P(t) の距離 {gap*1000:.1f} mm'
                    + ('  ⚠️ 吸う半径より遠い' if gap > rad + 1e-6 else '')
                    + ('  ⚠️ 吸った後に離れた step がある' if released else ''))
        else:
            info = f'吸わなかった（先端と P(t) の最小 {min(np.linalg.norm(tip[t] - (P0 + v * t * DT)) for t in range(len(tip)))*1000:.1f} mm）'
        ok = sucked and (dist.shape[0] >= LAST) and last <= REACH_M
        ok_all += ok
        print(f'  話 {k+1}: {"✅" if ok else "❌"}  {info}  最後の 1 秒の最大 {last*1000:.1f} mm')
    print(f'  → {ok_all} / {n} 話  {"✅ 合格" if (ok_all == n and n == 5) else "❌ 不合格"}'
          + ('' if n == 5 else f'  ⚠️ 話の数が 5 でない（{n}）'))
    return ok_all


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    for r in sys.argv[1:]:
        judge(r)
