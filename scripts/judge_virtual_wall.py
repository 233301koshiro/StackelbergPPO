#!/usr/bin/env python3
"""柱を越えて運ぶ課題（系譜 9-380 の ⑤、読み 82）の合否を、再生した軌跡から数える。

  python3 scripts/judge_virtual_wall.py <run名> [<run名> ...]

合格の線（読み 82 の登録、2026-12-18。結果を見てから変えない）:
  best の全 5 話（record_arm_trace.py の既定、決定的な行動）のそれぞれで
    ① 実行の段の全 step で、仮想の仕切りへの食い込みが 0（env が報酬に使った深さ `ep_obs_pen`。
       太さぶん膨らませ、前の step からの途中の姿勢も測った値）
    ② 最後の 1 秒（25 step）ずっと、先端が目標 B から 35.5 mm 以内
  の両方を満たす話が 5 話 → 合格。

確かめのために、軌跡（各 step の姿勢と話ごとのカプセル）から食い込みを測り直した値も並べる
（途中の姿勢は見ないので env の値以下になるはず。上回ったら測り方が食い違っている）。
"""
import os
import sys
import numpy as np
import yaml

TOL_M = 0.0            # 食い込みの許容 [m]。0（どれだけ浅くても触れたら不合格）
LAST = 25              # 最後の 1 秒 = 25 step（0.04 s × 25）
REACH_M = 0.0355       # 目標からの距離の線（読み 70 と同じ）
N_SAMPLE = 9           # 測り直しでカプセルの軸に置く点の数（env の _obstacle_penetration と同じ）


def _boxes(run):
    c = yaml.safe_load(open(f'single_run/{run}/.hydra/config.yaml'))
    vo = (c.get('reward_specs') or {}).get('virtual_obstacles')
    if not vo:
        return None, c
    return [(np.asarray(v[:3], float), np.asarray(v[3:], float)) for v in vo], c


def _repen(xpos, xmat, cap, rad, boxes):
    """軌跡から測り直した食い込み [m]（step ごと）。カプセルを半径ぶん膨らませる。途中の姿勢は見ない"""
    T, L = xpos.shape[:2]
    out = np.zeros(T)
    s = np.linspace(0.0, 1.0, N_SAMPLE)
    for i in range(L):
        a_l, b_l = np.asarray(cap[i][:3], float), np.asarray(cap[i][3:], float)
        r = float(rad[i]) if np.isfinite(rad[i]) else 0.0
        a = xpos[:, i] + np.einsum('tij,j->ti', xmat[:, i], a_l)
        b = xpos[:, i] + np.einsum('tij,j->ti', xmat[:, i], b_l)
        pts = a[:, None, :] + (b - a)[:, None, :] * s[None, :, None]        # (T, N, 3)
        for lo, hi in boxes:
            o = np.linalg.norm(np.maximum(lo - pts, 0) + np.maximum(pts - hi, 0), axis=-1)
            din = np.minimum(pts - lo, hi - pts).min(axis=-1)
            sd = np.where(o > 0, o, -din)
            out = np.maximum(out, (r - sd).max(axis=1))
    return np.maximum(out, 0.0)


def judge(run):
    p = f'single_run/{run}/trace/arm_trace.npz'
    print(f'=== {run}')
    if not os.path.exists(p):
        print(f'  ⛔ 軌跡が無い: {p}（record_arm_trace.py で再生する）')
        return None
    d = np.load(p, allow_pickle=True)
    boxes, c = _boxes(run)
    if boxes is None:
        print('  ⛔ この run の設定に virtual_obstacles が無い（柱を越えて運ぶ課題の run ではない）')
        return None
    rs = c.get('reward_specs') or {}
    print(f'  仕切り {[(lo.tolist(), hi.tolist()) for lo, hi in boxes]}  太さぶん膨らませる {rs.get("obstacle_link_radius")}  '
          f'途中の姿勢 {rs.get("obstacle_sweep")}  減点の係数 {rs.get("obstacle_penalty_scale")}  '
          f'深さの測り方 {rs.get("obstacle_depth", "near")}')
    if rs.get('obstacle_depth', 'near') == 'top':
        # ⭐ 2026-12-23（読み 88）: env の深さは「上端からどれだけ下か」。触れているか（> 0）は near と同じなので合否の線は変わらない。
        #   下の「食い込みの最大」は上端からの深さで、「軌跡から測り直し」（いちばん近い面まで）より大きいのが正しい
        print('  ⭐ obstacle_depth=top: 「食い込みの最大」は上端からの深さ（触れているかは near と同じ。合否の線は同じ）')
    if 'ep_obs_pen' not in d.files:
        print('  ⛔ 軌跡に ep_obs_pen が無い（2026-12-18 より前の record_arm_trace.py で再生した）。再生し直す')
        return None
    target = np.asarray(d['target'], float)
    names = list(d['body_names'])
    n = int(d['ep_count'])
    ok_all = 0
    for k in range(n):
        xpos = np.asarray(d['ep_xpos'][k], float)
        xmat = np.asarray(d['ep_xmat'][k], float)
        cap = np.asarray(d['ep_cap'][k], float)
        rad = np.asarray(d['ep_geom'][k], float)
        pen = np.asarray(d['ep_obs_pen'][k], float)
        if pen.shape[0] != xpos.shape[0] or not np.isfinite(pen).all():
            print(f'  ⛔ 話 {k+1}: 食い込みの列が軌跡と合わない／nan がある（{pen.shape[0]} 対 {xpos.shape[0]} step）')
            return None
        tip = xpos[:, -1] + np.einsum('tij,j->ti', xmat[:, -1], cap[-1][3:])
        dist = np.linalg.norm(tip - target, axis=1)
        last = dist[-LAST:].max()
        re = _repen(xpos, xmat, cap, rad, boxes)
        c1 = pen.max() <= TOL_M
        c2 = (dist.shape[0] >= LAST) and last <= REACH_M
        ok = c1 and c2
        ok_all += ok
        print(f'  話 {k+1}: {"✅" if ok else "❌"}  食い込みの最大 {pen.max()*1000:.1f} mm（{int((pen > TOL_M).sum())} / {pen.shape[0]} step）'
              f'  軌跡から測り直し {re.max()*1000:.1f} mm  最後の 1 秒の最大 {last*1000:.1f} mm'
              f'  先端の z の最大 {tip[:, 2].max():.3f} m'
              + ('  ⚠️ 測り直しが env の値を上回る（測り方の食い違い）' if re.max() > pen.max() + 1e-6 else ''))
    print(f'  → {ok_all} / {n} 話  {"✅ 合格" if (ok_all == n and n == 5) else "❌ 不合格"}'
          + ('' if n == 5 else f'  ⚠️ 話の数が 5 でない（{n}）'))
    print(f'  （リンク {names}、目標 {np.round(target, 4).tolist()}）')
    return ok_all


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    for r in sys.argv[1:]:
        judge(r)
