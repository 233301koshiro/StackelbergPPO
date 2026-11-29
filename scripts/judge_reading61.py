#!/usr/bin/env python3
"""**ギア比に回転子の慣性の費用を付けた学習（系譜 9-361）の事前登録 読み 61 を、規則どおりに表へ並べる**（2026-11-29）。

⭐ なぜ要るか: 読み 61 は 9 本の `_vp_ag` を、同じ seed の `_vp`（費用なし）と並べ、張り付きの数（61-1）と帯（61-2）で読む。
手で写すと取り違えるので、規則（系譜 9-361 の「読み 61」）をそのまま機械で当てる。`judge_reading57.py` と同じ作り。

    python3 scripts/judge_reading61.py --self-check   # 費用なしの `_vp` で事前登録に書いた既知の値（61-1 の 6 / 9 ほか）を再現するか
    python3 scripts/judge_reading61.py --judge        # 前提がそろったら、規則に当てた結果を出す（判定は人が系譜 9-361 に書く）
    python3 scripts/judge_reading61.py                # 前提（完走・目視記録）だけを出す。⭐ 値は出さない

⛔ 11-29 夜（ユーザー「判定から外す」、Bug 115）: 可動域の書き戻しに頼っていた `_ag` の 2 本（`e2e_a1v_pusher_phys_s3_vp_ag`・
  `e2e_a1v_reach_phys_vp_ag`）を判定から外す。61-2 は縦型の到達 seed 1・2 対 押し seed 0・1 の 2 対 2 になる。
  比べる費用なし（`_vp`）も同じ seed にそろえる。
⚠️ 61-3（20 話の再生の成功率）は記録だけ。再生は `--replay-cmds` が出すコマンドで回す（run の 5 話の軌跡は上書きしない）。
⚠️ 速度の上限は 3.1416 rad/s 固定で、低いギア比で速くなる得が入っていない（9-361 の 11-28 の注記、9-364・9-367）。判定の文に添える。

張り付き ＝ 上端から幅の 20 % 以内（第2層と同じ。水平の押しの中腕は cfg `pusher_gearonly_real_ag` の 20〜150 → 124 以上）。
ギア比・リンク長の合計は `d6_bands.trace_metrics`（関節 1 の台座は nan で除いた並び。関節 4 は gears[3]）。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
from d6_bands import band, relation, run_info  # noqa: E402

VISUAL = ROOT / 'docs/研究応用/台帳/目視記録.md'
LB, UB = 20.0, 150.0                       # pusher_gearonly_real(_ag) の gear の lb / ub
PIN = UB - 0.2 * (UB - LB)                 # 124.0

MID = ['tripo_pjp_mid_phys', 'tripo_pjp_mid_phys_s2_ws', 'tripo_pjp_mid_phys_s3']          # seed 0・1・2
REACH = ['e2e_a1v_reach_phys', 'e2e_a1v_reach_phys_s2_ws', 'e2e_a1v_reach_phys_s3']
PUSH = ['e2e_a1v_pusher_phys', 'e2e_a1v_pusher_phys_s2_ws', 'e2e_a1v_pusher_phys_s3']
EXCLUDED = {'e2e_a1v_pusher_phys_s3_vp_ag', 'e2e_a1v_reach_phys_vp_ag'}   # Bug 115 で外した（11-29 夜）

ag = lambda names: [n + '_vp_ag' for n in names]   # noqa: E731
vp = lambda names: [n + '_vp' for n in names]      # noqa: E731
keep = lambda names: [n for n in names if n not in EXCLUDED]   # noqa: E731
J4 = lambda i: i['gears'][3]                       # noqa: E731
LSUM = lambda i: i['link_sum']                     # noqa: E731


def pinned(i):
    """水平の中腕の 3 関節のうち張り付いた数（gears は台座の nan を除いた並び）。"""
    g = i['gears']
    assert len(g) == 3, f"{i['name']}: 関節の数が 3 でない {g}"
    return sum(1 for x in g if x >= PIN)


def prereq(names):
    vis = VISUAL.read_text(encoding='utf-8')
    rows = []
    for n in names:
        i = run_info(n)
        ok_done = bool(i and i['done'])
        ok_vis = f'`{n}`' in vis
        rows.append((n, ok_done, ok_vis))
    return rows


def item_61_1(show):
    out = ['61-1（第2層、水平の押しの中腕、3 seed × 3 関節）: 張り付き（ギア比 ≥ %.0f）の数' % PIN]
    for lab, names in (('費用なし _vp', vp(MID)), ('費用あり _vp_ag', ag(MID))):
        infos = [run_info(n) for n in names]
        if not show:
            out.append(f'  {lab}: （値は出さない）'); continue
        per = [pinned(i) for i in infos]
        allpin = sum(1 for p in per if p == 3)
        b = band(*infos)
        out.append(f'  {lab}: 張り付き {sum(per)} / 9（seed ごと {per}）  ギア比 {[i["gears"] for i in infos]}  '
                   f'全関節が張り付く seed {allpin}  best の帯 [{b[0]:.2f}, {b[1]:.2f}]')
    if show:
        n_ag = sum(pinned(run_info(n)) for n in ag(MID))
        out.append(f'  ⇒ 規則: 費用ありで 3 / 9 以下なら a、4 / 9 以上なら b → **{"a" if n_ag <= 3 else "b"}**（{n_ag} / 9）')
    return out


def item_61_2(show):
    reach_ag, push_ag = keep(ag(REACH)), keep(ag(PUSH))
    seeds = lambda names, full: [full.index(n) for n in names]   # noqa: E731
    rs, ps = seeds(reach_ag, ag(REACH)), seeds(push_ag, ag(PUSH))
    reach_vp, push_vp = [vp(REACH)[k] for k in rs], [vp(PUSH)[k] for k in ps]
    out = [f'61-2（R2、縦型）到達 seed {rs} 対 押し seed {ps}（Bug 115 で 2 本を外した）: 関節 4 のギア比・リンク長の合計']
    for lab, R, P in (('費用あり _vp_ag', reach_ag, push_ag), ('費用なし _vp（同じ seed）', reach_vp, push_vp)):
        if not show:
            out.append(f'  {lab}: （値は出さない）'); continue
        ri, pi = [run_info(n) for n in R], [run_info(n) for n in P]
        res = []
        for qn, key, nd in (('関節 4 のギア比', J4, 1), ('リンク長の合計', LSUM, 3)):
            br, bp = band(*ri, key=key), band(*pi, key=key)
            rel = relation(br, bp)
            res.append(rel != '重なる')
            out.append(f'  {lab} {qn}: 到達 [{br[0]:.{nd}f}, {br[1]:.{nd}f}] 対 押し [{bp[0]:.{nd}f}, {bp[1]:.{nd}f}] → {rel}')
        verdict = 'a（両方とも重ならない）' if all(res) else ('b（片方だけ）' if any(res) else 'c（両方重なる）')
        out.append(f'  ⇒ {lab}: **{verdict}**')
        if lab.startswith('費用あり'):
            out.append(f'     記録: 関節 1〜3 のギア比 到達 {[i["gears"][:3] for i in ri]} 押し {[i["gears"][:3] for i in pi]}'
                       f'  先端の太さ 到達 {[i["tip_r"] for i in ri]} 押し {[i["tip_r"] for i in pi]}')
    if show:
        out.append('  ⚠️ 2 対 2 seed。a でも「R2 が満たされた」とは言わず「費用を付けた設定の 2 seed で分かれた」と書く（読み 61 の注記）')
    return out


def self_check():
    """費用なしの `_vp` で、事前登録（系譜 9-361、11-27）に書いた既知の値を再現するか。"""
    ok = True
    per = [pinned(run_info(n)) for n in vp(MID)]
    want = [2, 3, 1]
    good = per == want
    ok &= good
    print(f"{'✅' if good else '⛔'} 61-1 の費用なし: 張り付き seed ごと {per}（事前登録の値 {want}、計 6 / 9）")
    b = band(*[run_info(n) for n in vp(MID)])
    good = b is not None and round(b[0], 2) == 8.38 and round(b[1], 2) == 8.63
    ok &= good
    print(f"{'✅' if good else '⛔'} 61-1 の費用なし: best の帯 {b}（事前登録の値 [8.38, 8.63]）")
    return ok


def main():
    if '--self-check' in sys.argv:
        sys.exit(0 if self_check() else 1)
    names = ag(MID) + ag(REACH) + ag(PUSH) + vp(MID) + vp(REACH) + vp(PUSH)
    rows = prereq(names)
    print('前提（完走・目視記録）:')
    for n, d, v in rows:
        tag = '（判定から外した）' if n in EXCLUDED else ''
        print(f"  {'✅' if d and v else '⛔'} {n}{tag}  完走 {'✅' if d else '⛔'}  目視記録 {'✅' if v else '⛔'}")
    need = [r for r in rows if r[0] not in EXCLUDED]
    ready = all(d and v for _, d, v in need)
    show = '--judge' in sys.argv and ready
    if '--judge' in sys.argv and not ready:
        print('⛔ 前提がそろっていないので値は出さない')
    for line in item_61_1(show) + item_61_2(show):
        print(line)
    if '--replay-cmds' in sys.argv:
        print('61-3（記録だけ）: 20 話の再生のコマンド（run の軌跡は上書きしない）')
        for n in keep(ag(MID) + ag(REACH) + ag(PUSH)):
            print(f'  EVAL_RESTORE_DIR=single_run/{n} EVAL_CHECKPOINT=best TRACE_EPISODES=20 TRACE_OUT=single_run/{n}/trace/arm_trace_ep20.npz '
                  f'USE_CHOREONOID=1 OMP_NUM_THREADS=1 timeout -k 10 900 /choreonoid_ws/install/bin/choreonoid --no-window '
                  f'--python scripts/record_arm_trace.py > single_run/{n}/trace/arm_trace_ep20.log 2>&1')


if __name__ == '__main__':
    main()
