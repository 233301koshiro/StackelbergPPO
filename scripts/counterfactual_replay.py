#!/usr/bin/env python3
"""**物理のつまみを 1 つずつ変えて再生し、結果がどれだけ動くか**を表にする（反実仮想の再生、2026-10-12）。学習はしない。

[異常を能動的に見つける方法.md](../docs/リポジトリ説明/05_レビューと監査/異常を能動的に見つける方法.md) の方法 3。
「効かないはず」のつまみで結果が大きく動いたら、方策がその物理の穴（または意図しない機構）に頼っている。
過去の実例: 9-241（制御入力を切ると密度の押しの箱が 19.6 → 14.9 m）・9-227（閾値で long の箱が 4.4 → 2.6 m）・9-235（台座を立てると 0 m）。

    python3 scripts/counterfactual_replay.py <run>        # → single_run/<run>/trace/cf_*.npz と cf_summary.txt
    CF_ONLY=可動域 python3 scripts/counterfactual_replay.py <run>   # そのつまみだけ。cf_summary.txt のその行だけ差し替える

基準は自動再生の軌跡（`trace/arm_trace.npz`、学習時の環境・同じ 5 本のくじ）。つまみは学習時の環境（`launch_env.json`）から
1 つだけ反転させる（入っていれば外す、制御入力の切り方は入っていなければ入れる）。⚠️ 学習時と違う物理で動かすので、
落ち方は「その物理で学習したら」より大きめに出る。**大きく動いた行は ⚠️ にして人が見る（⛔ にはしない）。**
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHOREONOID = '/choreonoid_ws/install/bin/choreonoid'
FLAG = 0.20      # 課題の量が 20 % 以上動いたら ⚠️


def knobs(le):
    """学習時の環境から、反転させるつまみの列 (名前, 環境変数の上書き)。空文字＝外す。"""
    out = [('制御入力を切る↔切らない', {'CNOID_CTRL_CLIP': '' if le.get('CNOID_CTRL_CLIP') else '1'})]
    # ⭐ Bug 64（9-247）: tick の完了を待つ↔待たない。旧い run に効くなら、結果が非決定的な物理に頼っていた
    out.append(('tick の完了を待つ↔待たない', {'CNOID_TICK_SYNC': '' if le.get('CNOID_TICK_SYNC') else '1'}))
    if le.get('CNOID_CULLING_DEPTH'):
        out.append(('深い接触を捨てる（閾値 0.05）', {'CNOID_CULLING_DEPTH': ''}))
    if le.get('CNOID_SELF_COLLISION'):
        out.append(('自己干渉なし', {'CNOID_SELF_COLLISION': ''}))
    if le.get('HOCKEY_ARM_BLOCK'):
        out.append(('腕の壁ブロックなし', {'HOCKEY_ARM_BLOCK': ''}))
    if le.get('HOCKEY_WALL_RESTITUTION'):
        out.append(('壁の反射なし', {'HOCKEY_WALL_RESTITUTION': ''}))
    # ⭐ Bug 115（11-29）: 可動域を角度の書き戻しで掛けると、端に置いた関節が荷重を「タダで」受ける。
    #   トルクで掛け直して大きく動いたら、方策が書き戻しに頼っている（先端重の荷物 10 kg は目標の誤差 1.5 → 56 mm）。
    #   既に入っている run（軸6・荷物の答え合わせ）は外して書き戻しに戻す。横型（±180°、軸が鉛直）はほぼ必ずビット単位で同じ
    out.append(('可動域をトルク↔書き戻し', {'CNOID_JOINT_LIMIT_TORQUE': '' if le.get('CNOID_JOINT_LIMIT_TORQUE') else '1'}))
    return out


def metric(d):
    """課題の量: 到達は最後の 200 step の先端と目標の誤差 [mm]（小さいほど良い）、それ以外は対象の移動 [m]。"""
    c = [np.asarray(x, float) for x in d['ep_cubes']]
    if max(np.abs(x[:, 0]).max() for x in c) > 50:          # 到達（箱は退避、9-234）
        tgt = np.asarray(d['target'], float)
        err = []
        for e in range(len(d['ep_xpos'])):
            xp = np.asarray(d['ep_xpos'][e], float)
            xm = np.asarray(d['ep_xmat'][e], float)
            bo = np.asarray(d['ep_bone'][e], float)
            tip = (xp + np.einsum('tlij,lj->tli', xm, bo))[:, -1]
            err.append(np.linalg.norm(tip - tgt, axis=1)[-200:].mean() * 1000)
        return '到達の誤差 mm', np.array(err)
    return '対象の移動 m', np.asarray(d['ep_cube_dx'], float)


def replay(d0, out, ovr):
    """best を学習時の環境に ovr を重ねて再生し、軌跡を返す（再生できなければ None）。"""
    t0 = time.time()
    env = dict(os.environ, EVAL_RESTORE_DIR=str(d0), EVAL_CHECKPOINT='best', TRACE_OUT=str(out),
               USE_CHOREONOID='1', OMP_NUM_THREADS='1', **ovr)
    with open(str(out) + '.log', 'w') as f:
        subprocess.run(['timeout', '-k', '30', '900', CHOREONOID, '--no-window', '--python',
                        'scripts/record_arm_trace.py'], cwd=ROOT, env=env, stdout=f, stderr=f)
    # 前の回の軌跡を今回の結果と取り違えない（消さずに、今回書かれたかを時刻で見る）
    return np.load(out, allow_pickle=True) if out.exists() and out.stat().st_mtime >= t0 else None


def main():
    run = sys.argv[1]
    d0 = ROOT / 'single_run' / run
    base = d0 / 'trace' / 'arm_trace.npz'
    if not base.exists():
        sys.exit(f'{run}: 基準の軌跡（自動再生）が無い')
    le = json.loads((d0 / 'launch_env.json').read_text()) if (d0 / 'launch_env.json').exists() else {}
    b = np.load(base, allow_pickle=True)
    name, v0 = metric(b)
    lines = [f'=== {run}  （{name}、5 話の平均。基準＝学習時の物理 {le}）',
             f'  基準                         {v0.mean():8.2f}  {np.round(v0, 2).tolist()}']
    only = os.environ.get('CF_ONLY', '')
    if only:
        # 自動再生の軌跡は、その run が完走した日のコードで録ってある。古い run では、つまみ以外（その後のコードの直し）でも
        # 結果が動きうるので、今のコードで基準を録り直し、つまみの行はそれと比べる。録った軌跡との差も 1 行出す。
        now = replay(d0, d0 / 'trace' / 'cf_base_now.npz', {})
        if now is None:
            sys.exit(f'{run}: 今のコードで基準を再生できなかった（cf_base_now.npz.log）')
        _, vn = metric(now)
        drift = (vn.mean() - v0.mean()) / (abs(v0.mean()) + 1e-9)
        v0 = vn
        lines.append(f'     基準を今のコードで録り直した（{only} の行の比べる相手。録った軌跡との差 {drift*100:+.0f} %） '
                     f'{v0.mean():8.2f}  {np.round(v0, 2).tolist()}')
    # ⭐ CF_ONLY=<ラベルの一部>（12-02）: そのつまみだけ回し、既にある cf_summary.txt のその行だけを差し替える（ほかの行は残す）。
    #   反実仮想が後から足されたつまみを、過去の run に当て直すため（研究方針.md「可動域の端の扱い」の 3）。
    ks = [k for k in knobs(le) if only in k[0]]
    if only and not ks:
        sys.exit(f'{run}: CF_ONLY={only!r} に合うつまみが無い（{[k[0] for k in knobs(le)]}）')
    for label, ovr in ks:
        out = d0 / 'trace' / f"cf_{'_'.join(f'{k}{v or 0}' for k, v in ovr.items())}.npz"
        d = replay(d0, out, ovr)
        if d is None:
            lines.append(f'  ⚠️ {label:<26} 再生できなかった（{out.name}.log）'); continue
        _, v = metric(d)
        rel = (v.mean() - v0.mean()) / (abs(v0.mean()) + 1e-9)
        big = abs(rel) > FLAG and (name.startswith('対象') or abs(v.mean() - v0.mean()) > 5)
        lines.append(f"  {'⚠️' if big else '  '} {label:<26} {v.mean():8.2f}  {np.round(v, 2).tolist()}  ({rel*100:+.0f} %)")
    summ = d0 / 'trace' / 'cf_summary.txt'
    if only and summ.exists():
        new = dict(zip(['基準を今のコードで録り直した'] + [k[0] for k in ks], lines[2:]))  # ラベル → 新しい行
        merged = []
        for l in summ.read_text().rstrip('\n').split('\n'):
            hit = next((lab for lab in new if lab in l), None)
            merged.append(new.pop(hit) if hit else l)        # 同じつまみの古い行は新しい行に差し替える
        lines = merged + list(new.values())                  # 無かったつまみは末尾に足す
    txt = '\n'.join(lines)
    print(txt)
    summ.write_text(txt + '\n')


if __name__ == '__main__':
    main()
