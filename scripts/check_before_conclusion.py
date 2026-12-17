#!/usr/bin/env python3
"""**結論を書く前に必ず通す検査**（実験系譜 9-114）。

⚠️⚠️ **なぜ要るか**: CLAUDE.md に書いた規律のうち、
**散文だけのものは 9-114 の 1 週間で 10 件破られ、スクリプトがあるものは 0 件だった。**
⭐ **「md に書く」では守られない。実行できる検査に変換する。**

本スクリプトは、**ある run について結論を書いてよいか**を機械で判定する。

    python3 scripts/check_before_conclusion.py e2e_a1_fix3_auto13
    python3 scripts/check_before_conclusion.py --all        # 完走 run 全部

検査するもの（すべて実際に破った規律）:
  1. **完走しているか**（training done!）
  2. ⭐ **再生して軌跡があるか**（§5-2 ⑤-3。9-96・9-113 で破った）
  3. ⭐ **タスクを達成しているか**（未到達どうしを比較しない。9-113 で破った）
  4. **版が混入していないか**（9-105 で判明。audit_run_validity と同じ判定）
  5. **事前登録があるか**（キューか台帳に「読み」が書かれているか。9-101 で破った）
  6〜7. 目視の記録・execution へ入ったか（9-155・9-211）
  8. ⭐ **再生が学習と同じ物理の環境変数か**（launch_env.json と軌跡を照合。9-229 で破った。9-236）
  9. ⭐ **離れたリンクどうしのめり込みが 50 mm 未満か**（Bug 57。9-232）
  10. ⭐ **縦型アームの台座が倒れていないか**（Bug 58。9-235）
  12. ⭐ **物理的にありえない値が無いか**（`check_invariants.py`。2026-10-12）
  11. ⭐ **比べる相手と起動行が、比べる変数以外で違わないか**（Bug 59。9-238）。組は COMPARISONS。
      ⭐ seed の接尾辞は `_s2_ws`・`_s2`・`_s3`・`_s4` を読み、seed 1 の相手はワーカーの種が合う方（`_s2_ws` か `_s2`）を選ぶ（2026-10-29、9-318。旧は `_s2` だけで、`_ws` の run を比べていなかった）。
      任意の 2 本は `--pair A B`（XML と cfg 以外の差を出す）。
      ⭐ 起動行に出ないワーカーの乱数の種も比べる（Bug 76。直す前の seed 1 は 2〜5、直した後は 1001〜1004。2026-10-22）
  13. ⭐ **起動行の robot_param_scale が学習に届いたか**（Bug 74・Bug 75）。記録された値と、
      `log_train.txt` の「⭐ robot_param_scale = …」の行（無い run は当時の config.py が読んだ yml の値）を比べる。
      `--reproduce` で、既知の失敗（凍結が効かなかった R1）と既定値の取り違えを拾えるかを確かめる
  14. ⭐ **根元を固定したタスクの話が、学習の終わりに短くなっていないか**（Bug 82。2026-10-27）。
      実行フェーズは状態が非有限のときしか終わらないので、短い話は物理の発散で切れている
"""
import argparse
import re
from functools import lru_cache
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))


def run_dir(r):
    return ROOT / 'single_run' / r


def ck_done(r):
    log = run_dir(r) / 'log' / 'log_train.txt'
    if not log.exists():
        return False, '学習ログが無い'
    return ('training done!' in log.read_text(encoding='utf-8', errors='ignore'),
            '完走' if 'training done!' in log.read_text(encoding='utf-8', errors='ignore') else '未完走')


def ck_trace(r):
    p = run_dir(r) / 'trace' / 'arm_trace.npz'
    if not p.exists():
        return False, '⛔ 再生していない（§5-2 ⑤-3）。record_arm_trace.py を回すこと'
    return True, f'軌跡あり'


def has_static_body(r):
    """⭐ XML に固定 body（柱・壁）があるか。あると再生ごとに結果が揺れる（9-138）。"""
    import xml.etree.ElementTree as ET
    import yaml
    try:
        cfg = yaml.safe_load(open(run_dir(r) / '.hydra' / 'config.yaml'))
        t = ET.parse(ROOT / 'assets' / 'mujoco_envs' / f"{cfg.get('xml_name')}.xml")
    except Exception:
        return []
    out = []
    for b in t.findall('worldbody/body'):
        n = b.get('name', '')
        if n in ('0',) or b.find('joint') is not None:
            continue          # 腕の根元と、関節を持つ可動体（cube 等）は除く
        if b.find('geom') is not None:
            out.append(n)
    return out


def ck_seen(r):
    """⭐⭐ **図にして目で見たか**（9-155）。

    ⛔⛔ **2026-09-21 まで、36 本の軌跡があって目視の記録は 0 本だった。**
    数値の検査 5 項目を全部通していたのに、**図にしたら 36 本中 10 本でリンクが床より下に出ていた**。
    ⭐ **検査は「見るべきと分かっている量」しか見ない。**
    `docs/研究応用/台帳/目視記録.md` に run 名が書かれているかで判定する。
    """
    log = ROOT / 'docs' / '研究応用' / '台帳' / '目視記録.md'
    png = run_dir(r) / 'trace' / 'view.png'
    if not log.exists():
        return None, '（目視記録.md が無い）'
    txt = log.read_text(encoding='utf-8')
    # ⛔ 2026-10-16（系譜 9-259）: 本文のどこかに `run` があれば通していたので、改名した run の行の注記
    #   「（旧 `tripo_pjp_long_phys`）」で、見ていない 4 本が「見た」になっていた。⭐ 行の最初の `…` だけを run 名とみなす
    seen = {m.group(1) for line in txt.splitlines() for m in [re.match(r'^\|[^`|]*`([^`]+)`', line)] if m}
    if r not in seen:
        hint = ''
        if r.rsplit('_', 1)[0] in txt or r.split('_')[0] in txt:
            hint = ('  ⚠️ **似た名前はある。略記（`_s2` 等）で書いていないか確認すること** — '
                    '⛔ **略記は検査が拾えず「見たのに見ていない」と出る**（2026-09-22 に 11 本で発生）')
        return False, (f'⛔ **目視記録に無い。**`python3 scripts/plot_run.py {r}` で図を作り、'
                       f'**実際に見てから** `docs/研究応用/台帳/目視記録.md` へ '
                       f'**フルネームで** 1 行書くこと（9-155）' + hint)
    if not png.exists():
        return None, '⚠️ 記録はあるが図が無い（`plot_run.py` で作り直せる）'
    return True, '目視記録あり'


def ck_achieved(r):
    """⭐ タスクを達成しているか。未到達どうしの比較を防ぐ（9-113）。"""
    p = run_dir(r) / 'trace' / 'arm_trace.npz'
    if not p.exists():
        return None, '（再生していないので判定不能）'
    d = np.load(p)
    # ⛔⛔ 9-138: 固定 body と接触するタスクは、同じ checkpoint でも再生ごとに揺れる
    #   （ホッケー 64〜308 mm・障害物 254 %）。1 エピソードで達成を判定してはいけない。
    static = has_static_body(r)
    # ⛔ 取り下げ（9-237）: 下の「1 話目は当てにならない」は取り下げた読み。頭の話に特別な性質は無く、捨てない（既定 0）。
    #   残っている意味は「1 話だけで量を比べない」こと（話はどれも初期状態のくじ）
    # ⛔⛔ Bug 47 / 9-142: 軌跡は「読み込み直後の 1 話目」であり、その 1 話は当てにならない
    #   （対照 Pusher で 1 話目 15.11 m 対 3〜6 話 6.54〜15.97 m）。
    #   ⚠️ 反復しても検出できない（毎回 1 話目をやり直すだけ）。
    #   ⭐ 二値の到達判定は 1 話目でも変わらないことが多いが、**量の比較には使えない**。
    # ⭐ Bug 47 / 9-142 の対応後に作られた軌跡は、頭の話を捨てた複数話の要約を持つ。
    if 'ep_cube_dx' in d:
        dx = np.asarray(d['ep_cube_dx'], dtype=float)
        _sk = int(d["ep_skipped"])
        warn = (f'  ⭐ **{len(dx)} 話' + (f'（頭 {_sk} 話を捨てた）**' if _sk else '（全話）**')
                + f'  話ごとの対象移動 [{dx.min():.2f}, {dx.max():.2f}] m ')
        if len(dx) > 1 and dx.max() - dx.min() > 0.2 * max(abs(dx.mean()), 1e-9):
            warn += (f'⚠️ **話ごとの幅が {(dx.max()-dx.min())/max(abs(dx.mean()),1e-9)*100:.0f} % ある。'
                     f'単一の値で順位を付けないこと** ')
    else:
        warn = ('  ⛔ **この軌跡は Bug 47 の対応前に作られており「読み込み直後の 1 話目」である。'
                '取り直すこと**（`record_arm_trace.py` は既定で 5 話走らせ、全話を使う。9-237） ')
    warn += ('' if not static else
            f"  ⛔ **固定 body {static} がある。再生ごとに結果が揺れる（9-138）。"
            f"1 エピソードで判定しないこと** ")
    # ⛔ 9-137: 打ち切られた軌跡で最終位置・到達を語らない。
    #   ⭐ ただし「末尾でまだ動いている」ときだけ警告する。
    #     対象が止まっていれば打ち切りは無害で、毎回出る警告は読まれなくなる（CLAUDE.md §5-2 ①）。
    ov = (run_dir(r) / '.hydra' / 'overrides.yaml')
    txt = ov.read_text(encoding='utf-8') if ov.exists() else ''
    is_reach = 'use_reach=true' in txt
    xp, xm, bo = d['xpos'], d['xmat'], d['bone_offset']
    tip = xp[:, -1, :] + np.einsum('tij,j->ti', xm[:, -1], bo[-1])
    # ⛔ 9-137: 打ち切られた軌跡で最終位置・到達を語らない。
    #   ⭐ ただし **判定に使う量そのもの**が末尾でまだ動いているときだけ警告する。
    #     Pusher は対象が 400 step で止まるので、腕の動きで警告を出すと毎回出て読まれなくなる
    #     （CLAUDE.md §5-2 ①「毎回同じ件数が出る検査は読まれなくなる」）。
    watched = tip if is_reach else d.get('cube', tip)
    n = len(watched)
    tail = watched[int(n * 0.9):]
    moving = float(np.abs(np.diff(tail, axis=0)).max()) if len(tail) > 1 else 0.0
    # ⛔⛔ 2026-09-25: **エピソードが 1 step で終わっている軌跡があった**
    #   （`tripo_v3_reach` / `_smoke` / `rrbot_arm_pusher_fixmorph_s1`）。
    #   ⭐ **図にして step=1 と題に出ていたので気づいた。**数値の検査は全部通っていた。
    #   ⚠️ **この軌跡からは何も言えない。**初期姿勢が写っているだけである。
    if n < 50:
        warn += (f'  ⛔⛔ **エピソードが {n} step で終わっている。初期姿勢が写っているだけで、'
                 f'この軌跡からは何も言えない**（2026-09-25） ')
    if n >= 1200 and moving > 1e-3:
        warn += (f'  ⚠️ **{n} step で打ち切られ、判定対象が末尾でもまだ動いている'
                 f'（{moving*1000:.1f} mm/step）。TRACE_STEPS を増やすこと（9-137）** ')
    if is_reach:
        tgt = d['target']
        dist = np.linalg.norm(tip - tgt, axis=1)
        # ⭐ 2026-10-22（系譜 9-283）: 判定は代表の話のまま、全話の最小距離を添える（押しの「話ごとの対象移動」と同じ）。
        #   何話届けば「到達」とするかは判断が要るので、ここでは変えない
        try:
            z = np.load(p, allow_pickle=True)
            if 'ep_xpos' in z.files and 'ep_bone' in z.files:
                mins = []
                for e in range(len(z['ep_xpos'])):
                    x_e = np.asarray(z['ep_xpos'][e], float)
                    if x_e.ndim != 3 or len(x_e) == 0:
                        continue
                    t_e = x_e[:, -1, :] + np.einsum('tij,j->ti', np.asarray(z['ep_xmat'][e], float)[:, -1],
                                                     np.asarray(z['ep_bone'][e], float)[-1])
                    dd = np.linalg.norm(t_e - tgt, axis=1)
                    mins.append(float(np.nanmin(dd)) if np.isfinite(dd).any() else float('nan'))
                if mins:
                    ok_n = sum(m < 0.01 for m in mins)
                    warn += (f'  ⭐ 話ごとの最小 [{", ".join(f"{m*1000:.0f}" for m in mins)}] mm'
                             f'（{ok_n}/{len(mins)} 話で 10 mm 以内） ')
                    if ok_n not in (0, len(mins)):
                        warn += '⚠️ **届く話と届かない話がある。代表の 1 話で到達を言わないこと** '
        except Exception as ex:   # 添える情報なので判定は止めないが、黙らない
            warn += f'  ⚠️ 話ごとの最小を出せない（{type(ex).__name__}） '
        if dist.min() < 0.01:
            return True, f'到達（最小 {dist.min()*1000:.0f} mm）' + warn
        return False, (f'⛔ **未到達**（最小 {dist.min()*1000:.0f} mm・最終 {dist[-1]*1000:.0f} mm）。'
                        f'⚠️ **未到達どうしの差を「良化」と呼ばないこと**（9-113）' + warn)
    c = d['cube']
    moved = abs(c[-1, 0] - c[0, 0])
    if moved < 1e-3:
        return False, f'⛔ **対象が動いていない**（{moved*1000:.1f} mm）' + warn
    return True, f'対象が {moved:.3f} m 動いた' + warn


@lru_cache(maxsize=None)
def _audit_output():
    """audit_run_validity.py は全 run を 1 回で監査する（約 8.5 秒）。--all で run ごとに回していたので 1 回だけにする（2026-10-19）。"""
    return subprocess.run([sys.executable, str(ROOT / 'scripts' / 'audit_run_validity.py')],
                          capture_output=True, text=True, cwd=ROOT).stdout


def ck_version(r):
    """同じ xml_name の他 run と版が違わないか（9-105）。"""
    out = _audit_output()
    seg = out.split('同じ xml_name なのに中身が違う組')[-1]
    for block in seg.split('⛔ ')[1:]:
        if re.search(rf'^\s+{re.escape(r)}\s', block, re.M):
            xml = block.split(':')[0]
            return False, f'⛔ **{xml} に版の混入あり**。同じ版の run とだけ比較すること（9-105）'
    return True, '版の混入なし'


def _queue_launches(t, r):
    """キューの文字列 t が run 名 r を起動するか。名前をそのまま書いた行のほか、
    ⛔ 2026-10-23: 変数で組み立てた名前（`tripo_pjp_mid_frozen_phys_fx$X`）と、引数に接尾辞を足す形（`RUN=$1_ws`）を拾えず、
    R1 の `_fx_s2` と seed1 の取り直し `_ws` を「事前登録が見つからない」にしていた。"""
    # ⛔ Bug 114（11-27）: 以前は `r in t`（部分一致）で、`tripo_pjp_mid_phys_vp` が `tripo_pjp_mid_phys_vp_nx` を起動するキューにも一致した。
    #   名前の前後が語の文字でないときだけ一致させる
    #   `元:新` の対（queue_1127b_scaled_range.sh の PAIRS）の左側は元の run なので、直後が `:語` の出現は数えない
    # ⛔ Bug 116（11-29）: `元:新:XML:cfg` の 4 つ組（queue_1127e・queue_1129 の PLAN）では新しい名前の直後も `:語` なので、
    #   起動した run 自身まで捨てていた。左側（直前が `:` でない）だけを除き、直前が `:` の出現は数える
    for m in re.finditer(rf'(?<![A-Za-z0-9_]){re.escape(r)}(?![A-Za-z0-9_])', t):
        if t[m.start() - 1:m.start()] == ':' or not re.match(r':[A-Za-z]', t[m.end():m.end() + 2]):
            return True
    # 変数は、末尾なら seed の接尾辞（`$X` ＝ 空か `_s2`）、途中なら 1〜2 語（`tripo_${1}_phys_s2` の `pjp_long`）にだけ一致させる。
    #   何にでも一致させると `tripo_pjp_mid_phys$X` が `tripo_pjp_mid_phys_nosync` まで拾う
    #   ⛔ Bug 99（11-07）: 途中の変数は 1〜2 語なら何でも通したので、queue_phys.sh の `tripo_${1}_phys_s2` が
    #   `tripo_pjr236p_phys_s2` まで拾った。途中の変数に入る値は、同じキューに単独の語として書いてあるもの（`for A in "pjp_long …"`）に限る
    var = r'\$\{?\w+\}?'
    for m in re.finditer(rf'[A-Za-z0-9_]{{4,}}(?:{var}[A-Za-z0-9_]*)+', t):
        parts = re.split(var, m.group(0))
        pat = ''.join(re.escape(p) + ('' if i == len(parts) - 1 else
                      ('(?:_s\\d+)?' if i == len(parts) - 2 and not parts[-1] else '([A-Za-z0-9]+(?:_[A-Za-z0-9]+)?)'))
                      for i, p in enumerate(parts))
        mm = re.fullmatch(pat, r)
        if mm and all(re.search(rf'(?<!\w){re.escape(v)}(?!\w)', t) for v in mm.groups()):
            return True
    for suf in set(re.findall(r'\$\{?1\}?(_[A-Za-z0-9_]+)', t)):
        if r.endswith(suf) and re.search(rf'(?<![\w]){re.escape(r[:-len(suf)])}(?![\w])', t):
            return True
    return False


def _queue_log_launched(q):
    """キュー q（scripts/queue_*.sh）のログ single_run/<名前>.log にある「<run> launched」の run 名の集合。ログが無ければ None。"""
    log = ROOT / 'single_run' / (q.stem + '.log')
    if not log.exists():
        return None
    return set(re.findall(r'(?:^|\s)([A-Za-z0-9_]+) launched\b', log.read_text(encoding='utf-8', errors='ignore'), re.M))


def ck_prereg(r):
    """事前登録（読み）がキューか台帳にあるか。"""
    for q in (ROOT / 'scripts').glob('queue_*.sh'):
        t = q.read_text(encoding='utf-8')
        # ⛔ 12-11（読み 70）: `RUN:CFG:SEED:SCALE` の PLAN（queue_1209_payload_tiers.sh）は、起動する run 名の直後が `:語` なので
        #   Bug 114 の「`元:新` の左側（元の run）」の除外に当たり、8 本中 7 本を「事前登録が見つからない」にしていた。
        #   キューのログに「<run> launched」があれば、そのキューが r を起動した一次の証拠なので、名前の書き方に依らず拾う
        if ('読み' in t or '停止条件' in t) and r in (_queue_log_launched(q) or ()):
            return True, f'{q.name} に読みあり（ログに launched）'
        if _queue_launches(t, r) and ('読み' in t or '停止条件' in t):
            # ⛔ Bug 114: 元の run の名前を「比べる相手・起動行の元」として書いただけのキューも一致する（9-361・9-362 のキューは元の名前を並べる）。
            #   キューのログに「<run> launched」の行があり、r が既に在るのにその中に無ければ、このキューは r を起動していない
            launched = _queue_log_launched(q)
            if launched and r not in launched and (ROOT / 'single_run' / r / 'log').exists():   # まだ起動していない run は判断しない（キューが途中）
                continue
            return True, f'{q.name} に読みあり'
    led = (ROOT / 'docs/研究応用/台帳/実験系譜.md').read_text(encoding='utf-8')
    for m in re.finditer(r'^### .*$', led, re.M):
        seg = led[m.start():m.start() + 6000]
        if re.search(rf'(?<![A-Za-z0-9_]){re.escape(r)}(?![A-Za-z0-9_])', seg) and ('事前' in seg or '読み' in seg):
            return True, '台帳に読みあり'
    return False, '⚠️ 事前登録が見つからない（結果を見てから読み方を決めていないか）'


def ck_entered_exec(r):
    """⭐⭐⭐ **execution フェーズへ本当に入ったか**（2026-10-03、系譜 9-211）。

    ⛔⛔ **`hockey_bank7` は 20 epoch すべて `exec_R_eps` が厳密に 0.00 だった。**
      初期姿勢の探索が全滅して `transit_execution()` が例外で落ち、
      **1 エピソードも execution へ入っていなかった。**
      ⛔ だが裸の `except:` が例外を握りつぶしていたので、ログは「学習が進んでいない」に見えた。
      ⭐ 既知良好の `hockey_bank6` は同じ ep18 で **−0.38** だった。

    ⚠️⚠️ **他の 6 項目はどれもこれを検出できない。**完走するし、再生もでき、
      軌跡ファイルも作られる（中身が空でも）。⭐ **「厳密に 0.00 が続く」が署名である。**

    ⚠️ 赤にするのは **全 epoch が厳密に 0（5 epoch 以上の run）**のときだけ。
      「0 が 5 epoch 続いたら赤」にすると、制御コストを 0 にしたホッケー（`hockey_bank9*`、系譜 9-229）の
      「パックに触れない話の報酬は本当に 0」を拾って誤報になる（2026-11-13 に試して 4 本で出た）。
      そのため ep0 だけ値があり後が 0 の `_aborted_hockey_bank7_s2_slowblock` は拾えない。

    ⭐ 丸めない値で見る（2026-11-13、系譜 9-346・Bug 104）。ログの `exec_R_eps` は 2 桁に丸めてあり、
      execution に入っていても行動がごく小さい方策（`ra15_tp_rate_beta_ext400`、−2×10⁻⁴〜−1×10⁻⁶）は
      200 epoch すべて 0.00 / −0.00 と出て ⛔⛔ の誤報になった。tensorboard の `exec_R_eps_avg` は丸めていない。
      読めないときだけログの 2 桁で見る（そのときは誤報がありうると出す）。
    """
    log = run_dir(r) / 'log' / 'log_train.txt'
    if not log.exists():
        return False, '学習ログが無い'
    vals, src = _exec_eps_unrounded(r), 'tensorboard の exec_R_eps_avg（丸めない値）'
    if not vals:
        import re as _re
        vals = [float(v) for v in _re.findall(r'exec_R_eps\s+(-?[\d.]+)', log.read_text(encoding='utf-8', errors='ignore'))]
        src = 'ログの exec_R_eps（2 桁に丸めた値。行動がごく小さい方策は 0.00 に丸まり誤報になりうる）'
    if not vals:
        return None, '⚠️ exec_R_eps が読めない（古い形式？）'
    zeros = sum(1 for v in vals if v == 0.0)
    if zeros == len(vals) and len(vals) >= 5:
        return False, (f'⛔⛔ **exec_R_eps が {len(vals)} epoch すべて厳密に 0**（{src}）。'
                       f'1 エピソードも execution へ入っていない疑い（9-211）。'
                       f'⭐ stdout を `grep arm_safe_init` し、`transit_execution` の例外を見ること')
    return True, f'exec_R_eps が非ゼロの epoch {len(vals)-zeros}/{len(vals)}（{src}）'


def _exec_eps_unrounded(r):
    """tensorboard の `exec_R_eps_avg` を epoch 順に返す。読めなければ空。"""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return []
    by_step = {}
    for f in sorted((run_dir(r) / 'tb').glob('events.out.tfevents.*')):
        try:
            ea = EventAccumulator(str(f), size_guidance={'scalars': 0})
            ea.Reload()
            if 'exec_R_eps_avg' in ea.Tags().get('scalars', []):
                for e in ea.Scalars('exec_R_eps_avg'):
                    by_step[e.step] = e.value
        except Exception:
            continue
    return [by_step[k] for k in sorted(by_step)]


def ck_ep_len(r):
    """⭐ 根元を固定したアームの話が、学習の終わりに短くなっていないか（2026-10-27、Bug 82・系譜 9-310）。

    根元を固定したアーム（XML の根元に free joint が無い。`pusher.py` の `is_fixed_base`。この研究のアームは全部）と到達（`use_reach`）の
    実行フェーズは、状態が非有限になったときしか終わらない（`pusher.py`）。起動行の `fix_base=true` の有無では決まらない（平面アームには無い）。
    話の長さは max_nsteps（既定 1000）になるはずで、短いなら物理が発散して切れている。到達の報酬は毎 step 負なので、
    切れるほど合計が良くなり、方策がそれを学ぶ（D-5 は 2 seed とも約 1000 → 30〜70 step）。exec_R_eps の「良化」に見える。
    1 話の step 数は exec_R_eps ÷ exec_R で見積もる（|exec_R| が小さい epoch は割り算が暴れるので飛ばす）。
    """
    log = run_dir(r) / 'log' / 'log_train.txt'
    if not log.exists():
        return None, '⚠️ 学習ログが無い'
    rows = re.findall(r'exec_R\s+(-?[\d.]+)\s+exec_R_eps\s+(-?[\d.]+)', log.read_text(encoding='utf-8', errors='ignore'))
    lens = [float(b) / float(a) for a, b in rows if abs(float(a)) >= 0.01]
    if len(lens) < 10:
        return True, f'報酬が小さく話の長さを見積もれる epoch が {len(lens)} 個（10 未満なので見ない）'
    last = float(np.median(lens[-10:]))
    if last < 500:
        return False, (f'⛔ 学習の終わり 10 epoch の話の長さ（exec_R_eps ÷ exec_R）の中央値 {last:.0f} step（max_nsteps 1000）。'
                       f'物理が発散して話が切れている疑い。exec_R_eps の良化は話が短くなっただけかもしれない（Bug 82）')
    return True, f'学習の終わりの話の長さ 約 {last:.0f} step'


def _launch_env(r):
    p = run_dir(r) / 'launch_env.json'
    if not p.exists():
        return None
    import json
    return json.loads(p.read_text(encoding='utf-8'))


def ck_replay_env(r):
    """⭐ 系譜 9-236: **再生が学習と同じ物理の環境変数で行われたか**。

    ⛔ 9-229 で `HOCKEY_*` を渡し忘れ、別の物理で再生して結論を書きかけた。
    """
    le = _launch_env(r)
    p = run_dir(r) / 'trace' / 'arm_trace.npz'
    if le is None:
        return None, '⚠️ launch_env.json が無い（9-236 より前の run）。再生の環境は照合できない'
    if not p.exists():
        return False, '⛔ 再生していない'
    import json
    d = np.load(p, allow_pickle=True)
    if 'replay_env' not in d.files:
        return False, '⛔ 軌跡に再生の環境が記録されていない（9-236 より前の再生）。取り直すこと'
    re_ = json.loads(str(d['replay_env']))
    diff = {k: (le.get(k), re_.get(k)) for k in set(le) | set(re_) if le.get(k) != re_.get(k)}
    if diff:
        return False, f'⛔ 学習と再生で物理の環境変数が違う: {diff}'
    return True, f'学習と同じ環境で再生（{le}）'


def ck_far_pen(r):
    """⭐ 系譜 9-227・9-232: **離れたリンクどうしのめり込みが 50 mm 未満か**（Bug 57 が直っているか）。"""
    if not (run_dir(r) / 'trace' / 'arm_trace.npz').exists():
        return False, '⛔ 再生していない'
    sys.path.insert(0, str(ROOT / 'scripts'))
    from check_self_penetration import measure
    w, fr, pr, T, far = measure(r)
    msg = f'離れた組の最大めり込み {far[0]*1000:.0f} mm（step の {far[1]*100:.1f} %{"、" + "×".join(far[3]) if far[3] else ""}）'
    # ⭐ Bug 72: 古い軌跡はカプセルの始点を持たず、関節の後ろへのはみ出しが見えない
    if not far[2]:
        msg += ('  ⚠️ 軌跡にカプセルの始点が無い（2026-10-20 より前の再生）。関節の後ろへのはみ出しは見ていない'
                '（`audit_capsule_ext.py` で見る）')
    le = _launch_env(r) or {}
    if not le.get('CNOID_SELF_COLLISION'):
        return None, f'⚠️ 自己干渉なしで学習（または記録なし）。{msg}'
    if far[0] >= 0.05:
        return False, f'⛔ {msg}。5 cm を越えている＝接触が捨てられた疑い（Bug 57）'
    return True, msg


def ck_fold(r):
    """⭐ 系譜 9-287: **隣り合うリンクを 120° を超えて折り返す姿勢を使っていないか**（同じ平面に並べた実機では当たる）。

    学習は隣り合う組を判定しない（関節で必ず重なる）ので、ここは止めずに ⚠️ を出す。使っていれば、結論に
    「実機では段違いの取り付けが要る」を添える（禁じたときの成績は学習し直さないと分からない）。
    """
    if not (run_dir(r) / 'trace' / 'arm_trace.npz').exists():
        return False, '⛔ 再生していない'
    sys.path.insert(0, str(ROOT / 'scripts'))
    from check_self_penetration import fold, FOLD_DEG
    mx, fr, pr, ne = fold(r)
    msg = f'隣り合う組の最大の曲げ {mx:.1f}°、{FOLD_DEG:.0f}° 超は全 {ne} 話の step の {fr*100:.1f} %'
    if fr > 0.01:
        return None, (f'⚠️ {msg}（{"×".join(pr)}）。同じ平面の実機では当たる姿勢を使っている → 結論に'
                      '「実機では段違いの取り付けが要る」を添える（想定問答 Q18・Q33）')
    return True, msg


def ck_base(r):
    """⭐ 系譜 9-235・Bug 58: **縦型アームの台座が倒れていないか**。"""
    import json as _j
    p = run_dir(r) / 'trace' / 'arm_trace.npz'
    cfgp = run_dir(r) / '.hydra' / 'config.yaml'
    if not p.exists() or not cfgp.exists():
        return None, '⚠️ 軌跡か設定が無い'
    import yaml
    c = yaml.safe_load(cfgp.read_text(encoding='utf-8'))
    xp = ROOT / 'assets' / 'mujoco_envs' / f"{c.get('xml_name')}.xml"
    m = re.search(r'<body name="1"[^>]*>.*?fromto="([^"]+)"', xp.read_text(encoding='utf-8'), re.S) if xp.exists() else None
    if not m:
        return None, '⚠️ 台座の形を XML から読めない'
    ft = [float(x) for x in m.group(1).split()]
    d0 = np.array(ft[3:]) - np.array(ft[:3])
    if abs(d0[2]) < 0.9 * np.linalg.norm(d0):
        return True, '横型（柱の台座なし）'
    d = np.load(p, allow_pickle=True)
    names = [str(n) for n in d['body_names']]
    b = np.asarray(d['ep_bone'][0] if 'ep_bone' in d.files else d['bone_offset'], float)[names.index('1')]
    tilt = float(np.degrees(np.arccos(np.clip(b[2] / np.linalg.norm(b), -1, 1))))
    if c.get('fix_base'):
        return (tilt < 0.5), (f'台座 {tilt:.1f}°（fix_base あり）' if tilt < 0.5 else f'⛔ fix_base なのに台座が {tilt:.1f}° 傾いている')
    return (None if tilt > 10 else True), (f'⚠️ 縦型で台座が {tilt:.1f}° 倒れている（Bug 58。fix_base なし）' if tilt > 10 else f'台座 {tilt:.1f}°')


# ⭐ 11. 比べる相手と起動行が「比べる変数」以外で違わないか（Bug 59・系譜 9-238）。
#   ⛔ 9-136 は XML だけ diff して「1 変数」とし、起動行の報酬の違いを見落とした。
#   ⭐ 修論が比べる組をここに書く（名前は seed0。_s2 どうしも同じ組として見る）。
#   各組: (名前, run の列, 違ってよいキー)。'TASK' は到達 対 押し＝報酬のキーは違って当然なので COMMON だけ比べる。
NX362 = {'cfg', 'launch_env.CNOID_PIPE_WALL', 'launch_env.CNOID_JOINT_MAX_VEL_GEAR_REF'}   # 9-362 の組で違ってよいもの
COMPARISONS = [
    # ⭐ 9-246: 実在の物理で全部やり直した *_phys（それ以前の *_scgc は 9-232〜9-245）
    ('押しの柱（4.4.3）', ['tripo_pjp_long_phys', 'tripo_pjp_mid_phys', 'tripo_pjdp_prox_phys', 'tripo_pjdp_dist_phys'], {'xml_name'}),
    ('armature 1.71 対 1（long）', ['tripo_pjp_long_phys', 'tripo_pjp_long_phys_arm1'], {'xml_name'}),
    ('armature 1.71 対 1（mid）', ['tripo_pjp_mid_phys', 'tripo_pjp_mid_phys_arm1'], {'xml_name'}),
    # ⛔ Bug 74: tripo_pjp_mid_frozen_phys は凍結が効いていなかった（mid と全 epoch 一致）ので組から外し、_fx で取り直す（9-281）。
    #   same_curve はこの旧い組で「200 epoch すべて一致」を拾うことを 10-22 に確かめた（組に残すと正しい mid まで ⛔ になる）
    ('R1 形の凍結（4.4.1）', ['tripo_pjp_mid_phys', 'tripo_pjp_mid_frozen_phys_fx'], {'robot_param_scale'}),
    ('R2 縦型の到達 対 押し', ['e2e_a1v_reach_phys', 'e2e_a1v_pusher_phys'], 'TASK'),
    # ⭐ Bug 72（10-21）: 短腕も 11 のはみ出しで台座に食い込んでいたので、門を直して取り直す（queue_short_capgate.sh）
    ('到達マトリクス（4.4.3.2）', ['tripo_pj_mid_phys', 'tripo_pj_long_phys', 'tripo_pj_short_phys_cg'], {'xml_name', 'env_specs.init_self_contact_caps'}),
    ('短腕 到達 門の修正の前後（Bug 72）', ['tripo_pj_short_phys', 'tripo_pj_short_phys_cg'], {'env_specs.init_self_contact_caps'}),
    ('マトリクス 到達 対 押し（4.4.3.2）', ['tripo_pj_mid_phys', 'tripo_pjp_mid_phys'], 'TASK'),
    ('配分・到達（4.4.3.3）', ['tripo_pjd_prox_phys', 'tripo_pjd_dist_phys'], {'xml_name'}),
    # ⭐ Bug 72: 門を本当のカプセルで測る取り直し（queue_dist_capgate.sh）。prox は構造上食い込めないので設定の有無で環境は同じ
    ('配分・到達 門の修正後（4.4.3.3、Bug 72）', ['tripo_pjd_prox_phys', 'tripo_pjd_dist_phys_cg'], {'xml_name', 'env_specs.init_self_contact_caps'}),
    ('配分・押し 門の修正後（Bug 72）', ['tripo_pjdp_prox_phys', 'tripo_pjdp_dist_phys_cg'], {'xml_name', 'env_specs.init_self_contact_caps'}),
    ('dist 到達 門の修正の前後（Bug 72）', ['tripo_pjd_dist_phys', 'tripo_pjd_dist_phys_cg'], {'env_specs.init_self_contact_caps'}),
    ('閉ループ 1.99 倍（4.5）', ['tripo_pjr199_phys', 'tripo_pj_short_phys_cg'], {'xml_name', 'env_specs.init_self_contact_caps'}),
    ('閉ループ 関節固定（4.5.5）', ['e2e_a1_reach_phys', 'e2e_a1_fix3_reach_phys'], {'xml_name'}),
    ('付録D 到達 対 押し', ['tripo_v3_reach2_phys', 'tripo_arm_v3_pusher_phys'], 'TASK'),
    ('マトリクス 押し（4.4.3.2）', ['tripo_pjp_short_phys_cg', 'tripo_pjp_mid_phys', 'tripo_pjp_long_phys'], {'xml_name', 'env_specs.init_self_contact_caps'}),
    ('閉ループ 2.11 倍 押し（4.5.4）', ['tripo_pjr211p_phys', 'tripo_pjp_short_phys_cg'], {'xml_name', 'env_specs.init_self_contact_caps'}),
    ('閉ループ 関節固定 押し（4.5.5）', ['e2e_a1_pusher_phys', 'e2e_a1_fix3_pusher_phys'], {'xml_name'}),
    ('関節固定 到達 対 押し（4.5.5）', ['e2e_a1_reach_phys', 'e2e_a1_pusher_phys'], 'TASK'),
    # ⭐ 9-317（10-29）: 第3層の提案どおり到達の中間の関節 1 を固定（queue_1029_fix1_seed2.sh）
    ('第3層の提案 関節 1 固定（9-317）', ['tripo_pj_mid_phys', 'tripo_pj_mid_phys_fix1'], {'xml_name'}),
    # ⭐ 9-334（11-04）: 形を凍結した押しの配分（想定問答 Q58、queue_1104_frozen_alloc_455.sh）
    ('凍結の配分 押し（9-334 ㊵）', ['tripo_pjdp_prox_frozen_phys_fx', 'tripo_pjdp_dist_frozen_phys_cg_fx'], {'xml_name', 'env_specs.init_self_contact_caps'}),
    ('根元重 凍結 対 最適化（9-334）', ['tripo_pjdp_prox_phys', 'tripo_pjdp_prox_frozen_phys_fx'], {'robot_param_scale'}),
    ('先端重 凍結 対 最適化（9-334）', ['tripo_pjdp_dist_phys_cg', 'tripo_pjdp_dist_frozen_phys_cg_fx'], {'robot_param_scale'}),
    # ⭐ 9-320（10-29）: D-5 の長い腕で形を固定した対照（queue_1029_long_frozen.sh）
    ('D-5 長い腕の形の固定（9-320）', ['e2e_a1v_obspen_reach_phys_long', 'e2e_a1v_obspen_reach_phys_long_frozen'], {'robot_param_scale'}),
    # ⭐ 9-329（10-29）: 軸6 L-4 の押し、β（長さだけ学習）と α（形を固定）。比べる変数は robot_param_scale だけ（queue_ra15_l4.sh、ブランチ）
    ('軸6 L-4 押し β 対 α（9-329）', ['ra15_pusher_beta', 'ra15_pusher_alpha'], {'robot_param_scale'}),
    # ⭐ 9-339・9-340（11-06）: 助言を強める閉ループ（queue_1106_advice.sh、想定問答 Q64）
    ('閉ループ 押しの倍率に押す距離を足す 2.36 対 2.11 倍（9-339 ㊻）', ['tripo_pjr236p_phys', 'tripo_pjr211p_phys'], {'xml_name'}),
    ('第2層の助言 ギア比の上限 300 対 150（9-340 ㊼）', ['tripo_pjp_mid_phys_ub300', 'tripo_pjp_mid_phys'], {'cfg'}),
    # ⭐ 9-343（11-06）: 軸6 L-4 の取り直し、制御コスト 0.04 → 0.16（Bug 94。queue_ra15_cc016.sh、ブランチ）
    ('軸6 L-4 取り直し β 対 α・制御コスト 0.16（9-343 ㊾）', ['ra15_pusher_beta_cc016', 'ra15_pusher_alpha_cc016'], {'robot_param_scale'}),
    ('軸6 L-4 β の制御コスト 0.16 対 0.04（9-343）', ['ra15_pusher_beta_cc016', 'ra15_pusher_beta'], {'reward_specs.ctrl_cost_coeff'}),
    # ⭐ 9-362（11-27）: 実在に近づけた設計空間（cfg *_nxag: 後方延長なし・太さを設計長に比例・回転子の慣性 ∝ ギア比²）と元（queue_1127b_scaled_range.sh）。
    #   起動行で違うのは cfg と launch_env の 2 変数（CNOID_PIPE_WALL・CNOID_JOINT_MAX_VEL_GEAR_REF、9-367）だけ。
    #   ⛔ Bug 123（12-01）: 9-367 で run 名が *_nx → *_nxagv に変わったのに、ここは *_nx のままで 4 組とも「比べる相手が無い」と素通りしていた
    ('設計空間の直し 対 元 押し 中腕（9-362）', ['tripo_pjp_mid_phys_vp_nxagv', 'tripo_pjp_mid_phys_vp'], NX362),
    ('設計空間の直し 対 元 押し 長腕（9-362）', ['tripo_pjp_long_phys_vp_nxagv', 'tripo_pjp_long_phys_vp'], NX362),
    ('設計空間の直し 対 元 到達 中腕（9-362）', ['tripo_pj_mid_phys_nxagv', 'tripo_pj_mid_phys'], NX362),
    ('設計空間の直し 対 元 到達 長腕（9-362）', ['tripo_pj_long_phys_nxagv', 'tripo_pj_long_phys'], NX362),
    # ⭐ 12-01 夜: 9-362 の seed 1・2（queue_1202_nxagv_seeds.sh、読み 62-4〜62-6）。元は修論の帯を作った同じ seed の run
    ('設計空間の直し 対 元 押し 中腕 seed1（9-362）', ['tripo_pjp_mid_phys_s2_ws_vp_nxagv', 'tripo_pjp_mid_phys_s2_ws_vp'], NX362),
    ('設計空間の直し 対 元 押し 長腕 seed1（9-362）', ['tripo_pjp_long_phys_s2_ws_vp_nxagv', 'tripo_pjp_long_phys_s2_ws_vp'], NX362),
    ('設計空間の直し 対 元 到達 中腕 seed1（9-362）', ['tripo_pj_mid_phys_s2_ws_nxagv', 'tripo_pj_mid_phys_s2_ws'], NX362),
    ('設計空間の直し 対 元 到達 長腕 seed1（9-362）', ['tripo_pj_long_phys_s2_ws_nxagv', 'tripo_pj_long_phys_s2_ws'], NX362),
    ('設計空間の直し 対 元 押し 中腕 seed2（9-362）', ['tripo_pjp_mid_phys_s3_vp_nxagv', 'tripo_pjp_mid_phys_s3_vp'], NX362),
    ('設計空間の直し 対 元 押し 長腕 seed2（9-362）', ['tripo_pjp_long_phys_s3_vp_nxagv', 'tripo_pjp_long_phys_s3_vp'], NX362),
    ('設計空間の直し 対 元 到達 中腕 seed2（9-362）', ['tripo_pj_mid_phys_s3_nxagv', 'tripo_pj_mid_phys_s3'], NX362),
    ('設計空間の直し 対 元 到達 長腕 seed2（9-362）', ['tripo_pj_long_phys_s3_nxagv', 'tripo_pj_long_phys_s3'], NX362),
    # ⭐ 読み 76（12-17、系譜 9-373）: 旋回 90°・0 kg の seed 1 で、補正なしと補正あり（待たせる）を比べる。run 名の _s2 は途中にあるので _split_seed は拾わない
    ('旋回 90° 0 kg 補正なし 対 補正あり待たせる seed 1（読み 76）', ['e2e_a1v_armA90_p0_fl_s2_vp_nxag_fz', 'e2e_a1v_armA90_p0_fl_s2_vp_nxag_zds'], {'robot_param_scale', 'design_start_ctrl_std'}),
]
# 到達 対 押しでも同じでなければならないキー
COMMON = {'reward_specs.ctrl_cost_coeff', 'fix_base', 'robot_param_scale', 'fix_skeleton',
          'env_specs.init_self_contact', 'max_epoch_num', 'num_threads', 'launch_env'}
# 指定が無いときにコードが使う値（pusher.py）。⛔ Bug 59 は「書いていない＝既定値」が見えなかった
# ⛔ Bug 75: これは yml にも無いときの値。run の cfg の yml にあればそちらが効く（_yml_defaults）
DEFAULTS = {'reward_specs.ctrl_cost_coeff': '0.0001', 'reward_specs.contact_weight': '1.0',
            'reward_specs.init_contact_penalty': '50.0', 'env_specs.arm_safe_init': 'False',
            'fix_base': 'False', 'env_specs.init_self_contact': 'False', 'robot_param_scale': '0.1'}
# ⭐ 承知の上で残した差（理由を必ず書く）
ACCEPTED = {}   # 9-238 の実在の到達の arm_safe_init は *_phys では無くなった（全部の到達がそろう）
IGNORE = {'seed', 'hydra.run.dir', 'enable_wandb'}


def _norm(v):
    try:
        return repr(float(v))
    except ValueError:
        return str(v).lower()


def _raw_overrides(r):
    import yaml
    p = run_dir(r) / '.hydra' / 'overrides.yaml'
    if not p.exists():
        return None
    o = {}
    for line in yaml.safe_load(p.read_text(encoding='utf-8')) or []:
        k, _, v = str(line).partition('=')
        o[k.lstrip('+~')] = v
    # ⭐ 自分自身からの再開（restore_dir が自分のフォルダ）は条件の違いではないので外す
    if o.get('restore_dir', '').rstrip('/').endswith('/' + r):
        o.pop('restore_dir'); o.pop('epoch', None)
    return o


@lru_cache(maxsize=None)
def _yml_defaults(cfg):
    """⭐ Bug 75: 起動行に無いキーで効く値のうち、cfg の yml が決めるもの（config.py と同じ読み方）。"""
    import yaml
    p = ROOT / 'design_opt' / 'cfg' / f'{cfg}.yml'
    if not p.exists():
        return {}
    y = yaml.safe_load(p.read_text(encoding='utf-8')) or {}
    out = {}
    if 'robot_param_scale' in y:
        out['robot_param_scale'] = y['robot_param_scale']
    if (y.get('robot') or {}).get('fix_base') is not None:
        out['fix_base'] = y['robot']['fix_base']
    for s in ('reward_specs', 'env_specs'):
        for k, v in (y.get(s) or {}).items():
            out[f'{s}.{k}'] = v
    return out


_EFF_SCALE = re.compile(r'⭐ robot_param_scale = (\S+?)（')


def _effective_scale(r, o):
    """学習に効いた robot_param_scale と、その出どころ。

    Bug 74 の修正（c86c04e）より後の run は train.py が ⭐ の行を出す。その行が無い run は、
    当時の config.py が起動行を捨てて yml だけを読んでいた。r=None は修正後のコードで走らせた場合。
    """
    yml = _yml_defaults(o.get('cfg', ''))
    log = run_dir(r) / 'log' / 'log_train.txt' if r else None
    if log is not None and log.exists():
        m = _EFF_SCALE.search(log.read_text(encoding='utf-8', errors='ignore'))
        if m:
            return m.group(1), 'log_train.txt'
        return yml.get('robot_param_scale', 0.1), 'yml（Bug 74 の修正前の run）'
    return o.get('robot_param_scale', yml.get('robot_param_scale', 0.1)), '起動行か yml'


def _resolve(o, r=None):
    """起動行の上書きを、効いた値の辞書にする: コードの既定 → cfg の yml → 起動行。robot_param_scale は効いた値。"""
    full = {k: _norm(v) for k, v in DEFAULTS.items()}
    full.update({k: _norm(v) for k, v in _yml_defaults(o.get('cfg', '')).items()})
    full.update({k: _norm(v) for k, v in o.items()})
    full['robot_param_scale'] = _norm(_effective_scale(r, o)[0])
    return full


def _effective_launch_env(r, o=None):
    """比べるための launch_env。⭐ 12-08: 起動行に `init_self_contact_caps` の旗があれば、環境変数
    CNOID_SELF_CONTACT_CAPS は効かない（pusher.py の門は旗を先に見る。Bug 128）ので外す。
    E1（`queue_1127d`）は 8 本とも旗があり、12-04 より前の seed 0 だけ環境変数が無かった → 同じ条件なのに ⛔ を出していた"""
    le = dict(_launch_env(r) or {})
    o = _raw_overrides(r) if o is None else o
    if o and 'env_specs.init_self_contact_caps' in o:
        le.pop('CNOID_SELF_CONTACT_CAPS', None)
    return le


def _overrides(r):
    o = _raw_overrides(r)
    if o is None:
        return None
    full = _resolve(o, r)
    full['launch_env'] = str(sorted(_effective_launch_env(r, o).items()))
    return full


def diff_runs(a, b, allowed):
    """a と b の起動行で、allowed 以外に違うキーを返す。allowed='TASK' なら COMMON だけ比べる。"""
    oa, ob = _overrides(a), _overrides(b)
    if oa is None or ob is None:
        return None
    # ⭐ Bug 123（12-01）: 'launch_env.<変数>' を allowed に書くと、その変数だけを外して launch_env を比べる（丸ごと許すと他の物理の違いを見逃す）
    skip = {k.split('.', 1)[1] for k in allowed if k.startswith('launch_env.')} if allowed != 'TASK' else set()
    if skip:
        for o_, r_ in ((oa, a), (ob, b)):
            o_['launch_env'] = str(sorted((k, v) for k, v in _effective_launch_env(r_).items() if k not in skip))
    keys = COMMON if allowed == 'TASK' else (set(oa) | set(ob)) - IGNORE - set(allowed)
    out = []
    for k in sorted(keys):
        va, vb = oa.get(k, '(なし)'), ob.get(k, '(なし)')
        if va != vb and (a, k) not in ACCEPTED and (b, k) not in ACCEPTED:
            out.append(f'{k}: {va} 対 {vb}')
    return out


def _exec_curve(r):
    log = run_dir(r) / 'log' / 'log_train.txt'
    return re.findall(r'exec_R_eps\s+(-?[\d.]+)', log.read_text(encoding='utf-8', errors='ignore')) if log.exists() else []


def same_curve(a, b, n_min=5):
    """⛔ Bug 74（系譜 9-281）: 同じ seed で比べる変数だけ違うのに exec_R_eps が全 epoch 一致 ＝ その変数が学習に届いていない。"""
    ca, cb = _exec_curve(a), _exec_curve(b)
    n = min(len(ca), len(cb))
    return n >= n_min and ca[:n] == cb[:n], n


def _worker_seeds(r):
    """⛔ Bug 76: ワーカーの乱数の種。起動行には出ない変数で、直す前の seed 1（2〜5）と直した後（1001〜1004）が違う。
    stdout の「ワーカーの乱数の種 [...]」の行（直した後の run）か、無ければ直す前の式 seed + 番号 + 1 から。→ (種の列, 出どころ)"""
    out = run_dir(r) / 'stdout.log'
    if out.exists():
        m = re.search(r'ワーカーの乱数の種 \[([0-9, ]+)\]', out.read_text(encoding='utf-8', errors='ignore'))
        if m:
            return [int(x) for x in m.group(1).split(',')], 'stdout'
    o = _overrides(r) or {}
    try:
        seed, n = int(float(o.get('seed', 0))), int(float(o.get('num_threads', 4)))
    except (TypeError, ValueError):
        return None, '起動行から読めない'
    return [seed + i + 1 for i in range(n)], '直す前の式'


# ⭐ 2026-10-29（系譜 9-318）: seed の接尾辞。旧は `_s2` しか読まず、`_s2_ws`（Bug 76 の取り直し）・`_s3`・`_s4` の run は
#   「比べる相手が無い」になっていた。長いものから当てる。
SEED_SUFFIXES = ('_s2_ws', '_s2', '_s3', '_s4')


def _split_seed(r):
    for s in SEED_SUFFIXES:
        if r.endswith(s):
            return r[:-len(s)], s
    return r, ''


def _pick_partner(r, o, s2):
    """比べる相手の run 名。seed 1 は `_s2_ws`（新しい種）と `_s2`（旧い種）のどちらもありうるので、
    ワーカーの乱数の種が r と一致する方を選ぶ（Bug 76）。一致が無ければ在る方を返し、種の違いは呼び手が ⛔ にする。"""
    cands = [o + '_s2_ws', o + '_s2'] if s2 in ('_s2', '_s2_ws') else [o + s2]
    have = [c for c in cands if (run_dir(c) / 'log').exists()]
    if not have:
        return None
    wr = _worker_seeds(r)[0]
    for c in have:
        if wr is not None and _worker_seeds(c)[0] == wr:
            return c
    if s2 == '_s2' and (run_dir(r + '_ws') / 'log').exists():
        return None     # 旧い種の run で、`_ws` で取り直してある。組の判定は取り直しの側で行う
    return have[0]


def ck_pair(r):
    base, s2 = _split_seed(r)
    msgs, bad, n = [], False, 0
    if s2 and (run_dir(base) / 'log').exists():          # seed の対は seed 以外同じのはず
        d = diff_runs(base, r, set())
        if d:
            bad = True
            msgs.append(f'seed0 と: {"; ".join(d)}')
    for name, runs, allowed in COMPARISONS:
        if base not in runs:
            continue
        for o in runs:
            p = _pick_partner(r, o, s2) if o != base else None
            if p is None:
                continue
            d = diff_runs(r, p, allowed)
            n += 1
            if d:
                bad = True
                msgs.append(f'{name} の {p} と: {"; ".join(d)}')
            (wa, sa), (wb, sb) = _worker_seeds(r), _worker_seeds(p)
            if wa is not None and wb is not None and wa != wb:
                bad = True
                msgs.append(f'{name} の {p} とワーカーの乱数の種が違う（{wa}〔{sa}〕対 {wb}〔{sb}〕。起動行には出ない、Bug 76）')
            same, m = same_curve(r, p)
            if same:
                bad = True
                msgs.append(f'⛔⛔ {name} の {p} と exec_R_eps が {m} epoch すべて一致（比べる変数が学習に届いていない、Bug 74）')
    if bad:
        return False, '⛔ 比べる相手との比較が成り立たない（起動行の違い Bug 59・曲線の一致 Bug 74）: ' + ' ／ '.join(msgs)
    return True, (f'比べる相手 {n} 本と、比べる変数以外は同じ' if n else '比べる相手が無い・まだ無い（COMPARISONS に無い組は見ない）')


def ck_invariants(r):
    """⭐ 12. 物理的にありえない値（`check_invariants.py`。報酬の桁・制御入力・触れる前／置いた瞬間・床・壁）。"""
    from check_invariants import run as inv
    res = inv(r)
    bad = [f'{n}: {m}' for n, ok, m in res if ok is False]
    warn = [f'{n}: {m}' for n, ok, m in res if ok is None]
    if bad:
        return False, ' ／ '.join(bad)
    if warn:
        return None, ' ／ '.join(warn)
    return True, f'{len(res)} 項目とも成り立つ'


def _inv_item(r, name):
    """不変条件の 1 項目だけの判定（--reproduce 用）"""
    from check_invariants import run as inv
    return {n: ok for n, ok, _ in inv(r)}[name]


def ck_effective(r):
    """⭐ 13. 起動行（無ければ yml）の robot_param_scale と、学習に効いた値が同じか（Bug 74・Bug 75）。"""
    o = _raw_overrides(r)
    if o is None:
        return None, '⚠️ 起動行の記録（.hydra）が無い'
    rec = o.get('robot_param_scale', _yml_defaults(o.get('cfg', '')).get('robot_param_scale', 0.1))
    eff, src = _effective_scale(r, o)
    if _norm(rec) != _norm(eff):
        return False, f'⛔ 指定は {rec}、効いた値は {eff}（{src}）。起動行が学習に届いていない（Bug 74）'
    return True, f'robot_param_scale {eff}（{src}）'


CHECKS = [
    ('完走', ck_done), ('再生', ck_trace), ('⭐⭐ 目視', ck_seen), ('⭐ 達成', ck_achieved),
          ('版', ck_version), ('事前登録', ck_prereg),
          ('⭐⭐ exec 到達', ck_entered_exec), ('⭐ 話の長さ', ck_ep_len),
          ('⭐ 再生の環境', ck_replay_env), ('⭐ 離れた組', ck_far_pen), ('⭐ 折り返し', ck_fold), ('⭐ 台座', ck_base),
          ('⭐ 比べる相手', ck_pair), ('⭐ 不変条件', ck_invariants), ('⭐ 効いた値', ck_effective)]


def reproduce():
    """既知の失敗を拾えるか（拾えない検査の ✅ は根拠にならない）。"""
    cases = [
        ('凍結が効かなかった R1（Bug 74）を ⛔', ck_effective('tripo_pjp_mid_frozen_phys')[0] is False),
        ('凍結しない mid は ✅', ck_effective('tripo_pjp_mid_phys')[0] is True),
        # ⛔ Bug 75: yml が 1 の cfg で「0.1 を明示」と「指定なし」を同じと見ていた
        ('明示の 0.1 と指定なし（yml 1）を違うと見る',
         _resolve({'cfg': 'pusher_gearonly_real', 'robot_param_scale': '0.1'})['robot_param_scale']
         != _resolve({'cfg': 'pusher_gearonly_real'})['robot_param_scale']),
        ('到達の長腕 seed1 の手首の折り返し（9-287）を ⚠️', ck_fold('tripo_pj_long_phys_s2')[0] is None),
        ('折り返さない中間は ✅', ck_fold('tripo_pj_mid_phys')[0] is True),
        # ⛔ Bug 76: 種を直した後の seed 1 と直す前の seed 1 は、起動行が 1 変数違いでもワーカーの種が違う
        ('R1 の凍結 seed1（新しい種）と凍結しない mid seed1（古い種）の種の違いを拾う',
         _worker_seeds('tripo_pjp_mid_frozen_phys_fx_s2')[0] != _worker_seeds('tripo_pjp_mid_phys_s2')[0]),
        ('seed0 どうしは種が同じ（直す前後で 1〜4）',
         _worker_seeds('tripo_pjp_mid_frozen_phys_fx')[0] == _worker_seeds('tripo_pjp_mid_phys')[0] == [1, 2, 3, 4]),
        # ⭐ 9-288: 割合は小さいが深い床下（ホッケー seed0 の開始の姿勢、先端 66 mm）
        ('床の深く短い沈み込み（9-288）を ⛔', ck_invariants('hockey_bank9_phys_g10_wfix')[0] is False),
        ('押しの中間は不変条件 ✅', ck_invariants('tripo_pjp_mid_phys')[0] is True),
        # ⭐ 壁の判定に高さを足した（10-22）: 壁の上空を通るのは壁に入っていない。浮いた壁の下へ入るのは入っている（=3d が箱を床まで伸ばすのはこれを止めるため、Bug 71 の対処）
        ('ホッケー blk3d の腕は壁の上空（z 0.31 以上）を通るだけ → 壁は ✅', _inv_item('hockey_bank9_phys_g10_blk3d', '壁') is True),
        ('ホッケー wfix の腕は浮いた壁の下を通る（|y| 0.89）→ 壁は ⛔', _inv_item('hockey_bank9_phys_g10_wfix', '壁') is False),
        # ⭐ 話の途中の「腕から離れて加速」（10-22、9-283 ③ の残り）: Bug 70 の跳ね返り（g10 の話 3、+3.05 → −5.08 m/s）は ⛔、
        #   ふつうの跳ね返り（blk3d の話 2・5、比 0.73。衝突の step で速さが一度落ちて戻る）は ✅
        ('Bug 70 のエネルギーが増える跳ね返り（g10 の話 3）を ⛔', _inv_item('hockey_bank9_phys_g10', '触れる前') is False),
        ('ふつうの跳ね返り（blk3d の話 2・5）は ✅', _inv_item('hockey_bank9_phys_g10_blk3d', '触れる前') is True),
        # ⭐ 12-08（Bug 129）: 触れた後の弾き飛び。長腕 seed 2 の話 3（47 m/s、腕 7.4 m/s）と E1 の先端重 seed 1（10.9 m/s）は ⛔、
        #   箱が 5〜6 m/s で 8 m 滑る縦型の押しと、ばねで箱が加速するばねの箱は ✅
        ('Bug 129 の跳び（tripo_pjp_long_phys_s3_vp_nxagv）を ⛔', _inv_item('tripo_pjp_long_phys_s3_vp_nxagv', '跳び') is False),
        ('E1 の先端重 seed 1 の跳び（10.9 m/s）を ⛔', _inv_item('tripo_pjdp_dist_phys_bx_y30_s2', '跳び') is False),
        ('縦型の押し（箱 5.6 m/s）は跳び ✅', _inv_item('e2e_a1v_pusher_phys_s2_ws_vp_agv', '跳び') is True),
        ('ばねの箱（腕から離れて加速）は跳び ✅', _inv_item('e2e_a1v_spring900_s2_ws_cw1', '跳び') is True),
        # ⭐ 10-23（9-283 ③ の E）: ⚠️ だけの run を ✅ にしない。実在の物理の完走 run で当たっていたのは dist の門の取り直し seed0 の 1 本（報酬の桁）
        ('⚠️ だけなら最後の行は ✅ にならない', _verdict(0, 1).startswith('⚠️') and _verdict(0, 0).startswith('✅')),
        ('⚠️ だけの run（tripo_pjd_dist_phys_cg の報酬の桁）を ✅ にしない',
         _tally('tripo_pjd_dist_phys_cg')[:2] == (0, 1)),
        # ⭐ 10-23: 変数で組み立てた run 名（`$X`）と接尾辞（`$1_ws`）も事前登録として拾う。無い名前は拾わない
        ('変数で名前を組むキューの run（R1 の `_fx_s2`）の事前登録を拾う', ck_prereg('tripo_pjp_mid_frozen_phys_fx_s2')[0] is True),
        ('接尾辞を足すキューの run（`tripo_pjp_long_phys_s2_ws`）の事前登録を拾う', ck_prereg('tripo_pjp_long_phys_s2_ws')[0] is True),
        ('どのキューにも無い名前は拾わない', ck_prereg('tripo_pjp_mid_frozen_phys_zz_s9')[0] is False),
        # ⛔ 12-11: `RUN:CFG:SEED:SCALE` の PLAN で起動した run（読み 70）を拾う。元の run（PLAN に無く、ログの launched にも無い）は拾わない
        ('`RUN:CFG:…` の PLAN で起動した run（読み 70 の `_p10_…_s2_vp_nx`）の事前登録を拾う', ck_prereg('e2e_a1v_reach_p10_fl_z08_lt_s2_vp_nx')[0] is True),
        # ⛔ Bug 99（11-07）: 途中の変数（`tripo_${1}_phys_s2`）はキューに書いてある値にだけ一致させる
        ('queue_phys.sh の `tripo_${1}_phys_s2` は書いてある値（pjp_long）を拾う',
         _queue_launches((ROOT / 'scripts/queue_phys.sh').read_text(encoding='utf-8'), 'tripo_pjp_long_phys_s2')),
        ('queue_phys.sh は書いていない値（pjr236p）を拾わない',
         not _queue_launches((ROOT / 'scripts/queue_phys.sh').read_text(encoding='utf-8'), 'tripo_pjr236p_phys_s2')),
        # ⭐ Bug 82（10-27）: 柱に食い込んで NaN で切れる D-5 は ⛔、柱なしの到達は ✅
        ('話が NaN で切れて短くなった D-5（Bug 82）を ⛔', ck_ep_len('e2e_a1v_obspen_reach_phys')[0] is False),
        ('柱なしの到達は話の長さ ✅', ck_ep_len('e2e_a1v_reach_phys')[0] is True),
        # ⭐ Bug 104（11-13）: 丸めない値で見る。9-211 の execution へ入らない run は ⛔、行動がごく小さいだけの run は ✅
        ('execution へ入らない hockey_bank7（9-211、21 epoch すべて 0）を ⛔', ck_entered_exec('_aborted_hockey_bank7_slowblock')[0] is False),
        ('制御コスト 0.001 で 2 桁では 0.00 の hockey_bank5_s2 は ✅', ck_entered_exec('hockey_bank5_s2')[0] is True),
        ('制御コスト 0 で報酬が本当に 0 の epoch が続くホッケー（hockey_bank9）は ✅', ck_entered_exec('hockey_bank9')[0] is True),
        ('行動がごく小さく 2 桁では 0.00 の ra15_tp_rate_beta_ext400 は ✅', ck_entered_exec('ra15_tp_rate_beta_ext400')[0] is True),
        ('R1 の旧い組は効いた値が同じ（=比べる変数が無い）',
         _overrides('tripo_pjp_mid_frozen_phys')['robot_param_scale'] == _overrides('tripo_pjp_mid_phys')['robot_param_scale']),
    ]
    for name, ok in cases:
        print(f'  {"✅" if ok else "⛔"} {name}')
    return 0 if all(ok for _, ok in cases) else 1


def _verdict(ng, warn):
    # ⭐ 10-23（系譜 9-283 ③ の E、ユーザー判断）: ⚠️（測れない・記録が無い・要確認）を合格に数えない。
    #   以前は ⛔ の数だけを見ていたので、⚠️ がいくつあっても「✅ 結論を書いてよい」になった（Bug 72 と同じ「持っていない量を 0 と読む」型）
    if ng:
        return '⛔ 結論を書く前に上を直すこと'
    if warn:
        return f'⚠️ 結論の前に ⚠️ の {warn} 件を人が確かめること（測れない・記録が無いは合格ではない）'
    return '✅ 結論を書いてよい'


def _run_check(fn, r):
    # 検査が例外で落ちたら ⚠️（測れていない）。以前は --all が古い軌跡（ep_bone が無い hockey_bank7）で止まり、後ろの run を 1 本も見なかった
    try:
        return tuple(fn(r))
    except Exception as ex:
        return None, f'⚠️ 検査が例外で落ちた（{type(ex).__name__}: {str(ex)[:80]}）'


def _tally(r):
    rows = [(name,) + _run_check(fn, r) for name, fn in CHECKS]
    return (sum(ok is False for _, ok, _ in rows), sum(ok is None for _, ok, _ in rows), rows)


def audit(r):
    print(f'\n=== {r}')
    ng, warn, rows = _tally(r)
    for name, ok, msg in rows:
        mark = '✅' if ok else ('⚠️' if ok is None else '⛔')
        print(f'  {mark} {name:<8} {msg}')
    print(f'  → {_verdict(ng, warn)}')
    return ng, warn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='*')
    ap.add_argument('--all', action='store_true', help='完走した run 全部')
    ap.add_argument('--pair', nargs=2, metavar=('A', 'B'), help='2 本の起動行を比べる（xml_name・cfg 以外の差）')
    ap.add_argument('--reproduce', action='store_true', help='既知の失敗（Bug 74・75・76、⚠️ を合格に数えない ほか）を拾えるかを確かめる')
    a = ap.parse_args()
    if a.reproduce:
        return reproduce()
    if a.pair:
        d = diff_runs(a.pair[0], a.pair[1], {'xml_name', 'cfg'})
        print('\n'.join(d) if d else ('起動行が読めない' if d is None else '✅ xml_name・cfg 以外は同じ'))
        return 1 if d else 0
    runs = a.runs
    if a.all:
        runs = sorted(d.name for d in (ROOT / 'single_run').iterdir()
                      if d.is_dir() and (d / 'log' / 'log_train.txt').exists()
                      and 'training done!' in (d / 'log' / 'log_train.txt').read_text(
                          encoding='utf-8', errors='ignore'))
    if not runs:
        ap.error('run 名か --all を指定してください')
    res = [audit(r) for r in runs]
    print(f'\n合計 {sum(n for n, _ in res)} 件の要対応・⚠️ {sum(w for _, w in res)} 件の要確認')
    return 0


if __name__ == '__main__':
    sys.exit(main())
