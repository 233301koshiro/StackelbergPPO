#!/usr/bin/env python3
"""「まだ埋まっていない穴」の印が、**埋めた後も残っていないか**を出す。

⛔⛔ なぜ要るか（2026-10-02）: `工程別_検証状況.md` が 2026-09-12 で止まり、
**M1 の再現性と M2 の seed 固定が「❌ 🔧 未測」のまま 3 週間残っていた。**
⭐ 実際は 9-115・9-191・9-194・9-195 で塞がっていた。
⛔⛔ **放置すると、自分の弱点を過大に申告することになる**（審査前に致命的）。

⚠️⚠️ **`check_stale_claims.py` は検出できない。**数値の矛盾ではなく
「埋まった穴が未測のまま書いてある」型だから。

⭐ **この検査は判断しない。**⭐ **「いま未着手と書いてある項目」を全部並べるだけ。**
⭐ **人が「それは本当にまだ穴か」を見る。**

    python3 scripts/check_open_gaps.py
    python3 scripts/check_open_gaps.py --days 14   # 14 日以上更新の無いものだけ
    python3 scripts/check_open_gaps.py --status    # ⭐ ④層の「⏳ / 🔄 / 稼働中 …」の行を並べる（2026-10-09）

⭐⭐ `--status`（2026-10-09 追加）: 状態を書くファイル（④層）で「⏳ / 🔄 / 稼働中 / 走行中 / 待ち / 未着手」の行を並べる。
⛔ 10-09 の棚卸しは機械判定が全部通ったのに、**状態の行が 12 日〜5 週間止まっていた**（引き継ぎの表が 09-27・
  進捗の現在地サマリーが 09-02・反発係数 B-5 は 10-02 に解決済みなのに ⛔ のまま）。run 名の無い行は
  `check_docs_consistency.py` の【A】に掛からない。⭐ **この一覧も判断しない。人が 1 行ずつ「本当にまだか」を見る。**
  「旧」の見出し・「ここから下は〜の記録」の注より下は過去の記録として数えない。
"""
import argparse
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / 'docs'

# 「まだ埋まっていない」を表す印。⚠️ この repo で実際に使われている語に限る
MARKS = [
    ('❌ 🔧', '未着手・未測定（着手すれば埋まる）'),
    ('❌ 🔧', None),
    ('⏳ 未確認', '未確認'),
    ('⏳ **未確認**', '未確認'),
    ('❌ 未測', '未測'),
    ('🔧 未測', '未測'),
]


# ⚠️ 印を含むが「穴」ではない行。⭐ 凡例・この検査自身の説明・過去の失敗の記述
SKIP = [
    '**やる。** 未着手・未測定で、着手すれば埋まる',   # 凡例
    'のまま残っていた',                                 # 過去の失敗の記述
    '未測」のまま',
]

# ⭐ 2026-11-01: 消し線（~~…~~）と「…」の中の印は数えない。前者は消し込んだ過去の記述（台帳は消さずに残す）、
#   後者は印について述べた記録（棚卸しの記録.md の表〔12-25 までは目次.md〕）で、どちらも穴ではない。行ごと外すと同じ行の本物の穴を
#   見落とすので、その部分だけを取り除いてから印を探す（系譜 9-276 の行と目次の記録が L-2b の決定後も残っていた）
MENTION = re.compile(r'~~.*?~~|「[^」]*」')


def has_mark(pat, line):
    return bool(pat.search(MENTION.sub('', line))) and not any(x in line for x in SKIP)


def self_check() -> int:
    """⭐ **本物の穴を見落とさないか**を既知の文字列で確かめる（§5-2 ⑤-3）。"""
    pat = re.compile('|'.join(re.escape(m) for m, _ in MARKS))
    cases = [
        ('| seed 固定での再現性 | ❌ 🔧 未測 | — |', True,  '本物の穴'),
        ('| 関節数 3 以外 | ❌ 🚧 やらないと決めた | — |', False, 'やらないと決めた限界'),
        ('| 禁止物 | ⏳ 未確認 |', True,  '未確認'),
        ('| ❌ 🔧 | **やる。** 未着手・未測定で、着手すれば埋まる |', False, '凡例'),
        ('| 長さ | ✅ 済 |', False, '埋まっている'),
        ('~~⏳ 未確認: 電圧~~ → ✅ 決めた', False, '消し線の中は過去の記述'),
        ('| 系譜 9-276 の「⏳ 未確認」 | 消し込み |', False, '「」で引いた印は記録'),
        ('~~⏳ 未確認: 電圧~~ → ✅ 決めた。慣性は ⏳ 未確認', True, '消し線の外に本物の穴'),
    ]
    bad = 0
    for line, want, why in cases:
        got = has_mark(pat, line)
        ok = (got == want)
        print(f'  {"✅" if ok else "⛔"} {why:22s} 期待 {want} / 実際 {got}')
        bad += (not ok)
    # --status: 過去の記録より下を数えないこと
    t = '| D-1 | ⏳ 待ち |\n## やること（旧）\n| B-5 | ⏳ 古い |\n'
    got = [l for _, l in status_rows(t)]
    ok = got == ['| D-1 | ⏳ 待ち |']
    print(f'  {"✅" if ok else "⛔"} --status は「旧」より下を数えない  実際 {got}')
    bad += (not ok)
    print(f'✅ 自己検査 {len(cases) + 1} 項目一致' if not bad else f'⛔ {bad} 件 失敗')
    return bad


# ⭐ --status で見る④層のファイル（状態を書く場所）。⚠️ 増えたらここに足す
STATUS_FILES = ['進捗.md', '研究応用/引き継ぎ_再起動後.md', '研究応用/方針/研究方針.md',
                '研究応用/設計/ホッケー完遂計画_2026-10-02.md', '研究応用/設計/軸6_部品ライブラリ_2026-10-02.md']
STATUS_PAT = re.compile(r'⏳|🔄|稼働中|走行中|投入待ち|キュー待ち|未着手|作業中')
# ⭐ ここより下は過去の記録（状態語は当時のもの）
HIST_PAT = re.compile(r'^#+ .*旧|ここから下は.*記録')


def status_rows(text: str):
    """④層のファイルから、過去の記録より上にある状態の行を返す。"""
    rows = []
    for i, l in enumerate(text.splitlines(), 1):
        if HIST_PAT.search(l):
            break
        if STATUS_PAT.search(l) and not l.lstrip().startswith(('> ⚠️', '<!--')):
            rows.append((i, l.strip()))
    return rows


def last_commit_days(p: Path):
    try:
        out = subprocess.run(
            ['git', 'log', '-1', '--format=%ct', '--', str(p.relative_to(ROOT))],
            cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        if not out:
            return None
        return (datetime.now(timezone.utc).timestamp() - int(out)) / 86400
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', type=float, default=0.0,
                    help='これより長く更新されていないファイルだけ出す')
    ap.add_argument('--status', action='store_true',
                    help='⭐ ④層（状態を書くファイル）の「⏳ / 🔄 / 稼働中 …」の行を並べる')
    ap.add_argument('--self-check', action='store_true',
                    help='⭐ 本物の穴を見落とさないかを既知の文字列で確かめる')
    args = ap.parse_args()
    if args.self_check:
        return self_check()
    if args.status:
        total = 0
        for rel in STATUS_FILES:
            p = DOCS / rel
            if not p.exists():
                print(f'  ⚠️ {rel} が無い（STATUS_FILES を直す）'); continue
            rows = status_rows(p.read_text(encoding='utf-8', errors='replace'))
            total += len(rows)
            d = last_commit_days(p)
            print(f'  {rel}  （最終更新 {d:.0f} 日前・{len(rows)} 行）' if d is not None else f'  {rel}（{len(rows)} 行）')
            for i, line in rows:
                print(f'      L{i}: {line[:110]}')
        print(f'\n⭐ 状態の行 {total} 行。**1 行ずつ「本当にまだか」を見る**（台帳・single_run と照らす）。')
        return 0

    pat = re.compile('|'.join(re.escape(m) for m, _ in MARKS))
    hits = {}
    for p in sorted(DOCS.rglob('*.md')):
        if 'archive' in p.parts or p.name.startswith('archive_'):
            continue
        text = p.read_text(encoding='utf-8', errors='replace')
        rows = []
        for i, l in enumerate(text.splitlines(), 1):
            if not has_mark(pat, l):
                continue
            if any(x in l for x in SKIP):
                continue
            rows.append((i, l.strip()))
        if rows:
            hits[p] = rows

    if not hits:
        print('✅ 「未着手・未測」の印は 1 件も無い')
        return 0

    total = sum(len(v) for v in hits.values())
    print(f'⭐ 「まだ埋まっていない」と書いてある箇所: {total} 件 / {len(hits)} ファイル\n')
    print('⚠️ **これは違反の一覧ではない。**⭐ **埋まったのに印が残っていないかを人が見る表である。**\n')

    shown = 0
    for p, rows in sorted(hits.items(), key=lambda kv: -len(kv[1])):
        d = last_commit_days(p)
        if args.days and (d is None or d < args.days):
            continue
        age = f'{d:.0f} 日前' if d is not None else '不明'
        print(f'  {p.relative_to(ROOT)}  （最終更新 {age}・{len(rows)} 件）')
        for i, line in rows[:4]:
            print(f'      L{i}: {line[:92]}')
        if len(rows) > 4:
            print(f'      … 他 {len(rows) - 4} 件')
        print()
        shown += 1

    if args.days and shown == 0:
        print(f'  ✅ {args.days:.0f} 日以上更新の無いものは無い')
    print('⭐ 埋まった穴は、**埋めた日に印を消す**（CLAUDE.md §4-2 のトリガー表）。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
