"""発表を聞き手の目で点検するための下ごしらえ（2026-12-01、セカンドオピニオン.md の F）。

デッキの JSON（Google Slides コネクタの read_presentation の出力）から、
  ① 聞こえる原稿.md   … 発表で実際に読み上げる文だけ（聞き手役のモデル＝チャット A に渡す）
  ② 耳だけの情報.md   … 原稿で言うのに、その枚の画面の字に無い数値・用語（Claude と著者が見る。A・B には渡さない）
  ③ 依頼文_A.txt・依頼文_B.txt … セカンドオピニオン.md の F の依頼文を抜き出し、[N] を本編の枚数で埋めたもの（正本は md）
を書き出す。

    python3 scripts/listener_check.py <deck.json> <出力フォルダ> [--drop K] [--seed S] [--time long|short] [--last N]

deck.json の取り方（Claude がコネクタで読む。field mask）:
    revisionId, slides(objectId,pageElements(objectId,shape.text.textElements.textRun.content,
      elementGroup.children(shape.text.textElements.textRun.content,elementGroup.children(shape.text.textElements.textRun.content)),
      table.tableRows.tableCells.text.textElements.textRun.content),
      slideProperties.notesPage(notesProperties,pageElements(objectId,shape.text.textElements.textRun.content)))

ノートの読み方はセカンドオピニオン.md の D と同じ: 「ーーー」より下は作成中のメモ、「（質疑用）」「（補足）」「（読まない）」で
始まる段落は読み上げない。「（時間が無いとき）」「（時間があるとき）」は --time で片方を選ぶ（既定 long）。末尾の (数字) は秒の見込み。

--drop K: 本編の 2 枚目〜最後の 1 つ前から K 枚を乱数で選び、原稿を「（この枚は聞き逃した）」にする（よそ見。--seed で固定）。
--last N: 本編の最後の枚（1 始まり）。既定は画面の字が「まとめ」だけの要素を持つ最初の枚。
⚠️ 用語は片仮名・英字・「」の語だけを拾う（漢字の語は拾わない）。画像の中の字（図の軸・凡例）は JSON に無いので、② は画像の中の字を「画面に無い」と数える。② は候補であって判定ではない。
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

PROMPT_MD = Path(__file__).resolve().parent.parent / 'docs/リポジトリ説明/05_レビューと監査/セカンドオピニオン.md'
SKIP_HEADS = ('（質疑用', '（補足', '（読まない', '(質疑用', '(補足', '(読まない')
SEC = re.compile(r'\s*[\(（](\d+)[\)）]\s*$')


def runs(text_obj):
    return ''.join(te.get('textRun', {}).get('content', '') for te in (text_obj or {}).get('textElements', []))


def element_texts(el):
    if 'shape' in el:
        yield runs(el['shape'].get('text'))
    for ch in el.get('elementGroup', {}).get('children', []):
        yield from element_texts(ch)
    for row in el.get('table', {}).get('tableRows', []):
        for cell in row.get('tableCells', []):
            yield runs(cell.get('text'))


def screen_text(slide):
    return [t.strip() for el in slide.get('pageElements', []) for t in element_texts(el) if t.strip()]


def notes_text(slide):
    np_ = slide.get('slideProperties', {}).get('notesPage', {})
    sid = np_.get('notesProperties', {}).get('speakerNotesObjectId')
    for el in np_.get('pageElements', []):
        if el.get('objectId') == sid:
            return runs(el.get('shape', {}).get('text'))
    return ''


def spoken(notes, time_mode):
    """読み上げる段落だけを返す（秒の印は外し、秒は別に返す）。"""
    body = re.split(r'\n\s*ー{3,}', notes)[0]
    out, sec = [], 0
    for para in [p.strip() for p in body.replace('\u000b', '\n').split('\n')]:
        if not para or para.startswith(SKIP_HEADS):
            continue
        if para.startswith(('（時間が無いとき）', '（時間があるとき）')):
            want = '（時間が無いとき）' if time_mode == 'short' else '（時間があるとき）'
            if not para.startswith(want):
                continue
            para = para[len(want):]
        m = SEC.search(para)
        if m:
            sec += int(m.group(1))
            para = para[:m.start()]
        out.append(para)
    return out, sec


def norm(s):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', s))


NUM = re.compile(r'[−\-]?\d+(?:\.\d+)?\s*(?:%|mm|cm|kg|N·m|N\s*·\s*m|°|m/s|m|g|倍|秒|シード|通り|枚|件|試行|話|個|層|関節|段階|回)?')
TERM = re.compile(r'[ァ-ヴー・]{3,}|[A-Za-z][A-Za-z0-9\-]+[A-Za-z0-9]|「[^」]{2,20}」')


def ear_only(sp, screen, seen_before):
    scr = norm(' '.join(screen))
    nums, terms, keys = [], [], set()
    for s in sp:
        for m in NUM.finditer(s):
            t = m.group(0).strip()
            if re.fullmatch(r'[12]', t) or norm(t) in scr:   # 「1 つ目」「2 つ」の類は数えない
                continue
            if t not in nums and not any(n.startswith(t + ' ') for n in nums):
                nums.append(t)
        for m in TERM.finditer(s):
            t = m.group(0)
            key = norm(t.strip('「」'))
            if key in scr or key in keys:
                continue
            keys.add(key)
            terms.append(t + (f'（{seen_before[key]} 枚目の画面に出た）' if key in seen_before else ''))
    return nums, terms


def prompts(last):
    """セカンドオピニオン.md の F から依頼文 A・B のコードブロックを抜き出す。"""
    md = PROMPT_MD.read_text(encoding='utf-8')
    sec = md[md.index('### F.'):]
    got = {}
    for key in ('A', 'B'):
        i = sec.index(f'**依頼文 {key}')
        body = re.search(r'```\n(.*?)```', sec[i:], re.S).group(1)
        got[key] = body.replace('[N]', str(last))
    return got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('deck'); ap.add_argument('out')
    ap.add_argument('--drop', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--time', choices=['long', 'short'], default='long')
    ap.add_argument('--last', type=int)
    a = ap.parse_args()
    d = json.load(open(a.deck, encoding='utf-8'))
    c = d.get('content', d)
    slides = c['slides']
    last = a.last
    if last is None:
        last = next((i + 1 for i, s in enumerate(slides) if 'まとめ' in screen_text(s)), len(slides))
    main_slides = slides[:last]
    rng = random.Random(a.seed)
    cand = list(range(2, last))                     # 1 枚目（題）と最後（まとめ）はよそ見しない
    drop = sorted(rng.sample(cand, min(a.drop, len(cand)))) if a.drop else []

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    heard = [f'# 聞こえる原稿（本編 1〜{last} 枚、それより後ろは付録で映さない）\n',
             f'発表で読み上げる文だけ。1 枚ずつ、1 度だけ耳で聞く。原稿が「（この枚は聞き逃した）」の枚は、画面だけを見た。\n']
    ear = [f'# 耳だけの情報（デッキ revision {c.get("revisionId")}、本編 1〜{last} 枚、--time {a.time}）\n',
           '原稿で言うのに、その枚の画面の字（テキストボックス・表・図形）に無い数値と用語。⚠️ 画像の中の字は数えていない'
           '（図の軸・凡例にある値もここに出る）。候補であって判定ではない。A・B には渡さない。\n',
           f'よそ見（--drop {a.drop} --seed {a.seed}）: ' + ('・'.join(f'{i} 枚目' for i in drop) if drop else 'なし') + '\n']
    seen, total = {}, 0
    for i, s in enumerate(main_slides, 1):
        scr = screen_text(s)
        sp, sec = spoken(notes_text(s), a.time)
        total += sec
        heard.append(f'\n## {i} 枚目\n\n' + ('（この枚は聞き逃した）' if i in drop else ('\n'.join(sp) or '（原稿なし）')) + '\n')
        nums, terms = ear_only(sp, scr, seen)
        chars = sum(len(x) for x in sp)
        ear.append(f'\n## {i} 枚目（原稿 {chars} 字・見込み {sec} 秒）\n\n- 数値: ' + ('、'.join(nums) or 'なし')
                   + '\n- 用語: ' + ('、'.join(terms) or 'なし') + '\n')
        for t in scr:
            for m in TERM.finditer(t):
                seen.setdefault(norm(m.group(0).strip('「」')), i)
    ear.insert(3, f'見込みの合計: {total} 秒（{total / 60:.1f} 分）\n')
    (out / '聞こえる原稿.md').write_text(''.join(heard), encoding='utf-8')
    (out / '耳だけの情報.md').write_text(''.join(ear), encoding='utf-8')
    for key, body in prompts(last).items():
        (out / f'依頼文_{key}.txt').write_text(body, encoding='utf-8')
    print(f'本編 {last} 枚・見込み {total} 秒・よそ見 {drop or "なし"}')
    print('書き出した:', *(out / n for n in ('聞こえる原稿.md', '耳だけの情報.md', '依頼文_A.txt', '依頼文_B.txt')))


if __name__ == '__main__':
    sys.exit(main())
