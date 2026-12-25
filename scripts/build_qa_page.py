#!/usr/bin/env python3
"""想定問答.md から、読むためのページ 想定問答.html を作る（2026-11-25、12-25 に 50 問の構成へ合わせた）。

md が正（③ 派生）。ページは md の写しなので、md を直したらこれを回し直し、
Artifact に公開し直す（公開先は想定問答.md の冒頭）。

取り出すもの:
- 「## 目次」: 話題（「### ① …」）と、その下の「- ⭐ Q111「…」」の行。⭐ は最優先の印
- 各問い（「### Q111. 「…」」）: 直下の「> 🗣️ **30 秒**:」の行、「言ってはいけない」を含む段落、全文
- 「まとめた・消した問い」の表: 古い番号の行き先。ページには出さず、--check で行き先が実在するかだけ見る

使い方:
    python3 scripts/build_qa_page.py            # 想定問答.html を書く
    python3 scripts/build_qa_page.py --check    # 書かずに件数と食い違いだけ出す（食い違いがあれば終了コード 1）
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'docs', '研究応用', '執筆', '想定問答.md')
OUT = os.path.join(ROOT, 'docs', '研究応用', '執筆', '想定問答.html')

HEAD_RE = re.compile(r'^(#{2,3}) (Q\d+b?)[.:：]\s*(.*)$')


def strip_links(md):
    """ページの外では相対リンクが切れるので、文字だけ残す（http は残す）。"""
    return re.sub(r'\[([^\]]+)\]\((?!https?://)[^)]*\)', r'\1', md)


def split_questions(text):
    """「### Q番号. 「…」」から次の見出し（## か ###）までを 1 問として取る。"""
    qs, cur = [], None
    for ln in text.split('\n'):
        m = HEAD_RE.match(ln)
        if m:
            cur = {'id': m.group(2), 'title': m.group(3).strip(), 'lines': []}
            qs.append(cur)
        elif re.match(r'^#{1,3} ', ln):
            cur = None
        elif cur is not None:
            cur['lines'].append(ln)
    return qs


def lay_question(title):
    m = re.search(r'「(.+)」', title)
    return m.group(1) if m else title


def short_answer(lines):
    for ln in lines[:6]:
        m = re.match(r'^> 🗣️ \*\*30 秒\*\*: ?(.*)$', ln)
        if m:
            return m.group(1).strip()
    return ''


def taboo(lines):
    out = []
    paras, buf = [], []
    for ln in lines:
        if ln.strip() == '':
            if buf:
                paras.append('\n'.join(buf))
                buf = []
        else:
            buf.append(ln)
    if buf:
        paras.append('\n'.join(buf))
    for p in paras:
        if '言ってはいけない' in p or 'やってはいけない' in p or re.search(r'^\s*- ❌', p, re.M):
            out.append(p)
    return '\n\n'.join(out)


INDEX_LINE = re.compile(r'^- (⭐ )?(Q\d+)「(.+)」$')


def section(text, head):
    start = text.find('\n' + head)
    if start < 0:
        raise SystemExit(f'想定問答.md に「{head}」の節が無い')
    end = text.find('\n---', start)
    return text[start:end if end > 0 else len(text)]


def parse_index(text):
    """目次から [{id, topic, star, lay}] を並び順のまま取る。"""
    topic, rows, bad = '', [], []
    for ln in section(text, '## 目次').split('\n'):
        if ln.startswith('### '):
            topic = ln[4:].strip()
        elif ln.startswith('- '):
            m = INDEX_LINE.match(ln)
            if m:
                rows.append({'id': m.group(2), 'topic': topic, 'star': bool(m.group(1)), 'lay': m.group(3)})
            else:
                bad.append(ln)
    return rows, bad


def parse_retired(text):
    """「まとめた・消した問い」の表から、古い番号と、行き先に書いた番号を取る。"""
    old, dest = [], []
    for ln in section(text, '## 🗑️ まとめた・消した問い').split('\n'):
        if not ln.startswith('| Q'):
            continue
        cells = [c.strip() for c in ln.strip().strip('|').split('|')]
        # 「Q14（縦型のシード数）」のように括弧の付く番号は、同じ番号の片方だけをまとめたもの
        old += re.findall(r'Q\d+b?(?![\db（])', cells[0])
        dest += re.findall(r'Q\d+b?', cells[-1])
    return old, dest


def build(check=False):
    text = open(SRC, encoding='utf-8').read()
    qs = split_questions(text)
    index, bad_lines = parse_index(text)
    old, dest = parse_retired(text)
    ids = [q['id'] for q in qs]
    index_ids = [r['id'] for r in index]
    byid = {q['id']: q for q in qs}
    items = []
    for r in index:
        q = byid.get(r['id'])
        if not q:
            continue
        body = '\n'.join(q['lines']).strip()
        body = re.sub(r'^> 🗣️ \*\*30 秒\*\*:.*\n?', '', body, flags=re.M).strip()
        items.append({'id': r['id'], 'topic': r['topic'], 'star': r['star'], 'lay': r['lay'],
                      'short': short_answer(q['lines']), 'taboo': strip_links(taboo(q['lines'])),
                      'full': strip_links(body)})
    problems = {
        '目次に無い問い': [i for i in ids if i not in index_ids],
        '本文に無い問い': [i for i in index_ids if i not in ids],
        '重複した番号': sorted({i for i in ids + index_ids if ids.count(i) > 1 or index_ids.count(i) > 1}),
        '目次と本文で並びが違う': [] if ids == index_ids else ['並び'],
        '目次と見出しの文が違う': [r['id'] for r in index if r['id'] in byid and lay_question(byid[r['id']]['title']) != r['lay']],
        '読めない目次の行': bad_lines,
        '30 秒の答えが無い': [q['id'] for q in qs if not short_answer(q['lines'])],
        '行き先が実在しない': sorted({i for i in dest if i not in ids}),
        '古い番号がまだ本文にある': [i for i in old if i in ids],
    }
    # 本文の中で、まとめた・消した番号を指していないか
    bodies = '\n'.join('\n'.join(q['lines']) for q in qs)
    problems['本文が古い番号を指す'] = sorted({i for i in re.findall(r'Q\d+b?', bodies) if i not in ids})
    problems = {k: v for k, v in problems.items() if v}
    print(json.dumps({'questions': len(items), 'starred': sum(i['star'] for i in items),
                      'topics': len({i['topic'] for i in items}), 'retired': len(old), 'problems': problems},
                     ensure_ascii=False))
    if check:
        sys.exit(1 if problems else 0)
    tpl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qa_page_template.html')
    tpl = open(tpl_path, encoding='utf-8').read()
    html = tpl.replace('/*__DATA__*/[]', json.dumps(items, ensure_ascii=False).replace('</', '<\\/'))
    open(OUT, 'w', encoding='utf-8').write(html)
    print(f'[write] {OUT} ({len(html)} bytes)')


if __name__ == '__main__':
    build(check='--check' in sys.argv)
