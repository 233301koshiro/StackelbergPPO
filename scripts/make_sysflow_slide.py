#!/usr/bin/env python3
"""**予備審査のスライド用のシステムフロー図（draw.io）**（2026-11-09、ユーザー「システムフローの drawio をスライドに入れない？
出来ればその時のそれぞれの状態を表す画像を各所に散りばめて」）。

システム図.drawio（修論 図 3.1 の元）は工程の説明文が多く、スライドの幅では字が読めない。
そこで同じ流れを、工程名だけの箱と「その工程を通った後の状態」の実物の画像で描き直す。
段の区切りはスライドの「各フロー詳細①〜④」にそろえる。段と箱の名前は論文の語（① 画像整形 ② モデル生成 ③ 適性判定 ④ 診断と修正指針）。
2026-11-20 に話し言葉（② 形にする・③ タスクに向くか調べる・立体にする など）から改めた（ユーザー「たしかに論文に使うにしては話し言葉だね」→ デッキと共用の図ごと直す。予備審査論文の図 1 でもあるため）。
⚠️ システム図_スライド用.drawio にはユーザーが draw.io で直した編集が入っている。字だけ変えるときはこのスクリプトを回さず、drawio の value を直接書き換える（回すと編集が消える）。ここの字は drawio とそろえておく。

    python3 scripts/make_sysflow_slide.py
    # → docs/研究応用/執筆/使えそうな画像データ/システム図_スライド用.drawio（画像を埋め込んだ draw.io。PNG への書き出しは draw.io で行う）
    #   draw.io で「ファイル → エクスポート → PNG」、ズーム 300 %・余白 0 で スライド用/sysflow_slide.png に書き出す
    python3 scripts/make_sysflow_slide.py --crop
    # → スライド用/sysflow_stages1-2.png（① ②）・sysflow_stage2.png（②）。書き出しの解像度に合わせて切る
    # → docs/研究応用/執筆/使えそうな画像データ/スライド用/sysflow_preview.png（同じ配置を matplotlib で描いた確認用。字の幅は draw.io と少し違う）

画像（すべてリポジトリの中。手描き A1 の流れと、到達の短腕 / 1.99 倍の腕）:
  手描き・M1        data/test/A1/sketch/A1_hand.webp・A1_m1.jpeg
  3D・関節で分ける   docs/研究応用/執筆/使えそうな画像データ/過去/slide_flow.png の ③④（make_slide_flow.py が STL から描いたもの）
  長さ・太さ        使えそうな画像データ/修論/pipeline_m4_paper.png の上腕（修論 図 3.4）
  モデル            使えそうな画像データ/修論/pipeline_m5_paper.png の左（修論 図 3.5）
  学習              slide_flow.png の ⑤（phys_pusher.mp4 のコマ）
  棄却・クリア       slide_flow.png の ⑥ の左右（系譜 9-279 の短腕と 1.99 倍）
  指摘              docs/研究応用/執筆/使えそうな画像データ/スライド用/three_layers.png の ②（模式図。make_yobi_figures.py）
"""
import base64
import io
import pathlib
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parent.parent
WRITE = ROOT / 'docs' / '研究応用' / '執筆' / '使えそうな画像データ'   # 2026-11-17 の整理で yobi/ と図をここへ平らに移した
OUT_DRAWIO = WRITE / 'システム図_スライド用.drawio'
OUT_PREVIEW = WRITE / 'スライド用' / 'sysflow_preview.png'   # 2026-11-19 にルートの figures/ と平らな置き方をやめ、用途別のフォルダ（修論/・予備審査/・勉強/・過去/）にした（drawio は直下のまま）
OUT_SLIDE = WRITE / 'スライド用' / 'sysflow_slide.png'       # ユーザーが draw.io から書き出した版（スライド・予備審査論文 図 1）。スクリプトは上書きしない
# フロー詳細の枚に貼る段の切り抜き（x は draw.io の座標。書き出しの解像度に合わせて倍率を掛ける）。
# 名前は段（①〜④）で付ける。⛔ 11-19 まで sysflow_p12 / p2 と呼んでいたが、p がページ番号に読め、
# デッキの枚の番号（11・30 枚目）とずれて見えた（ユーザー「ページ数を表す名前がずれている」）。使っている 2 枚だけ作る。
CROPS = {'stages1-2': (0, 658),   # ① スケッチ整形・② 形にする → デッキ「フロー詳細 ① ②」
         'stage2': (215, 658)}    # ② 形にする → デッキ「付録 フロー詳細 ② 形にする」

for _ttc in sorted(pathlib.Path('/usr/share/fonts').rglob('*CJK*')):
    try:
        matplotlib.font_manager.fontManager.addfont(str(_ttc))
    except Exception:
        pass
for _f in ('Noto Sans CJK JP', 'Droid Sans Fallback'):
    if any(_x.name == _f for _x in matplotlib.font_manager.fontManager.ttflist):
        matplotlib.rcParams['font.family'] = _f
        break

# 色は システム図.drawio の凡例にそろえる
PROC_FILL, PROC_EDGE = '#dae8fc', '#6c8ebf'
JUDGE_FILL, JUDGE_EDGE = '#e1d5e7', '#9673a6'
IN_FILL, IN_EDGE = '#fff2cc', '#d6b656'
END_FILL, END_EDGE = '#d5e8d4', '#82b366'
NG = '#b85450'
INK = '#1f2937'
MUTED = '#6b7280'


def autocrop(im, pad=8, thresh=240):
    a = np.asarray(im.convert('RGB')).astype(int)
    ys, xs = np.where((a < thresh).any(axis=2))
    return im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0),
                    min(xs.max() + pad, a.shape[1]), min(ys.max() + pad, a.shape[0])))


def load_images():
    sf = Image.open(WRITE / '過去' / 'slide_flow.png')   # 11-19 にスライドの図としては退役し、素材としてだけ残した                       # 3200×1800
    return {
        'sketch': Image.open(ROOT / 'data/test/A1/sketch/A1_hand.webp'),
        'm1': autocrop(Image.open(ROOT / 'data/test/A1/sketch/A1_m1.jpeg')),
        'm2': autocrop(sf.crop((1370, 185, 1830, 825))),             # ③ 3D モデル（枠の線を除く）
        'm3': autocrop(sf.crop((1985, 185, 2475, 825))),             # ④ 関節で分ける
        'm4': Image.open(WRITE / '修論' / 'pipeline_m4_paper.png').crop((775, 70, 920, 655)),   # 上腕の断面とカプセル（軸の字を除く）
        'm5': Image.open(WRITE / '修論' / 'pipeline_m5_paper.png').crop((190, 230, 290, 760)),  # XML の模型のカプセルの列（字を除く）
        'm6': sf.crop((2605, 320, 3112, 688)),                       # ⑤ シミュレーションのコマ
        'fail1': sf.crop((293, 1328, 1147, 1685)),                   # ⑥ 左: 短腕（397 mm 届かない）
        'fail2': (Image.open(WRITE / 'スライド用' / 'three_layers.png').crop((1100, 215, 1900, 840))),  # ② ギア比が上限に張り付く
        'pass': sf.crop((2083, 1328, 2939, 1685)),                   # ⑥ 右: 1.99 倍で届いた
    }


# ---------------------------------------------------------------- 配置（px、draw.io の座標と同じ）
W, H = 1100, 392
# 段ごとの外枠と題の色。赤（棄却）・緑（使える形）は図の中で意味を持つので避けた
# 緑（制御・フォロワー）はスライドの役割の色なので段の色に使わない（スライドの作り方.md §4 の④）。② の青はユーザーの好みで残す（2026-11-10、茶から戻した。② は形を作る段なので「青＝形態」とも食い違わない）
PHASES = [('① 画像整形', 5, 213, '#d9822b'), ('② モデル生成', 218, 655, '#3b78c2'),
          ('③ 適性判定', 660, 882, '#8e5ea2'), ('④ 診断と修正指針', 887, 1095, '#546e7a')]
PHASE_FS = 18   # 段の題の字の大きさ。11-19 に当時いちばん長かった「③ タスクに向くか調べる」が段の幅 222 に収まる上限として決めた。11-20 に段の名前を論文の語にして短くなった（最長は「④ 診断と修正指針」）が、配置を動かさないため 18 のまま
IMG_EDGE = '#c8c8c8'             # 状態の画像の枠（色の枠＝判定の出力 以外）


def tint(c, a=0.92):
    """段の塗り: 外枠の色を白へ a だけ寄せる。"""
    r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
    return '#%02x%02x%02x' % tuple(round(v + (255 - v) * a) for v in (r, g, b))
COL = {'sketch': 60, 'm1': 160, 'm2': 274, 'm3': 382, 'm4': 490, 'm5': 598,
       'gate': 718, 'm6': 828, 'm7': 940, 'pass': 1042}
PY, PH, PW = 84, 62, 96          # 工程の箱
IY, IH, IW = 172, 120, 98        # 状態の画像の枠
CY, CH = 296, 38                 # 画像の下の説明
CAP_FS, CAP_W = 14, 116          # 説明の字の大きさと箱の幅。14 で最も長い「「腕を1.99倍に」」が 111 px（隣の説明・段の境に触れない上限）
NODES = [  # (id, 種類, 字)
    ('sketch', 'input', '手描きスケッチ'),
    ('m1', 'proc', '画像整形と\n関節マーカー'),
    ('m2', 'proc', '三次元化'),
    ('m3', 'proc', '関節検出と\nリンク分割'),
    ('m4', 'proc', 'パラメータ\n抽出'),
    ('m5', 'proc', 'XML の\nモデル生成'),
    ('gate', 'judge', '第1層\n幾何・静力学'),
    ('m6', 'proc', '形態と制御の\n同時最適化'),
    ('m7', 'judge', '第2・3層\n形態・行動'),
    ('pass', 'end', '適合形態'),
]
STATES = [  # (画像の key, 列, 説明, 枠の色)
    ('sketch', 'sketch', '入力', None),
    ('m1', 'm1', '整形画像', None),
    ('m2', 'm2', '三次元\nメッシュ', None),
    ('m3', 'm3', 'リンクごとの\nメッシュ', None),
    ('m4', 'm4', 'リンク長・半径', None),
    ('m5', 'm5', 'モデル（XML）', None),
    ('fail1', 'gate', '棄却して修正指針\n「腕を1.99倍に」', NG),
    ('m6', 'm6', '学習した\n方策と形態', None),
    ('fail2', 'm7', '報告：\nギア比が上限', NG),
    ('pass', 'pass', '1.99 倍で\n目標に到達', END_EDGE),
]
CHAIN = ['sketch', 'm1', 'm2', 'm3', 'm4', 'm5', 'gate', 'm6', 'm7', 'pass']
LOOP_Y = 352
LOOP_LAB = (374, LOOP_Y + 3, 272, 18)   # 閉ループの説明（② の段の中、右端は段の境 655 の手前）


def node_box(nid, kind):
    x = COL[nid]
    if kind == 'judge':
        return x - 52, PY - 6, 104, PH + 12
    if kind == 'end':
        return x - 46, PY + 4, 92, PH - 8
    return x - PW / 2, PY, PW, PH


def image_box(img, col):
    """枠（IW×IH）に縦横比を保って収め、下に寄せる。"""
    w, h = img.size
    s = min(IW / w, IH / h)
    ww, hh = w * s, h * s
    return COL[col] - ww / 2, IY + IH - hh, ww, hh


# ---------------------------------------------------------------- draw.io
def to_data_uri(img, box):
    im = img.convert('RGB')
    im.thumbnail((int(box[2] * 3), int(box[3] * 3)))
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return 'data:image/png,' + base64.b64encode(buf.getvalue()).decode()


def build_drawio(imgs):
    mxfile = ET.Element('mxfile', host='make_sysflow_slide.py')
    diagram = ET.SubElement(mxfile, 'diagram', id='sysflow_slide', name='スライド用')
    model = ET.SubElement(diagram, 'mxGraphModel', dx='1100', dy='400', grid='1', gridSize='10', guides='1',
                          tooltips='1', connect='1', arrows='1', fold='1', page='1', pageScale='1',
                          pageWidth=str(W), pageHeight=str(H), math='0', shadow='0')
    root = ET.SubElement(model, 'root')
    ET.SubElement(root, 'mxCell', id='0')
    ET.SubElement(root, 'mxCell', id='1', parent='0')

    def vertex(cid, value, style, box):
        c = ET.SubElement(root, 'mxCell', id=cid, value=value, style=style, vertex='1', parent='1')
        ET.SubElement(c, 'mxGeometry', x=f'{box[0]:.1f}', y=f'{box[1]:.1f}', width=f'{box[2]:.1f}',
                      height=f'{box[3]:.1f}', **{'as': 'geometry'})

    def edge(cid, src, dst, style, value='', points=()):
        c = ET.SubElement(root, 'mxCell', id=cid, value=value, style=style, edge='1', parent='1',
                          source=src, target=dst)
        g = ET.SubElement(c, 'mxGeometry', relative='1', **{'as': 'geometry'})
        if points:
            arr = ET.SubElement(g, 'Array', **{'as': 'points'})
            for x, y in points:
                ET.SubElement(arr, 'mxPoint', x=str(x), y=str(y))

    text = 'html=1;whiteSpace=wrap;fontFamily=Noto Sans JP;'
    for i, (t, x0, x1, c) in enumerate(PHASES):
        vertex(f'ph{i}', t, f'rounded=1;arcSize=4;fillColor={tint(c)};strokeColor={c};strokeWidth=2.5;fontColor={c};verticalAlign=top;'
               f'fontStyle=1;fontSize={PHASE_FS};spacingTop=7;{text.replace("wrap", "nowrap")}', (x0, 6, x1 - x0, 370))
    vertex('task', 'タスク', f'shape=note;size=10;fillColor={IN_FILL};strokeColor={IN_EDGE};fontSize=12;{text}',
           (COL['m6'] - 34, 44, 68, 28))
    styles = {
        'proc': f'rounded=1;fillColor={PROC_FILL};strokeColor={PROC_EDGE};fontSize=13;fontStyle=1;{text}',
        'judge': f'rhombus;fillColor={JUDGE_FILL};strokeColor={JUDGE_EDGE};fontSize=12;fontStyle=1;{text}',
        'input': f'shape=note;size=12;fillColor={IN_FILL};strokeColor={IN_EDGE};fontSize=13;fontStyle=1;{text}',
        'end': f'ellipse;fillColor={END_FILL};strokeColor={END_EDGE};fontSize=13;fontStyle=1;{text}',
    }
    for nid, kind, label in NODES:
        vertex(nid, label.replace('\n', '<br>'), styles[kind], node_box(nid, kind))
    for key, col, cap, border in STATES:
        box = image_box(imgs[key], col)
        st = f'shape=image;imageAspect=0;aspect=fixed;verticalLabelPosition=bottom;image={to_data_uri(imgs[key], box)};'
        st += f'imageBorder={border};strokeWidth=2;' if border else f'imageBorder={IMG_EDGE};strokeWidth=1;'
        vertex(f'img_{key}', '', st, box)
        color = border if border in (NG,) else INK
        vertex(f'cap_{key}', cap.replace('\n', '<br>'),
               f'text;align=center;verticalAlign=top;fontSize={CAP_FS};fontColor={color};{text.replace("wrap", "nowrap")}',
               (COL[col] - CAP_W / 2, CY, CAP_W, CH))
    flow = 'endArrow=block;endFill=1;strokeWidth=1.5;strokeColor=#333333;html=1;'
    for a, b in zip(CHAIN, CHAIN[1:]):
        edge(f'e_{a}_{b}', a, b, flow + 'exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
    edge('e_task_m6', 'task', 'm6', flow + 'exitX=0.5;exitY=1;entryX=0.5;entryY=0;')
    # 工程 → その状態の画像: 出力の矢印と区別して、矢じりの無い点線にする。判定の出力（色の枠）だけ矢印
    down = 'strokeWidth=1;html=1;exitX=0.5;exitY=1;entryX=0.5;entryY=0;'
    for key, col, cap, border in STATES:
        st = (f'endArrow=block;endFill=1;strokeColor={border};' if border
              else 'endArrow=none;dashed=1;dashPattern=1 3;strokeColor=#888888;') + down
        lab = '棄却' if key == 'fail1' else ''
        edge(f'd_{key}', col, f'img_{key}', st + f'fontSize={CAP_FS};fontColor={NG};labelBackgroundColor={tint(PHASES[2][3])};', lab)
    edge('e_loop', 'cap_fail1', 'cap_m5',
         f'edgeStyle=orthogonalEdgeStyle;dashed=1;endArrow=block;strokeColor={NG};fontColor={NG};fontSize=11;'
         'exitX=0.5;exitY=1;entryX=0.5;entryY=1;html=1;',
         '', points=[(COL['gate'], LOOP_Y), (COL['m5'], LOOP_Y)])
    # 説明は線のラベルにせず、② の段の中へ右寄せで置く（段の境をまたぐと塗りの違う 2 段に背景が掛かる）
    vertex('loop_lab', '閉ループ：修正指針に従って延長し再判定',
           f'text;align=right;verticalAlign=top;fontSize={CAP_FS};fontColor={NG};{text.replace("wrap", "nowrap")}', LOOP_LAB)
    ET.indent(mxfile)
    ET.ElementTree(mxfile).write(OUT_DRAWIO, encoding='utf-8', xml_declaration=False)
    print(f'→ {OUT_DRAWIO}（{OUT_DRAWIO.stat().st_size // 1024} KB）')


# ---------------------------------------------------------------- 確認用のプレビュー
def build_preview(imgs, s=2.0, out=OUT_PREVIEW):
    fig = plt.figure(figsize=(W * s / 100, H * s / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')
    pt = lambda px: px * s * 0.72      # draw.io の px → matplotlib の pt（この倍率の図で）
    for t, x0, x1, c in PHASES:
        ax.add_patch(FancyBboxPatch((x0, 6), x1 - x0, 370, boxstyle='round,pad=0,rounding_size=8',
                                    fc=tint(c), ec=c, lw=2.5 * s * 0.72))
        ax.text((x0 + x1) / 2, 21, t, ha='center', va='center', fontsize=pt(PHASE_FS), weight='bold', color=c)
    ax.add_patch(FancyBboxPatch((COL['m6'] - 34, 44), 68, 28, boxstyle='square,pad=0', fc=IN_FILL, ec=IN_EDGE))
    ax.text(COL['m6'], 58, 'タスク', ha='center', va='center', fontsize=pt(12))
    for nid, kind, label in NODES:
        x, y, w, h = node_box(nid, kind)
        if kind == 'judge':
            ax.add_patch(Polygon([(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)],
                                 fc=JUDGE_FILL, ec=JUDGE_EDGE))
        elif kind == 'end':
            ax.add_patch(Ellipse((x + w / 2, y + h / 2), w, h, fc=END_FILL, ec=END_EDGE))
        else:
            fc, ec = (IN_FILL, IN_EDGE) if kind == 'input' else (PROC_FILL, PROC_EDGE)
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=6', fc=fc, ec=ec))
        ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=pt(13 if kind != 'judge' else 12),
                weight='bold', color=INK, linespacing=1.2)
    for key, col, cap, border in STATES:
        x, y, w, h = image_box(imgs[key], col)
        ax.imshow(np.asarray(imgs[key].convert('RGB')), extent=(x, x + w, y + h, y), zorder=2)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0', fc='none', ec=border or IMG_EDGE,
                                    lw=2 if border else 1, zorder=3))
        ax.text(COL[col], CY + 2, cap, ha='center', va='top', fontsize=pt(CAP_FS),
                color=NG if border == NG else INK, linespacing=1.2)
    arr = lambda p, q, c='#333333', lw=1.5, ls='-': ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle='-|>', mutation_scale=12, color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=4))
    for a, b in zip(CHAIN, CHAIN[1:]):
        ka = dict((n, k) for n, k, _ in NODES)
        xa, ya, wa, ha = node_box(a, ka[a])
        xb, yb, wb, hb = node_box(b, ka[b])
        arr((xa + wa, ya + ha / 2), (xb, yb + hb / 2))
    arr((COL['m6'], 72), (COL['m6'], PY))
    kinds = dict((n, k) for n, k, _ in NODES)
    for key, col, cap, border in STATES:
        x, y, w, h = node_box(col, kinds[col])
        ix, iy, iw, ih = image_box(imgs[key], col)
        if border:
            arr((COL[col], y + h), (COL[col], iy), c=border, lw=1)
        else:
            ax.plot([COL[col]] * 2, [y + h, iy], color='#888888', lw=1.2, ls=(0, (1, 3)), zorder=4)
        if key == 'fail1':
            ax.text(COL[col] + 4, (y + h + iy) / 2, '棄却', fontsize=pt(CAP_FS), color=NG, va='center')
    xs = [COL['gate'], COL['gate'], COL['m5'], COL['m5']]
    ys = [CY + CH, LOOP_Y, LOOP_Y, CY + CH]
    ax.plot(xs[:3], ys[:3], color=NG, ls='--', lw=1.2)
    arr((xs[2], ys[2]), (xs[3], ys[3]), c=NG, lw=1.2, ls='--')
    lx, ly, lw_, lh = LOOP_LAB
    ax.text(lx + lw_, ly + 2, '閉ループ：修正指針に従って延長し再判定', ha='right', va='top', fontsize=pt(CAP_FS), color=NG)
    fig.savefig(out, facecolor='white')
    plt.close(fig)
    print(f'→ {out}')


def crop_stages():
    """draw.io から書き出した sysflow_slide.png（解像度は問わない）から段を切り抜く。

    段の区切りは画像の中の「段の枠と枠の間の白い縦の隙間」から求める（11-19 夕方）。
    draw.io は余白 0 で書き出すと絵の左端（x ≈ 5）から切るので、CROPS の座標に倍率を掛けるだけでは
    数 px ずれ、300 % の書き出しではずれも 3 倍になる。隙間が 3 つ見つからないときだけ CROPS に戻る。
    """
    big = Image.open(OUT_SLIDE).convert('RGB')
    k = big.size[0] / W
    if big.size[0] < 2 * W:
        print(f'⚠️ {OUT_SLIDE.name} は幅 {big.size[0]} px（draw.io の {k:.1f} 倍）。スライドでは粗く見える。'
              'draw.io の書き出しで「ズーム」を 300 % にする（11-19、ユーザー「解像度が悪い」）')
    a = np.asarray(big).astype(int)
    white = (a.min(axis=2) > 245).mean(axis=0) > 0.9    # ほぼ白い列（段から段への矢印が横切るので「全部白」にはならない）
    gaps, s0 = [], None
    for x, w in enumerate(white):
        if w and s0 is None:
            s0 = x
        if not w and s0 is not None:
            if s0 > 0:
                gaps.append((s0, x))
            s0 = None
    if len(gaps) == 3:                                   # ①|②|③|④ の間
        mid = [round((g0 + g1) / 2) for g0, g1 in gaps]
        boxes = {'stages1-2': (0, mid[1]), 'stage2': (mid[0], mid[1])}
        print(f'段の隙間（px）: {gaps}')
    else:
        print(f'⚠️ 段の隙間が {len(gaps)} 個（3 個のはず）。CROPS の座標に倍率を掛けて切る')
        boxes = {n: (round(x0 * k), round(x1 * k)) for n, (x0, x1) in CROPS.items()}
    for name, (x0, x1) in boxes.items():
        out = OUT_SLIDE.with_name(f'sysflow_{name}.png')
        im = big.crop((x0, 0, x1, big.size[1]))   # 高さは書き出しのまま（draw.io は余白 0 で絵の高さに切る）
        im.save(out)
        print(f'→ {out}  {im.size}')


if __name__ == '__main__':
    import sys
    if '--crop' in sys.argv:          # draw.io で書き出した後に回す
        crop_stages()
        sys.exit()
    imgs = load_images()
    build_drawio(imgs)
    build_preview(imgs)               # 確認用（matplotlib。字の幅は draw.io と少し違う）。sysflow_slide.png は上書きしない
