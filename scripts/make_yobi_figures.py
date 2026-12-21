#!/usr/bin/env python3
"""**予備審査のスライドの図**（2026-11-09、ユーザー「もっとスライドから字を減らしたい」）。

字の箇条書き・表を図に置き換える。値はすべて修論の本文にあるもの（スライドで新しい値を作らない）。

    python3 scripts/make_yobi_figures.py      # → docs/研究応用/執筆/使えそうな画像データ/スライド用/*.png

作るもの:
  切り抜き（既存の図から）
    crop_matrix_rank.png   matrix_reversal.png の右（順位の入れ替わり）→ 結果①
    crop_arm_forms.png     arm_forms.png の (d)（比較に用いた形態）→ 評価の設定
    crop_flow_advice.png   slide_flow.png の下の段 ⑥（判定と修正指針）→ 結果③（11-19 に退役。過去/ へ）
  新しい図
    alloc_pair.png         結果② 配分だけが違う形の組と、判定の方法ごとの区別（修論 4.4.3.2・表 4.7）
    eval_questions.png     評価の問い R1〜R4・診断・部品で組めるか（修論 4.7）を、システムのどこが壊れるかで置く（修論 4.2.1）
    three_layers.png       ④ 3 層の診断（幾何・収束した形・動き）を 3 コマで（修論 3.12。模式図）
    closed_loop.png        結果④ 閉ループと、見つかった欠陥 3 つ（修論 4.5.2〜4.5.3・5.2.3）
    schedule.png           今後の予定のガント図（スライド「今後の予定」の表と同じ中身）
    ranking_forms.png      評価の設定（16 枚目）の右: 順位を比べる 5 つの形だけ（crop_arm_forms から基本形と結果①の 3 形を外し、結果②③のくくりを図に描いた。2026-11-30）
    pair_forms.png         結果③（20 枚目）の左: 根元重と先端重の 2 つの形だけ（字の塊を置き換えた。2026-11-30）
    ranking_bands.png      結果②（19 枚目）の右: 中腕と長腕の 3 シードの帯（修論 図 4.4 を字を大きくして描き直した。2026-11-30）
    freeze_bands.png       前提の枚（結果①の前）の右: 押し・中腕の形も最適化 対 形を凍結の 3 シードの帯（修論 fig_r1r2_dots の (a) を字を大きくして描き直した。2026-11-30）
    task_motion.png        実験の設定（前提の枚の前）: 中腕が学習した到達と押しの動きを上から（再生の軌跡。2026-12-01）
    arm3_forms.png         実験の設定の 2 枚目（腕と評価の組み合わせ）の左: 短腕・中腕・長腕を上から、目標と箱の線つき（2026-12-07、外部レビュー「短腕・中腕長腕が結果の枚で突然出る」）

    python3 scripts/make_yobi_figures.py arm3_forms   # 関数の名前を渡すと、その図だけを作る（ほかの図を描き直さない）
    carry_task.png         デッキ 1218 の 5 枚目（② 時間は守る仕様にする）が「補足資料に絵を載せます」と書いていた、運ぶ課題（15 kg を旋回 90° で A→B、読み 74）を上と横から（2026-12-21）
    suction_task.png / tilt_task.png / conveyor_task.png / wall_task.png  運ぶ課題の変形 4 つ（読み 79〜82、系譜 9-380）を、いま決まっている値（吸う条件 10 cm・0.5 m/s、傾き 30°、流れ 0.1 m/s・2.0 s で A、仕切り x 0.15〜1.15 m・厚さ 5 cm・高さ 1.0 m）で上と横から（2026-12-21）
    payload_side.png       結果①の 2 枚目（19 枚目）の右: 縦型の腕を横から見た図。第1層の静力学が選んだ姿勢と肩のトルク 164 N·m（目標 z 0.8、12-02）、先端の荷物 20 kg（2026-11-30）
    advice_short.png / advice_199.png  結果③（19 枚目）の左の 3 段の箱の横に置く、短腕と 1.99 倍の腕を真上から見た図（2026-11-19、ユーザー「全体図を小さく乗せても修正指針をやっている状況が読みにくい」）。
                           実測の姿勢（先端が ★ に最も近づいた瞬間。系譜 9-279 の tripo_pj_short_phys_cg と tripo_pjr199_phys）で、描き方は make_slide_flow.py の top_view をそのまま使う
"""
import pathlib

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Wedge, Rectangle
import datetime as dt
import matplotlib.dates as mdates

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / 'docs' / '研究応用' / '執筆' / '使えそうな画像データ' / 'スライド用'   # 2026-11-19 にルートの figures/ と平らな置き方をやめ、用途別のフォルダ（修論/・予備審査/・勉強/・過去/）にした
FIG = ROOT / 'docs' / '研究応用' / '執筆' / '使えそうな画像データ' / '修論'

# 既定のフォントは日本語を持たない。Noto CJK を明示登録する（make_slide_flow.py と同じ）
for _ttc in sorted(pathlib.Path('/usr/share/fonts').rglob('*CJK*')):
    try:
        matplotlib.font_manager.fontManager.addfont(str(_ttc))
    except Exception:
        pass
for _f in ('Noto Sans CJK JP', 'Droid Sans Fallback'):
    if any(_x.name == _f for _x in matplotlib.font_manager.fontManager.ttflist):
        matplotlib.rcParams['font.family'] = _f
        break

# 色は make_slide_flow.py にそろえる
INK = '#1f2937'
MUTED = '#6b7280'
TILE = '#f3f6fa'
TILE_EDGE = '#c9d6e6'
ACCENT = '#3b78c2'
NG = '#c0392b'
OK = '#2f8f46'
WARN = '#e08a1e'
LINK_COLORS = ['#e06666', '#5b8fd6', '#5bb36e']   # 1〜3 本目のリンク（arm_forms.png と同じ並び）
DPI = 200


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, facecolor='white')
    plt.close(fig)
    print(f'→ {OUT / name}')


def tile(ax, x, y, w, h, fc=TILE, ec=TILE_EDGE, lw=1.5, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw))


def arrow(ax, p, q, color=MUTED, lw=2.5, ms=22, cs='arc3'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=cs, shrinkA=0, shrinkB=0))


def draw_arm(ax, x0, y0, lengths, scale, width=0.035, base_r=0.05):
    """上から見た水平 3 関節アーム（全関節 0°）。arm_forms.png (b) と同じ描き方。"""
    ax.add_patch(Circle((x0, y0), base_r, fc='#bdbdbd', ec='#9e9e9e', lw=1.5, zorder=1))
    x = x0
    for L, c in zip(lengths, LINK_COLORS):
        ax.plot([x, x + L * scale], [y0, y0], color=c, lw=width * 400, solid_capstyle='round', zorder=2)
        ax.plot([x], [y0], 'o', color='black', ms=4, zorder=3)
        x += L * scale
    return x


# ---------------------------------------------------------------- 実験の設定（タスク 2 つの動き）
def task_motion():
    """実験の設定（前提の枚の前に足す枚）の図: 中腕が学習した動きを、到達と押しで 1 コマずつ上から（2026-12-01、ユーザー
    「16 枚目で初めて押しが出てくる」「箱を押している図と到達する図とともに…示されるスライドがあったほうがわかりやすい」）。

    軌跡は学習済みの方策の再生（`single_run/<run>/trace/arm_trace.npz`、目視記録で見たもの）。到達は tripo_pj_mid_phys、
    押しは前提の枚と同じ tripo_pjp_mid_phys_vp（どちらも seed0）。カプセルの輪郭は plot_run.py と同じ取り方。
    """
    import sys, yaml
    sys.path.insert(0, str(ROOT / 'scripts'))
    from plot_run import cube_half, stadium
    FS = 22
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 5.2))
    for a, (run, title) in zip(axs, [('tripo_pj_mid_phys', '到達：先端を目標で止める'),
                                     ('tripo_pjp_mid_phys_vp', '押し：箱を前へ押し出す')]):
        z = np.load(ROOT / 'single_run' / run / 'trace' / 'arm_trace.npz', allow_pickle=True)
        xp, xm = z['xpos'], z['xmat']
        cf = np.asarray(z['cap_fromto'], float)
        c0 = xp + np.einsum('tlij,lj->tli', xm, cf[:, :3])
        c1 = xp + np.einsum('tlij,lj->tli', xm, cf[:, 3:])
        tip = (xp + np.einsum('tlij,lj->tli', xm, z['bone_offset']))[:, -1]
        rad = np.asarray(z['geom_size'], float).ravel()
        tgt = np.asarray(z['target'], float)
        push = 'pjp' in run
        if push:
            cube = z['cube']
            hit = int(np.where(np.linalg.norm(cube - cube[0], axis=1) > 0.002)[0][0])
            ks = [0, hit // 2, hit, len(xp) - 1]
        else:
            d = np.linalg.norm(tip[:, :2] - tgt[:2], axis=1)
            ks = [0, int(np.argmax(d < 0.01)) // 2, int(np.argmax(d < 0.01)), len(xp) - 1]
            ks = [ks[0], ks[3]]   # 到達は動きが小さい（先端 0.88 → 0.80 m）ので、最初と最後だけ
        alphas = np.linspace(0.25, 1.0, len(ks))
        a.add_patch(Circle((0, 0), 0.07, fc='#bdbdbd', ec='#9e9e9e', lw=1.5, zorder=1))
        if push:
            h = cube_half(yaml.safe_load(open(ROOT / 'single_run' / run / '.hydra' / 'config.yaml'))['xml_name'])
            for k, ls, fc in [(0, '--', 'none'), (len(xp) - 1, '-', '#f6d28b')]:
                a.add_patch(Rectangle((cube[k, 0] - h[0], cube[k, 1] - h[1]), 2 * h[0], 2 * h[1], fc=fc, ec='#b7791f',
                                      lw=2.5, ls=ls, zorder=2))
            a.text(cube[0, 0], cube[0, 1], '最初', ha='center', va='center', fontsize=FS - 6, color='#8a5a12', zorder=7)
            a.text(cube[-1, 0], cube[-1, 1], '最後', ha='center', va='center', fontsize=FS - 6, color='#8a5a12', zorder=7)
            a.text(cube[-1, 0], cube[-1, 1] + h[1] + 0.04, '箱', ha='center', va='bottom', fontsize=FS - 2, color='#8a5a12')
        else:
            a.plot(tgt[0], tgt[1], marker='*', ms=30, color=WARN, mec='#8a5a12', zorder=6)
            a.text(tgt[0], tgt[1] + 0.12, '目標', ha='center', va='bottom', fontsize=FS - 4, color='#8a5a12')
        a.plot(tip[:, 0], tip[:, 1], color=MUTED, lw=1.5, ls=':', zorder=3)
        for k, al in zip(ks, alphas):
            for i in range(1, len(rad)):
                o = stadium(c0[k, i, :2], c1[k, i, :2], rad[i])
                a.fill(o[:, 0], o[:, 1], color=LINK_COLORS[i - 1], alpha=al * 0.85, lw=0, zorder=4)
        a.set_title(title, fontsize=FS, color=INK, loc='left', pad=12)
        a.set_aspect('equal')
        a.set_xlim(-0.35, 1.75)
        a.set_ylim(-0.45, 1.05)
        a.axis('off')
        print(f'[task_motion] {run}: snapshots {ks}' + (f' hit {hit} box dx {np.linalg.norm(cube[-1,:2]-cube[0,:2]):.2f} m' if push else ''))
    fig.text(0.5, 0.02, '上から見た図。薄い姿勢から濃い姿勢へ時間が進む。点線は先端の軌跡', ha='center', fontsize=FS - 6, color=MUTED)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.08, wspace=0.04)
    save(fig, 'task_motion.png')


# ---------------------------------------------------------------- 切り抜き
def crops():
    im = Image.open(FIG / 'matrix_reversal.png')          # 1735×755。右の 1 枚（順位の目盛りを含む）は x ≥ 1320
    im.crop((1320, 0, im.width, im.height)).save(OUT / 'crop_matrix_rank.png')
    print(f'→ {OUT / "crop_matrix_rank.png"}')
    im = Image.open(FIG / 'arm_forms.png')
    # (d) 形態の左端は、(c) メッシュとの間の白い列から求める。make_thesis_figures.py が (a)〜(c) と (d) の間に白い列を挟む
    # （11-19 夕方: (a) 手描き・(b) M1 の出力を足して 4 枚を横 1 列にした。(d) の中には全部白い列は無いので、いちばん右の白い列が境）
    dark = (np.array(im.convert('L')) < 200).any(axis=0)
    gaps, s0 = [], None
    for x, d in enumerate(dark):
        if not d and s0 is None:
            s0 = x
        if d and s0 is not None:
            gaps.append((s0, x)); s0 = None
    left = gaps[-1][1] - 12
    im.crop((left, 0, im.width, im.height)).save(OUT / 'crop_arm_forms.png')
    print(f'→ {OUT / "crop_arm_forms.png"}')
    # ⛔ 11-19: slide_flow.png はスライドの図としては退役した（sysflow_slide.png に置き換え）。その ⑥ の切り抜きも 過去/ に置く
    PAST = OUT.parent / '過去'
    im = Image.open(PAST / 'slide_flow.png')   # 3200×1800。⑥ は y ≥ 1070
    im.crop((40, 1070, im.width - 40, im.height - 20)).save(PAST / 'crop_flow_advice.png')
    print(f'→ {PAST / "crop_flow_advice.png"}')


# ---------------------------------------------------------------- 結果② 配分の組
def alloc_pair():
    """修論 4.4.3.2・表 4.7 の押しの列。提案の 3 シードの値は本文の best exec_R_eps。"""
    root = [11.39, 11.62, 9.72]
    tip = [5.38, 9.52, 8.86]
    frozen_root, frozen_tip = (6.77, 7.04), (6.04, 6.88)   # 形を凍結（範囲だけ本文にある）

    fig = plt.figure(figsize=(13, 5.6))
    # 左: 2 本の腕
    axL = fig.add_axes([0.0, 0.0, 0.34, 1.0])
    axL.set_xlim(-0.1, 1.15)
    axL.set_ylim(0, 1)
    axL.axis('off')
    for y, name, Ls, col in [(0.70, '根元重', (0.500, 0.250, 0.137), ACCENT),
                             (0.30, '先端重', (0.137, 0.250, 0.500), WARN)]:
        axL.text(0.0, y + 0.13, name, fontsize=22, color=col, weight='bold', va='center')
        draw_arm(axL, 0.05, y, Ls, 1.0)
    axL.text(0.5, 0.06, '総リーチはどちらも 0.887 m', fontsize=17, color=INK, ha='center')

    # 右: 判定の方法ごと
    ax = fig.add_axes([0.47, 0.16, 0.50, 0.78])
    rows = ['総リーチ（第1層）', '先端の最大速度', '形を凍結し\n制御だけ学習', '提案\n（形も最適化）']
    ys = [3, 2, 1, 0]
    ax.set_ylim(-0.75, 3.6)
    ax.set_xlim(4.5, 13.6)
    ax.set_yticks(ys)
    ax.set_yticklabels(rows, fontsize=17)
    for t, y in zip(ax.get_yticklabels(), ys):
        if y == 0:
            t.set_color(INK)
            t.set_weight('bold')
    ax.tick_params(axis='y', length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.set_xlabel('押しの成績（各 3 シードの最良エピソード報酬）', fontsize=15)
    ax.tick_params(axis='x', labelsize=13)
    for y in ys:
        ax.axhline(y - 0.5, color='#e5e7eb', lw=1)
    # 上 2 行: 同じ値 ⇒ 区別できない
    for y, txt in [(3, '0.887 m  ＝  0.887 m'), (2, '0.583 m/s  ＝  0.583 m/s')]:
        ax.text(8.5, y, txt + '　区別できない', fontsize=17, color=MUTED, ha='center', va='center')
    # 凍結: 範囲が重なる
    for (lo, hi), dy, c in [(frozen_root, 0.13, ACCENT), (frozen_tip, -0.13, WARN)]:
        ax.plot([lo, hi], [1 + dy, 1 + dy], color=c, lw=9, solid_capstyle='butt', alpha=0.85)
    ax.text(7.4, 1, '重なる → 区別できない', fontsize=15, color=MUTED, va='center')
    # 提案: 3 シードの点と範囲
    for vals, dy, c in [(root, 0.13, ACCENT), (tip, -0.13, WARN)]:
        ax.plot([min(vals), max(vals)], [dy, dy], color=c, lw=9, solid_capstyle='butt', alpha=0.35)
        ax.plot(vals, [dy] * 3, 'o', color=c, ms=10, mec='white', mew=1.5)
    for xv in (9.52, 9.72):
        ax.plot([xv, xv], [-0.3, 0.3], color=NG, lw=1.2, ls=(0, (2, 2)))
    ax.text(9.62, -0.48, 'すき間 0.20', fontsize=14, color=NG, ha='center', va='center')
    ax.text(11.9, 0.0, '根元重が上', fontsize=16, color=INK, weight='bold', va='center')
    save(fig, 'alloc_pair.png')


# ---------------------------------------------------------------- 評価の問い
def eval_questions():
    """修論 4.2.1 の R1〜R4 と診断（スライドでは中身の名前で呼ぶ）を、パイプラインの「満たさないと壊れる場所」に置く。"""
    fig = plt.figure(figsize=(14, 6.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis('off')
    # パイプライン（中段）
    steps = [('入れた形', 0.3), ('形と制御を\n一緒に学習', 3.5), ('順位を出す', 6.9), ('修正指針を返す', 10.3)]
    W, H, Y = 3.0, 1.3, 2.6
    for i, (t, x) in enumerate(steps):
        tile(ax, x, Y, W, H, fc='white', ec=ACCENT, lw=2.2, r=0.15)
        ax.text(x + W / 2, Y + H / 2, t, fontsize=21, ha='center', va='center', color=INK, weight='bold')
        if i < len(steps) - 1:
            arrow(ax, (x + W + 0.03, Y + H / 2), (steps[i + 1][1] - 0.03, Y + H / 2), color=ACCENT)

    def tag(x, y, code, q, where, tx, col=NG, up=True):
        w, h = 3.2, 1.75
        tile(ax, x, y, w, h, fc='#fff7f5', ec=col, lw=1.8, r=0.12)
        ax.text(x + 0.18, y + h - 0.32, code, fontsize=19, color=col, weight='bold', va='center')
        ax.text(x + 0.18, y + h - 0.88, q, fontsize=16, color=INK, va='center')
        ax.text(x + w - 0.15, y + 0.25, where, fontsize=13, color=INK, ha='right', va='center')
        ax.plot([x + w / 2, tx], [y if up else y + h, Y + H if up else Y],
                color=col, lw=1.6, ls=(0, (3, 2)))

    # 上段（学習の性質）
    # R1・R2 は学習、R4 は学習から順位までの量
    # 見出しは修論の記号（R1〜R4）ではなく中身の名前にする。聞き手には「R1」の意味が通じない（2026-11-10、ユーザー）。
    # 対応: 形の効き目＝R1、形に出るか＝R2、順位付け＝R3、判定の早さ＝R4（修論 表 4.3）
    tag(0.6, 4.25, '形の効き目', '形を変えると\n成績が変わるか', '付録', 4.4, up=True)
    tag(4.1, 4.25, '形に出るか', 'タスクで\n収束する形が変わるか', '付録', 5.6, up=True)
    tag(7.6, 4.25, '判定の早さ', 'どれだけ学習すれば\n順位が分かるか', '結果⑤', 8.4, up=True)
    # 下段（出力の性質）
    tag(6.9, 0.25, '順位付け', 'タスクに応じた\n順位を付けられるか', '結果①②', 8.4, up=False)
    tag(10.3, 0.25, '修正指針', '従うと\n届く形になるか', '結果③④', 11.8, up=False)
    # 結果⑥ は R1〜R4・診断のどれにも当たらないので、問いとして足す（2026-11-10、ユーザーが A 案を選んだ。修論 4.7）
    tag(3.4, 0.25, '組めるか', '部品で組める長さに\n限っても通るか', '結果⑥', 5.0, up=False)
    ax.text(0.3, 0.9, '満たさないと\nシステムのここが\n壊れる', fontsize=17, color=NG, va='center')
    save(fig, 'eval_questions.png')


# ---------------------------------------------------------------- ④ 3 層
def three_layers():
    """修論 3.12 の 3 層を模式図で。値は修正指針の文にある 1.99 倍・上限・10 % だけ。"""
    fig = plt.figure(figsize=(15, 5.4))
    titles = [('第1層 幾何', '学習の前'), ('第2層 収束した形', '学習の後'), ('第3層 動き', '学習の後')]   # ①〜③ はスライドの段の番号とぶつかるので使わない
    advice = ['「腕全体を 1.99 倍にすれば届く」',
              '「ギア比が上限に張り付く\n＝出力が足りない」',
              '「可動域の 10 % 未満しか使わない\n関節は、固定を試す価値がある」']
    axes = []
    for i in range(3):
        a = fig.add_axes([0.01 + i * 0.333, 0.0, 0.315, 1.0])
        a.set_xlim(0, 10)
        a.set_ylim(0, 10)
        a.axis('off')
        tile(a, 0.1, 0.1, 9.8, 9.8, r=0.3)
        a.text(0.6, 9.0, titles[i][0], fontsize=24, weight='bold', color=INK, va='center')
        a.text(9.4, 9.0, titles[i][1], fontsize=15, color=INK, va='center', ha='right')
        a.text(5.0, 1.5, advice[i], fontsize=16.5, color=INK, ha='center', va='center', weight='bold')   # 青はスライドの役割の色（形態）なので使わない
        axes.append(a)

    # ① 腕と目標の間のすき間
    a = axes[0]
    a.add_patch(Circle((1.5, 5.6), 0.65, fc='#bdbdbd', ec='#9e9e9e', lw=1.5))
    x = 1.5
    for L, c in zip((1.0, 0.9, 0.7), LINK_COLORS):
        a.plot([x, x + L], [5.6, 5.6], color=c, lw=14, solid_capstyle='round')
        x += L
    a.plot([x + 0.3, 8.2], [5.6, 5.6], color=NG, lw=2.5, ls=(0, (4, 3)))
    a.text((x + 8.2) / 2 + 0.15, 6.25, '届かない', fontsize=17, color=NG, ha='center', weight='bold')
    a.plot([8.5], [5.6], marker='*', ms=34, color='#f2a516', mec='#b77400')

    # ② ギア比のメーター 3 本が上限に張り付く
    a = axes[1]
    bx = [3.0, 5.0, 7.0]
    lo_y, hi_y = 3.0, 7.6
    for k, (xx, fr) in enumerate(zip(bx, (0.97, 0.9, 0.93))):
        a.add_patch(Rectangle((xx - 0.35, lo_y), 0.7, hi_y - lo_y, fc='white', ec=MUTED, lw=1.5))
        a.add_patch(Rectangle((xx - 0.35, lo_y), 0.7, (hi_y - lo_y) * fr, fc=WARN, ec='none', alpha=0.85))
        a.text(xx, lo_y - 0.45, f'関節{k + 1}', fontsize=14, ha='center', va='center', color=INK)
    a.plot([2.2, 7.8], [hi_y, hi_y], color=NG, lw=2.5)
    a.text(8.0, hi_y, '上限', fontsize=16, color=NG, va='center', weight='bold')
    a.text(1.0, (lo_y + hi_y) / 2, 'ギア比', fontsize=15, color=INK, va='center', rotation=90)

    # ③ 関節の可動域のうち使った範囲
    a = axes[2]
    cx, cy, R = 5.0, 4.3, 2.9
    a.add_patch(Wedge((cx, cy), R, 0, 180, width=0.55, fc='#e5e7eb', ec=MUTED, lw=1.2))
    a.add_patch(Wedge((cx, cy), R, 85, 101, width=0.55, fc=NG, ec='none'))
    a.add_patch(Circle((cx, cy), 0.35, fc=INK))
    a.plot([cx, cx], [cy, cy + R - 0.6], color=INK, lw=5, solid_capstyle='round')
    a.text(cx - R - 0.1, cy - 0.45, '可動域', fontsize=14, color=MUTED, ha='left')
    a.text(cx + 1.45, cy + R + 0.25, '使った範囲', fontsize=15, color=NG, weight='bold')
    save(fig, 'three_layers.png')


# ---------------------------------------------------------------- 結果④ 閉ループ
def closed_loop():
    """修論 4.5.2 の手順 (i)〜(iv) を 1 列に並べて輪にし、4.5.2・4.5.3・5.2.3 の欠陥 3 つを、欠陥のあった工程の上に置く。"""
    fig = plt.figure(figsize=(14, 6.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.0)
    ax.axis('off')
    W, H, Y, G = 3.0, 1.2, 1.5, 0.45
    labels = ['① 診断', '② 修正指針を出す', '③ 修正指針どおりの\n形を作る', '④ 入れ直して\n学習・再生']
    xs = [0.3 + i * (W + G) for i in range(4)]
    for i, (x, t) in enumerate(zip(xs, labels)):
        tile(ax, x, Y, W, H, fc='white', ec=ACCENT, lw=2.2, r=0.15)
        ax.text(x + W / 2, Y + H / 2, t, fontsize=19, ha='center', va='center', color=INK, weight='bold')
        if i < 3:
            arrow(ax, (x + W + 0.02, Y + H / 2), (xs[i + 1] - 0.02, Y + H / 2), color=ACCENT)
    # 戻りの矢印（④ → ①）
    ax.plot([xs[3] + W / 2, xs[3] + W / 2, xs[0] + W / 2], [Y - 0.05, 0.6, 0.6], color=ACCENT, lw=2.5)
    arrow(ax, (xs[0] + W / 2, 0.6), (xs[0] + W / 2, Y - 0.05), color=ACCENT)
    ax.text((xs[0] + xs[3] + W) / 2, 0.33, '同じ診断に戻す', fontsize=15, color=MUTED, ha='center', va='center')

    items = [('1', '倍率の丸め', '四捨五入で 2 mm 足りず\n同じ診断が再び棄却\n→ 切り上げ（1.99 倍）'),
             ('2', '形を作る工程', '修正指針どおりの形を作る\n工程にも欠陥があった'),
             ('3', '押しの倍率', '押し込む距離を含めず\n（2.11 倍）奥の箱を逃す\n→ 含めて 2.36 倍')]
    w, h = W + 0.3, 2.35
    for (n, head, body), x in zip(items, xs[1:]):
        bx, by = x + W / 2 - w / 2, 3.25
        tile(ax, bx, by, w, h, fc='#fff7f5', ec=NG, lw=1.8, r=0.12)
        ax.text(bx + 0.18, by + h - 0.35, f'× {n}  {head}', fontsize=17, color=NG, weight='bold', va='center')
        ax.text(bx + 0.18, by + 0.95, body, fontsize=14, color=INK, va='center', linespacing=1.4)
        ax.plot([x + W / 2, x + W / 2], [by, Y + H + 0.03], color=NG, lw=1.5, ls=(0, (3, 2)))
    save(fig, 'closed_loop.png')


# ---------------------------------------------------------------- 今後の予定
def schedule():
    """スライド「今後の予定」の表と同じ中身（進捗.md の節目と D-10）。"""
    d = dt.date
    fig = plt.figure(figsize=(14, 5.2))
    ax = fig.add_axes([0.15, 0.15, 0.82, 0.60])
    lanes = {'実験': 1.0, '執筆・発表': 0.0}
    bars = [('実験', d(2026, 10, 25), d(2026, 11, 30), '核の実験は済み\n（評価の問い 5 つ）', '#9ca3af'),
            ('実験', d(2026, 12, 7), d(2027, 1, 8), '指摘への対応\n実物のアームで測る', ACCENT),
            ('執筆・発表', d(2026, 10, 25), d(2026, 11, 30), '修論の通し版\n想定問答', '#9ca3af'),
            ('執筆・発表', d(2026, 12, 7), d(2027, 1, 8), '指摘の反映・図・照合', ACCENT),
            ('執筆・発表', d(2027, 1, 9), d(2027, 2, 17), '仕上げ・最終発表の準備', ACCENT)]
    for lane, a, b, t, c in bars:
        y = lanes[lane]
        ax.barh(y, (b - a).days, left=mdates.date2num(a), height=0.62, color=c, alpha=0.9)
        ax.text(mdates.date2num(a) + (b - a).days / 2, y, t, fontsize=14, color='white',
                ha='center', va='center', weight='bold', linespacing=1.3)
    marks = [(d(2026, 12, 3), '予備審査\n（12 月頭）', NG), (d(2027, 1, 8), '実験の凍結\n（1 月上旬）', INK),
             (d(2027, 2, 18), '最終発表\n2/18', NG), (d(2027, 3, 5), '修論提出\n3/5', NG)]
    for m, t, c in marks:
        x = mdates.date2num(m)
        ax.axvline(x, color=c, lw=1.6, ls=(0, (4, 3)), zorder=0)
        ax.plot([x], [1.75], marker='D', ms=13, color=c, clip_on=False)
        ax.text(x, 1.98, t, fontsize=14, color=c, ha='center', va='bottom', weight='bold')
    today = mdates.date2num(d(2026, 11, 9))
    ax.axvline(today, color=OK, lw=2.2)
    ax.text(today + 2, 1.6, '今日 11/9', fontsize=14, color=OK, ha='left', va='center', weight='bold')
    ax.set_yticks(list(lanes.values()))
    ax.set_yticklabels(list(lanes.keys()), fontsize=17)
    ax.tick_params(axis='y', pad=10)
    ax.set_ylim(-0.5, 1.75)
    ax.set_xlim(mdates.date2num(d(2026, 10, 25)), mdates.date2num(d(2027, 3, 12)))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f'{mdates.num2date(v).month} 月'))
    ax.tick_params(axis='x', labelsize=15)
    ax.tick_params(axis='y', length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='x', color='#e5e7eb')
    save(fig, 'schedule.png')


def advice_panels():
    """結果③ の短腕（★ まで 397 mm）と 1.99 倍の腕（★ に届いた）を、同じ縮尺で 1 枚ずつ描く。"""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / 'scripts'))
    import make_slide_flow as F
    for run, name, gap in (('tripo_pj_short_phys_cg', 'advice_short.png', True),
                           ('tripo_pjr199_phys', 'advice_199.png', False)):
        fig = plt.figure(figsize=(4.6, 2.0), dpi=300)
        ax = fig.add_axes([0, 0, 1, 1])
        tip, tg, d = F.top_view(ax, run)
        if gap:
            ax.plot([tip[0], tg[0]], [tip[1], tg[1]], ls=(0, (4, 3)), color=F.NG, lw=2.5)
            ax.text((tip[0] + tg[0]) / 2, 0.07, f'{int(d * 1000)} mm', color=F.NG, fontsize=15,
                    fontweight='bold', ha='center')
        fig.savefig(OUT / name, facecolor='white')
        plt.close(fig)
        print(f'→ {OUT / name}  先端と ★ の距離 {d * 1000:.2f} mm')


def ranking_forms():
    """評価の設定（16 枚目）の右の図: 順位を比べる 5 つの形だけを上から（2026-11-30、ユーザー「情報量が多い」）。

    crop_arm_forms.png（修論 図 4.1 (d) の切り抜き）から、比較に使わない基本形と、結果①（学習前の棄却）の修正指針の 3 形を外した。
    描き方とリンク長の読み方は make_thesis_figures.py の fig_arm_forms と同じ（学習が読んだ XML `*_phys_arm171`）。
    結果②・③ のくくりも図の中に描く（スライドの括弧の図形を置き直さずに済む）。
    """
    # 11-30 夜: 結果②で比べる中腕と長腕の 2 つだけにした（ユーザー「結果③のスライドとこれは噛み合ってないし、見た人が最初に疑問に思うことに
    # 直結しているかわからない」）。根元重・先端重は付録（pair_forms.png）、短腕は結果①の形。「結果③」の括弧は今の結果③（部品）と食い違っていた。
    # 目標と箱の線は残す（長腕が目標を大きく越える＝到達で長すぎると不利、が見える）
    # 12-01: 基本形を上に足した（ユーザー、19 枚目のメモ「短腕を消して代わりに基本形をのせる」）。中腕・長腕が基本形の何倍かが見える
    # 12-02: 基本形は比べる形ではなく倍率の基準なので、灰色で薄くし名前に「（基準）」を付けた（ユーザー「ぜんぶ」。見出し「比べる 2 つの形」と 3 本の図の食い違い）
    forms = [('基本形（基準）', 'base'), ('中腕', 'mid'), ('長腕', 'long')]
    _draw_forms(forms, [], 'ranking_forms.png', figsize=(8.0, 3.6), FS=26, X_VAL=1.56, xlim=(-1.3, 2.2), muted={'base'})


def _draw_forms(forms, groups, name, gap_after=None, figsize=(8.6, 4.6), FS=22, marks=True,
                X_VAL=1.56, XB=2.22, xlim=(-1.02, 2.62), axis=True, muted=()):
    """形を上から並べて描く（ranking_forms・pair_forms 共通）。リンク長は学習が読んだ XML `*_phys_arm171` から。"""
    import xml.etree.ElementTree as ET
    col = ['#888888'] + LINK_COLORS

    def links(n):
        if n == 'base':
            # 基本形（1.0 倍）は学習に使っていないので XML が無い。短腕（0.5 倍）の長さを 2 倍して描く（太さは倍率で変えない。make_thesis_figures.py の fig_arm_forms と同じ）
            return [(2 * L, r) for L, r in links('short')]
        body = ET.parse(ROOT / f'assets/mujoco_envs/tripo_arm_v2c_pj_{n}_phys_arm171.xml').getroot().find('worldbody/body')
        out = []
        for g in body.iter('geom'):
            if g.get('fromto') is None:
                continue
            ft = list(map(float, g.get('fromto').split()))
            out.append((float(np.linalg.norm(np.subtract(ft[3:], ft[:3]))), float(g.get('size'))))
        return out

    ys = [-0.3 * i - (0.15 if gap_after is not None and i >= gap_after else 0) for i in range(len(forms))]
    fig, a = plt.subplots(figsize=figsize)
    for y, (lab, n) in zip(ys, forms):
        mu = n in muted                                                       # 基準として薄く描く形
        a.add_patch(plt.Circle((0, y), 0.1, color=col[0], alpha=0.25 if mu else 0.6))
        x, j = 0.0, 1
        for L, r in links(n):
            c = '#c8c8c8' if mu else col[j]
            a.add_patch(Rectangle((x, y - r), L, 2 * r, color=c, alpha=0.8, lw=0))
            for q in (x, x + L):
                a.add_patch(plt.Circle((q, y), r, color=c, alpha=0.8, lw=0))
            a.plot(x, y, '.', color='#9a9a9a' if mu else 'k', ms=5)
            x += L; j += 1
        tc = '#8a8a8a' if mu else 'k'
        a.text(-0.14, y, lab, ha='right', va='center', fontsize=FS, color=tc)
        a.text(X_VAL, y, f'{x:.3f} m', va='center', fontsize=FS, color=tc)
    for xv, lab in (((0.80, '目標 0.80 m'), (0.85, '箱 0.85 m')) if marks else ()):
        a.axvline(xv, color='k', ls='--' if xv == 0.80 else ':', lw=1.2)
        a.text(xv + (-0.02 if xv == 0.80 else 0.02), 0.22, lab, ha='right' if xv == 0.80 else 'left', va='center', fontsize=FS - 2)
    for lab, i0, i1 in groups:
        y0, y1 = ys[i0] + 0.11, ys[i1] - 0.11
        a.plot([XB, XB + 0.05, XB + 0.05, XB], [y0, y0, y1, y1], color=MUTED, lw=1.8, clip_on=False)
        a.text(XB + 0.1, (y0 + y1) / 2, lab, va='center', fontsize=FS - 2, color='#555555', fontweight='bold')
    a.set_xlim(*xlim)
    a.set_ylim(ys[-1] - 0.2, 0.36 if marks else 0.16)
    a.set_aspect('equal')
    a.set_yticks([])
    if axis:
        a.set_xticks([0, 0.5, 1.0, 1.5])
        a.tick_params(labelsize=FS - 2)
        a.set_xlabel('x [m]（根元の関節から。全関節 0°）', fontsize=FS - 2)
        a.spines['bottom'].set_bounds(0, 1.5)   # 軸の線は目盛りの範囲だけ（形の名前の下まで引かない）
    else:
        a.set_xticks([])
        a.spines['bottom'].set_visible(False)
    for sp in ('top', 'right', 'left'):
        a.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, name)


def arm3_forms():
    """実験の設定の 2 枚目（腕と評価の組み合わせ）の左: 短腕・中腕・長腕を上から（2026-12-07）。

    行の高さをスライドの表の行にそろえるので、名前は短く（倍率は表の側で言う）。目標と箱の線を残し、短腕が届かないのを見せる。
    描き方は ranking_forms と同じ（学習が読んだ XML `*_phys_arm171`）。
    """
    _draw_forms([('短腕', 'short'), ('中腕', 'mid'), ('長腕', 'long')], [], 'arm3_forms.png',
                figsize=(8.0, 3.6), FS=26, X_VAL=1.56, xlim=(-0.75, 2.2), axis=False)   # 目盛りは外す（行の高さを表の行にそろえる）
    # 周りの白い余白を落とす（スライドの枠に貼ったとき、行の間隔をできるだけ広く取る）
    im = Image.open(OUT / 'arm3_forms.png').convert('RGB')
    ys, xs = np.where(np.asarray(im).min(axis=2) < 235)
    pad = 12
    im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, im.width), min(ys.max() + pad, im.height))).save(OUT / 'arm3_forms.png')


def pair_forms():
    """結果③（20 枚目）の左: 総リーチが同じで長さの配分だけが逆の 2 つの形（2026-11-30、ユーザー「字が多い。一番言いたいことだけ」）。

    字の塊（形の組・総リーチ・第1層は同じ答え）をこの図に置き換えた。描き方は ranking_forms と同じ。
    """
    _draw_forms([('根元重', 'prox'), ('先端重', 'dist')], [('第1層は\n同じ答え', 0, 1)], 'pair_forms.png',
                figsize=(7.2, 2.0), marks=False, X_VAL=0.98, XB=1.50, xlim=(-0.62, 1.95), axis=False)


def ranking_bands():
    """結果②（19 枚目）の右: 中腕と長腕の 3 シードの最良エピソード報酬（2026-11-30、ユーザー「図が小さすぎて全然見えない」）。

    修論 図 4.4（make_thesis_figures.py の fig_matrix_bands）をスライド用に描き直した。値の取り方は同じ（同じ run・running_best の最後）。
    短腕（結果①で棄却した形、1 シード）は外し、到達と押しを上下に置いて字を大きくした。
    """
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    import make_thesis_figures as T
    FS = 20
    runs = {'到達': [['tripo_pj_mid_phys', 'tripo_pj_mid_phys_s2_ws', 'tripo_pj_mid_phys_s3'],
                     ['tripo_pj_long_phys', 'tripo_pj_long_phys_s2_ws', 'tripo_pj_long_phys_s3']],
            '押し': [['tripo_pjp_mid_phys_vp', 'tripo_pjp_mid_phys_s2_ws_vp', 'tripo_pjp_mid_phys_s3_vp'],
                     ['tripo_pjp_long_phys_vp', 'tripo_pjp_long_phys_s2_ws_vp', 'tripo_pjp_long_phys_s3_vp']]}
    names, cols = ['中腕', '長腕'], [T.C_MID, T.C_LONG]
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.6))
    for a, (task, rr) in zip(axs, runs.items()):
        vv = [[T.running_best(T.curve(r)[1])[-1] for r in rs] for rs in rr]
        print(f'[ranking_bands] {task}: ' + ' / '.join(f'{n} ' + ' '.join(f'{v:.2f}' for v in x) for n, x in zip(names, vv)))
        lo, hi = [min(x) for x in vv], [max(x) for x in vv]
        # 修論 図 4.4 の値（スライドで新しい値を作らない）
        assert {'到達': ([-1.85, -9.68], [-1.64, -7.71]), '押し': ([8.38, 25.15], [8.63, 40.31])}[task] == \
            ([round(v, 2) for v in lo], [round(v, 2) for v in hi]), (task, lo, hi)
        span = max(hi) - min(lo)
        for i, y in enumerate([1, 0]):
            a.barh(y, hi[i] - lo[i], left=lo[i], height=0.5, color=cols[i], alpha=0.22, edgecolor=cols[i], lw=1.4)
            a.scatter(vv[i], [y] * 3, s=80, color=cols[i], edgecolor='white', lw=1.4, zorder=4)
        a.set_yticks([1, 0]); a.set_yticklabels(names, fontsize=FS)
        a.set_xlim(min(lo) - 0.12 * span, max(hi) + 0.12 * span)
        a.set_ylim(-0.6, 1.6)
        a.text(0.0, 1.02, f'{task}（{"中腕" if task == "到達" else "長腕"}が上）', transform=a.transAxes,
               fontsize=FS, fontweight='bold', va='bottom')
        a.tick_params(axis='x', labelsize=FS - 4)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    axs[-1].set_xlabel('最良エピソード報酬（右ほど良い）', fontsize=FS - 4)
    fig.tight_layout(h_pad=1.6, rect=(0, 0, 1, 0.95))
    fig.text(0.99, 0.995, '点＝各シード、帯＝3 シードの範囲', ha='right', va='top', fontsize=FS - 6, color=MUTED)
    save(fig, 'ranking_bands.png')


def freeze_bands():
    """前提の枚の右: 押し・中腕で、形も最適化した 3 シードと、形を凍結して制御だけ学習した 3 シードの帯（2026-11-30、ユーザー「先行研究の当たり前を確かめた方がいるんじゃない？」→ 付録から本編へ）。

    修論 図（make_thesis_figures.py の fig_r1r2_dots の (a)）をスライド用に字を大きくして描き直した。値の取り方は ranking_bands と同じ（running_best の最後）。
    """
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    import make_thesis_figures as T
    FS = 20
    rows = [('形も最適化\n（提案）', ['tripo_pjp_mid_phys_vp', 'tripo_pjp_mid_phys_s2_ws_vp', 'tripo_pjp_mid_phys_s3_vp'], '#2a78d6'),
            ('形を固定\n（制御だけ）', ['tripo_pjp_mid_frozen_phys_fx_vp', 'tripo_pjp_mid_frozen_phys_fx_s2_vp',
                                   'tripo_pjp_mid_frozen_phys_fx_s3_vp'], '#eb6834')]
    vv = [[T.running_best(T.curve(r)[1])[-1] for r in rs] for _, rs, _ in rows]
    print('[freeze_bands] ' + ' / '.join(f'{lab.split(chr(10))[0]} ' + ' '.join(f'{v:.2f}' for v in x) for (lab, _, _), x in zip(rows, vv)))
    # 修論の図（系譜 9-351 の読み 57-1）の値（スライドで新しい値を作らない）
    assert [sorted(round(v, 2) for v in x) for x in vv] == [[8.38, 8.46, 8.63], [5.79, 5.93, 6.03]], vv
    fig, a = plt.subplots(figsize=(6.4, 3.2))
    lo, hi = [min(x) for x in vv], [max(x) for x in vv]
    span = max(hi) - min(lo)
    for i, ((lab, _, c), y) in enumerate(zip(rows, [1, 0])):
        a.barh(y, hi[i] - lo[i], left=lo[i], height=0.5, color=c, alpha=0.22, edgecolor=c, lw=1.4)
        a.scatter(vv[i], [y] * 3, s=80, color=c, edgecolor='white', lw=1.4, zorder=4)
    a.set_yticks([1, 0]); a.set_yticklabels([r[0] for r in rows], fontsize=FS - 2)
    a.set_xlim(min(lo) - 0.12 * span, max(hi) + 0.12 * span)
    a.set_ylim(-0.6, 1.6)
    a.tick_params(axis='x', labelsize=FS - 4)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
    a.set_xlabel('押しの最良エピソード報酬（右ほど良い）', fontsize=FS - 4)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.text(0.99, 0.995, '点＝各シード、帯＝3 シードの範囲', ha='right', va='top', fontsize=FS - 6, color=MUTED)
    save(fig, 'freeze_bands.png')


def payload_side():
    """結果①の 2 枚目（荷物 20 kg の棄却）の右に置く、縦型の腕を横から見た図（2026-11-30、ユーザー「並列の関係である Reach には画像があるんだから」）。
    姿勢は第1層の静力学が実際に選んだもの（`layer1_statics` の exact。目標 (0.8, 0, 0.8) で肩のトルクが最も小さい姿勢）で、
    ⭐ 12-02 に目標を z 0.6 → 0.8 にした（学習で確かめ直す条件にそろえる。系譜 9-370 の読み 67、ユーザー「どっちもいいよ」）。
    肩に要るトルクも同じ関数の値。描き方は 17 枚目の advice_short.png（make_slide_flow.top_view）にそろえる。"""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / 'scripts'))
    import make_slide_flow as F
    import diagnose_morphology as D
    ch = D.parse_statics_chain(str(ROOT / D.ASSET_DIR / 'e2e_a1v_phys_arm171.xml'))
    tgt = np.array([0.8, 0.0, 0.8])
    _, fatal, info = D.layer1_statics(ch, 'reach', tgt, length_frozen=True, fix_base=True, gear_ub=150.0,
                                      offset_type='xz', payload=20.0)
    ex, pay = info['exact'], info['payload']
    assert fatal and pay['over'] and abs(pay['tau'] - 163.7) < 0.05, pay     # スライドの 164 N·m と合っているか（z 0.6 では 163.3）
    J = ch['joints']
    pil, links = J[0], J[1:]
    sh = np.array([0.0, float(links[0]['pos'][2])])                          # 肩（x, z）
    caps, p, a = [], sh.copy(), 0.0
    for q, j in zip(ex['q'], links):
        a += float(q)                                                         # 鉛直から +x へ測った絶対角
        L = float(np.linalg.norm(j['child_pos']))
        nxt = p + L * np.array([np.sin(a), np.cos(a)])
        caps.append((p, nxt, float(j['radius'])))
        p = nxt
    tip = p
    assert np.linalg.norm(tip - tgt[[0, 2]]) < 2e-3, (tip, tgt)

    # 右の空き（荷物より右）はスライドで切り抜かれていたので図の側で詰め、字を上げた（2026-11-30 夜、ユーザー「18pのアームの画像の中の字を大きくして」）。
    # 1 インチ＝0.25 m のまま範囲から大きさを決める。右の列の幅（約 3.3M EMU）に貼ると字はスライド上で約 14〜15 pt
    # 12-02: 目標を z 0.8 に上げたので上端を 1.00 に広げ、縦横比 1.84（貼る枠）を保つよう左端を広げた
    X0, X1, Z0, Z1 = -0.95, 1.0, -0.06, 1.00
    fig = plt.figure(figsize=((X1 - X0) * 4, (Z1 - Z0) * 4), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.add_patch(FancyBboxPatch((X0 + 0.01, Z0 + 0.01), X1 - X0 - 0.02, Z1 - Z0 - 0.02,
                                boxstyle='round,pad=0,rounding_size=0.03', fc='#e7e9ee', ec='none'))
    ax.plot([X0 + 0.06, X1 - 0.06], [0, 0], color='#9ca3af', lw=2)                      # 床
    rp = float(pil['radius'])
    F.capsule(ax, (0, rp), sh, rp, '#8c8f9a')                                           # 柱（下の丸を床に着ける）
    for (a_, b_, r), c in zip(caps, F.LINK_COLORS):
        F.capsule(ax, a_, b_, r, c)
    ax.plot([tgt[0]], [tgt[2]], marker='*', ms=26, color='#f59f00', mec='#a86a00', mew=1.5, zorder=6)
    # 荷物: 先端から下げた箱と、重さの矢印
    bw, bh, gap = 0.27, 0.13, 0.07
    bx, bz = tip[0] - bw / 2, tip[1] - gap - bh
    ax.plot([tip[0], tip[0]], [tip[1], bz + bh], color=INK, lw=1.5, zorder=4)
    ax.add_patch(Rectangle((bx, bz), bw, bh, fc='#374151', ec='none', zorder=5))
    ax.text(tip[0], bz + bh / 2, '20 kg', color='white', fontsize=25, fontweight='bold', ha='center', va='center', zorder=6)
    arrow(ax, (tip[0], bz - 0.01), (tip[0], bz - 0.17), color=NG, lw=3, ms=22)
    # 肩のトルク
    # 肩が荷物と腕を持ち上げる向き（反時計回り）の弧。肩を中心に、右下から左上へ
    R, t0, t1 = 0.15, np.radians(-50), np.radians(165)
    tt = np.linspace(t0, t1, 60)
    ax.plot(sh[0] + R * np.cos(tt[:-3]), sh[1] + R * np.sin(tt[:-3]), color=NG, lw=3, zorder=7)
    arrow(ax, (sh[0] + R * np.cos(tt[-4]), sh[1] + R * np.sin(tt[-4])), (sh[0] + R * np.cos(t1), sh[1] + R * np.sin(t1)),
          color=NG, lw=3, ms=22)
    ax.text(X0 + 0.05, sh[1] + 0.31, f'肩 {pay["tau"]:.0f} N·m', color=NG, fontsize=27, fontweight='bold', va='center')
    ax.text(X0 + 0.05, sh[1] + 0.16, f'上限 {pay["lim"]:.0f}', color=MUTED, fontsize=25, va='center')
    ax.set_xlim(X0, X1); ax.set_ylim(Z0, Z1)
    ax.set_aspect('equal'); ax.set_axis_off()
    save(fig, 'payload_side.png')
    print(f'   姿勢（鉛直から、相対） {np.degrees(ex["q"]).round(1)}°  肩 {pay["tau"]:.1f} N·m ＞ 上限 {pay["lim"]:g}、荷物の上限 {pay["m_max"]:.1f} kg')


def carry_task():
    """デッキ「予備審査と12-18のミーティングで決めたこと_秋田_1218」の 5 枚目（② 時間は守る仕様にする）が「補足資料に絵を載せます」と
    書いていた、運ぶ課題（荷物 15 kg を旋回 90° で A から B へ運ぶ、系譜 9-373・読み 74）の絵（2026-12-21、ユーザー「絵を作って」）。

    姿勢は学習した方策の再生（`e2e_a1v_armA90_p15_fl_vp_nxag_zds`〔補正あり、目視済み〕の `trace/arm_trace.npz` の 1 話目）の、
    運び始め（step 0）と最後（step 999）。A・B は運び始めの先端と目標で、どちらも軸から水平に 0.8 m・高さ 0.8 m（目標 (0.5657, ±0.5657, 0.8)）。
    左は上から、右は腕の面（軸からの水平距離と高さ）で見た図。合否の文は判定器（最後の 1 秒ずっと 35.5 mm 以内）と同じで、時間は問わない。"""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / 'scripts'))
    import make_slide_flow as F
    run = 'e2e_a1v_armA90_p15_fl_vp_nxag_zds'
    d = np.load(ROOT / 'single_run' / run / 'trace' / 'arm_trace.npz', allow_pickle=True)
    xp = np.array(d['ep_xpos'][0], dtype=float)
    xm = np.array(d['ep_xmat'][0], dtype=float)
    cf, gs, tg = d['cap_fromto'], d['geom_size'], np.asarray(d['target'], dtype=float)

    def caps(t):
        return [(xp[t, b] + xm[t, b] @ cf[b, :3], xp[t, b] + xm[t, b] @ cf[b, 3:], float(gs[b])) for b in range(1, xp.shape[1])]
    c0, c1 = caps(0), caps(len(xp) - 1)
    tipA, tipB = c0[-1][1], c1[-1][1]
    # A は運び始めの先端（初期姿勢のゆらぎで 1 話ごとに少し違う）。名目の A は B を x 軸に対して折り返した点（旋回 90°）
    A_nom = np.array([tg[0], -tg[1], tg[2]])
    assert abs(np.hypot(tg[0], tg[1]) - 0.8) < 1e-3 and abs(tg[2] - 0.8) < 1e-3, tg
    assert np.linalg.norm(tipB - tg) < 0.0355, (tipB, tg)            # 最後は B に止まっている
    assert np.linalg.norm(tipA - A_nom) < 0.2, (tipA, A_nom)           # 運び始めは A の近く

    FS = 22
    fig = plt.figure(figsize=(13.0, 6.0), dpi=DPI)
    # ── 左: 上から見た図 ──
    ax = fig.add_axes([0.02, 0.13, 0.44, 0.78])
    ax.set_title('上から見た図', fontsize=FS, color=INK, pad=6)
    r0 = float(gs[0])
    ax.add_patch(Circle((0, 0), r0, fc='#8c8f9a', ec='none'))
    for (a_, b_, r), c in zip(c0[1:], F.LINK_COLORS):                  # 運び始め（薄く）
        F.capsule(ax, a_, b_, r, c)
    for p in ax.patches[1:]:
        p.set_alpha(0.28)
    n0 = len(ax.patches)
    for (a_, b_, r), c in zip(c1[1:], F.LINK_COLORS):                  # 止めた姿勢
        F.capsule(ax, a_, b_, r, c)
    # 旋回の矢印（軸のまわり、A から B へ。先端より少し外を回す）
    R = 0.98
    tA, tB = np.arctan2(A_nom[1], A_nom[0]), np.arctan2(tg[1], tg[0])
    tt = np.linspace(tA - 0.05, tB + 0.09, 80)
    ax.plot(R * np.cos(tt), R * np.sin(tt), color=ACCENT, lw=3.5, zorder=3)
    arrow(ax, (R * np.cos(tt[-2]), R * np.sin(tt[-2])), (R * np.cos(tB + 0.04), R * np.sin(tB + 0.04)), color=ACCENT, lw=3.5, ms=26)
    ax.text(1.05, 0.0, '旋回 90°', fontsize=FS, color=ACCENT, fontweight='bold', ha='left', va='center')
    # 荷物（先端に持つ 15 kg）
    for tip, al in ((tipA, 0.35), (tipB, 1.0)):
        ax.add_patch(Rectangle((tip[0] - 0.08, tip[1] - 0.08), 0.16, 0.16, fc='#374151', ec='none', alpha=al, zorder=6))
    ax.text(tipB[0] - 0.12, tipB[1] - 0.03, '荷物 15 kg', color=INK, fontsize=FS - 4, fontweight='bold', ha='right', va='center', zorder=7)
    ax.text(A_nom[0] + 0.02, A_nom[1] + 0.13, 'A（運び始め）', fontsize=FS, color=INK, ha='center', va='bottom')
    ax.text(tg[0] + 0.02, tg[1] - 0.13, 'B（ここで止める）', fontsize=FS, color=INK, ha='center', va='top', fontweight='bold')
    ax.text(-0.13, -0.16, '肩の軸', fontsize=FS - 4, color=MUTED, ha='center', va='top')
    ax.set_xlim(-0.35, 1.45); ax.set_ylim(-0.95, 0.95)
    ax.set_aspect('equal'); ax.set_axis_off()

    # ── 右: 腕の面で見た図（軸からの水平距離と高さ。A でも B でも同じ高さ・距離） ──
    bx = fig.add_axes([0.52, 0.13, 0.46, 0.78])
    bx.set_title('横から見た図（腕の面）', fontsize=FS, color=INK, pad=6)

    def rz(p):
        return np.array([np.hypot(p[0], p[1]) * np.sign(np.cos(np.arctan2(p[1], p[0]) - tB)), p[2]])
    bx.plot([-0.3, 1.25], [0, 0], color='#9ca3af', lw=2)
    rp = float(gs[0])
    F.capsule(bx, (0, rp), rz(c1[0][1]), rp, '#8c8f9a')                    # 柱
    for (a_, b_, r), c in zip(c1[1:], F.LINK_COLORS):
        F.capsule(bx, rz(a_), rz(b_), r, c)
    tip2 = rz(tipB)
    bw, bh, gap = 0.20, 0.12, 0.16                                      # 先端のリンクに重ならないよう、長めに吊るす
    bx.plot([tip2[0], tip2[0]], [tip2[1], tip2[1] - gap], color=INK, lw=1.5, zorder=4)
    bx.add_patch(Rectangle((tip2[0] - bw / 2, tip2[1] - gap - bh), bw, bh, fc='#374151', ec='none', zorder=5))
    bx.text(tip2[0], tip2[1] - gap - bh / 2, '15 kg', color='white', fontsize=FS - 4, fontweight='bold', ha='center', va='center', zorder=6)
    # 寸法（先端の位置: 軸から 0.8 m、高さ 0.8 m）
    yd = 1.02
    bx.annotate('', xy=(0, yd), xytext=(0.8, yd), arrowprops=dict(arrowstyle='<->', color=MUTED, lw=1.8))
    bx.plot([0.8, 0.8], [tip2[1] + 0.04, yd + 0.02], color=MUTED, lw=1, ls=':')
    bx.plot([0, 0], [rz(c1[0][1])[1] + 0.06, yd + 0.02], color=MUTED, lw=1, ls=':')
    bx.text(0.4, yd + 0.03, '0.8 m', fontsize=FS - 2, color=MUTED, ha='center', va='bottom')
    xd = 1.08
    bx.annotate('', xy=(xd, 0), xytext=(xd, 0.8), arrowprops=dict(arrowstyle='<->', color=MUTED, lw=1.8))
    bx.plot([tip2[0] + 0.03, xd + 0.02], [0.8, 0.8], color=MUTED, lw=1, ls=':')
    bx.text(xd + 0.03, 0.4, '0.8 m', fontsize=FS - 2, color=MUTED, ha='left', va='center')
    bx.set_xlim(-0.3, 1.35); bx.set_ylim(-0.08, 1.18)
    bx.set_aspect('equal'); bx.set_axis_off()

    fig.text(0.5, 0.035, '合格：5 回とも B に止まり、最後の 1 秒間ずっと B から 35.5 mm 以内にある（何秒で着くかは問わない）',
             fontsize=FS - 3, color=INK, ha='center', va='center')
    save(fig, 'carry_task.png')
    print(f'   A（運び始めの先端）{tipA.round(3)}  B（最後の先端）{tipB.round(3)}  目標 {tg.round(4)}')


# ── 運ぶ課題の変形 4 つ（系譜 9-380、読み 79〜82）の絵（2026-12-21、ユーザー「他の考えている課題も今決まっている状況も書いてみて」）──
# 値はどれも起動行（queue_1223_suction.sh relax10・queue_1222_tilt.sh・queue_1221_wall.sh）と pusher.py の実装から取った。
# 腕の姿勢は carry_task と同じ run の最後（先端が B）で、A の姿勢はそれを x 軸で折り返したもの（先端がちょうど A に来る）。
SUC_R, SUC_V = 0.10, 0.5                 # 吸う条件（relax10、12-21 のユーザーの決定）
CONV_P0, CONV_V = np.array([0.4243, 0.7071]), np.array([0.07071, -0.07071])   # コンベアの吸う点の始めと流れ（0.1 m/s、2.0 s で A）
TILT_DEG = 30.0
WALL = (0.15, -0.025, 0.0, 1.15, 0.025, 1.0)   # 仮想の仕切り [xlo, ylo, zlo, xhi, yhi, zhi]


def _carry_poses():
    import sys as _sys
    _sys.path.insert(0, str(ROOT / 'scripts'))
    import make_slide_flow as F
    d = np.load(ROOT / 'single_run' / 'e2e_a1v_armA90_p15_fl_vp_nxag_zds' / 'trace' / 'arm_trace.npz', allow_pickle=True)
    xp = np.array(d['ep_xpos'][0], dtype=float)
    xm = np.array(d['ep_xmat'][0], dtype=float)
    cf, gs, tg = d['cap_fromto'], d['geom_size'], np.asarray(d['target'], dtype=float)
    t = len(xp) - 1
    cB = [(xp[t, b] + xm[t, b] @ cf[b, :3], xp[t, b] + xm[t, b] @ cf[b, 3:], float(gs[b])) for b in range(1, xp.shape[1])]
    fl = np.array([1.0, -1.0, 1.0])
    cA = [(a * fl, b * fl, r) for a, b, r in cB]
    assert np.linalg.norm(cB[-1][1] - tg) < 0.0355, (cB[-1][1], tg)
    return F, cA, cB, float(gs[0]), tg, tg * fl


def _top_arm(F, ax, caps, r0, alpha=1.0):
    ax.add_patch(Circle((0, 0), r0, fc='#8c8f9a', ec='none'))
    n0 = len(ax.patches)
    for (a_, b_, r), c in zip(caps[1:], F.LINK_COLORS):
        F.capsule(ax, a_, b_, r, c)
    for p in ax.patches[n0:]:
        p.set_alpha(alpha)


def _arc(ax, R, t0, t1, color, lw=3.5):
    tt = np.linspace(t0, t1, 80)
    ax.plot(R * np.cos(tt[:-2]), R * np.sin(tt[:-2]), color=color, lw=lw, zorder=3)
    arrow(ax, (R * np.cos(tt[-3]), R * np.sin(tt[-3])), (R * np.cos(t1), R * np.sin(t1)), color=color, lw=lw, ms=26)


def _variant_fig(FS=22):
    fig = plt.figure(figsize=(13.0, 6.0), dpi=DPI)
    ax = fig.add_axes([0.02, 0.13, 0.46, 0.78])
    bx = fig.add_axes([0.52, 0.13, 0.46, 0.78])
    return fig, ax, bx


def _fetch_top(ax, F, cA, cB, r0, A, B, FS, title):
    """吸盤・コンベア共通の上から見た図: B から出て A で吸い、B へ戻る。"""
    ax.set_title(title, fontsize=FS, color=INK, pad=6)
    _top_arm(F, ax, cA, r0, alpha=0.28)
    _top_arm(F, ax, cB, r0)
    tA, tB = np.arctan2(A[1], A[0]), np.arctan2(B[1], B[0])
    _arc(ax, 1.02, tB + 0.26, tA - 0.35, MUTED)
    _arc(ax, 1.17, tA - 0.35, tB + 0.26, ACCENT)
    ax.text(1.24, 0.10, '① 取りに行く', fontsize=FS - 3, color=MUTED, ha='left', va='bottom')
    ax.text(1.24, -0.04, '② 吸って戻る', fontsize=FS - 3, color=ACCENT, fontweight='bold', ha='left', va='top')
    ax.text(B[0] - 0.05, B[1] - 0.13, 'B（出発・ここで止める）', fontsize=FS - 2, color=INK, ha='center', va='top', fontweight='bold')
    ax.text(-0.13, -0.16, '肩の軸', fontsize=FS - 4, color=MUTED, ha='center', va='top')
    ax.set_aspect('equal'); ax.set_axis_off()


def _suction_zoom(bx, FS, moving):
    """吸う条件の拡大図: 吸う点 P のまわり半径 10 cm、先端の速さ 0.5 m/s 以下（コンベアは P に対する速さ）。"""
    bx.set_title('吸う条件（拡大）', fontsize=FS, color=INK, pad=6)
    P = np.array([0.0, 0.0])
    bx.add_patch(Circle(P, SUC_R, fc='#fdf1e2', ec=WARN, lw=2.5, ls='--', zorder=2))
    bx.add_patch(Rectangle((-0.035, -0.035), 0.07, 0.07, fc='#374151', ec='none', zorder=5))
    bx.text(0, -0.115, '荷物 15 kg', fontsize=FS - 4, color=INK, ha='center', va='top', fontweight='bold', zorder=6)
    bx.annotate('', xy=(SUC_R * np.cos(np.radians(40)), SUC_R * np.sin(np.radians(40))), xytext=(0, 0),
                arrowprops=dict(arrowstyle='<->', color=WARN, lw=2), zorder=4)
    bx.text(0.035, 0.085, '10 cm', fontsize=FS - 2, color=WARN, ha='right', va='bottom', fontweight='bold')
    # 先端（緑のリンクの端）が左上から近づく
    tip = np.array([-0.085, 0.03])
    bx.plot([tip[0] - 0.22, tip[0]], [tip[1] + 0.13, tip[1]], color='#3a9d4a', lw=14, solid_capstyle='round', zorder=3)
    arrow(bx, tip + np.array([-0.005, 0.003]), tip + np.array([0.05, -0.03]), color=INK, lw=2.5, ms=20)
    bx.text(tip[0] - 0.235, tip[1] + 0.15, '先端', fontsize=FS - 4, color=INK, ha='center', va='bottom')
    sp = '荷物に対する速さ' if moving else '先端の速さ'
    bx.text(-0.03, -0.18, f'円の中で{sp}が\n{SUC_V} m/s 以下になったら吸えたとし、\n先端に 15 kg を足す（吸盤そのものは計算しない）',
            fontsize=FS - 5, color=INK, ha='center', va='top', linespacing=1.3)
    if moving:
        arrow(bx, (0.06, -0.03), (0.06 + 0.07, -0.03 - 0.07), color=ACCENT, lw=3, ms=22)
        bx.text(0.14, -0.06, '流れ\n0.1 m/s', fontsize=FS - 4, color=ACCENT, ha='left', va='center', fontweight='bold')
    bx.set_xlim(-0.40, 0.34); bx.set_ylim(-0.40, 0.24)
    bx.set_aspect('equal'); bx.set_axis_off()


def suction_task():
    """読み 79: 吸盤で取りに行って運ぶ（B から出て、A の吸う点 P で 15 kg を吸い、B へ戻って止める）。"""
    F, cA, cB, r0, B, A = _carry_poses()
    FS = 22
    fig, ax, bx = _variant_fig(FS)
    _fetch_top(ax, F, cA, cB, r0, A, B, FS, '上から見た図')
    ax.add_patch(Circle(A[:2], SUC_R, fc='none', ec=WARN, lw=2.5, ls='--', zorder=6))
    ax.add_patch(Rectangle((A[0] - 0.05, A[1] - 0.05), 0.10, 0.10, fc='#374151', ec='none', zorder=7))
    ax.text(A[0] - 0.05, A[1] + 0.15, 'A（吸う点 P）', fontsize=FS - 2, color=INK, ha='center', va='bottom')
    ax.text(A[0] - 0.13, A[1], '荷物 15 kg', fontsize=FS - 4, color=INK, ha='right', va='center', fontweight='bold')
    ax.set_xlim(-0.35, 1.75); ax.set_ylim(-1.05, 1.05)
    _suction_zoom(bx, FS, moving=False)
    fig.text(0.5, 0.035, '合格：5 回とも 15 kg を吸ってから B に戻り、最後の 1 秒間ずっと B から 35.5 mm 以内にある',
             fontsize=FS - 3, color=INK, ha='center', va='center')
    save(fig, 'suction_task.png')


def conveyor_task():
    """読み 81: 動くコンベアから拾う（吸う点が A を通る接線に沿って 0.1 m/s で流れ、2.0 s で A を通る）。"""
    F, cA, cB, r0, B, A = _carry_poses()
    assert np.allclose(CONV_P0 + CONV_V * 2.0, A[:2], atol=1e-3), (CONV_P0, A)
    FS = 22
    fig, ax, bx = _variant_fig(FS)
    _fetch_top(ax, F, cA, cB, r0, A, B, FS, '上から見た図')
    u = CONV_V / np.linalg.norm(CONV_V)
    s0, s1, w = -0.45, 0.42, 0.09
    n = np.array([-u[1], u[0]])
    p0, p1 = A[:2] + s0 * u, A[:2] + s1 * u
    from matplotlib.patches import Polygon as _Poly
    ax.add_patch(_Poly([p0 + n * w, p1 + n * w, p1 - n * w, p0 - n * w], closed=True, fc='#d1d5db', ec='#9ca3af', lw=1.5, zorder=1))
    ax.add_patch(Rectangle((CONV_P0[0] - 0.05, CONV_P0[1] - 0.05), 0.10, 0.10, fc='#374151', ec='none', zorder=7))
    ax.add_patch(Rectangle((A[0] - 0.05, A[1] - 0.05), 0.10, 0.10, fc='#374151', ec='none', alpha=0.3, zorder=7))
    ax.add_patch(Circle(A[:2], SUC_R, fc='none', ec=WARN, lw=2.5, ls='--', zorder=6))
    arrow(ax, A[:2] + u * 0.12, A[:2] + u * 0.36, color=ACCENT, lw=3, ms=22)
    ax.text(CONV_P0[0] - 0.09, CONV_P0[1] - 0.02, '荷物 15 kg', fontsize=FS - 4, color=INK, ha='right', va='center', fontweight='bold')
    ax.text(p0[0] + 0.02, p0[1] + 0.12, 'コンベア（流れ 0.1 m/s）', fontsize=FS - 4, color=ACCENT, ha='center', va='bottom', fontweight='bold')
    ax.text(A[0] + 0.16, A[1] + 0.12, 'A（2.0 s で通る）', fontsize=FS - 3, color=INK, ha='left', va='bottom')
    ax.set_xlim(-0.45, 1.75); ax.set_ylim(-1.05, 1.20)
    _suction_zoom(bx, FS, moving=True)
    fig.text(0.5, 0.035, '合格：5 回とも流れてくる 15 kg を吸ってから B に戻り、最後の 1 秒間ずっと B から 35.5 mm 以内にある',
             fontsize=FS - 3, color=INK, ha='center', va='center')
    save(fig, 'conveyor_task.png')


def tilt_task():
    """読み 80: こぼさずに運ぶ（読み 74 の旋回 90°・15 kg に、運び始めの向きから 30° を超えて傾いたらこぼれたとする制約）。"""
    F, cA, cB, r0, B, A = _carry_poses()
    FS = 22
    fig, ax, bx = _variant_fig(FS)
    ax.set_title('上から見た図', fontsize=FS, color=INK, pad=6)
    _top_arm(F, ax, cA, r0, alpha=0.28)
    _top_arm(F, ax, cB, r0)
    tA, tB = np.arctan2(A[1], A[0]), np.arctan2(B[1], B[0])
    _arc(ax, 0.98, tA - 0.05, tB + 0.05, ACCENT)
    ax.text(1.05, 0.0, '旋回 90°', fontsize=FS, color=ACCENT, fontweight='bold', ha='left', va='center')
    for P, al in ((A, 0.35), (B, 1.0)):
        ax.add_patch(Rectangle((P[0] - 0.08, P[1] - 0.08), 0.16, 0.16, fc='#2f6fb3', ec='none', alpha=al, zorder=6))
    ax.text(B[0] - 0.12, B[1] - 0.03, '水 15 kg', fontsize=FS - 4, color=INK, fontweight='bold', ha='right', va='center', zorder=7)
    ax.text(A[0] + 0.02, A[1] + 0.13, 'A（運び始め）', fontsize=FS, color=INK, ha='center', va='bottom')
    ax.text(B[0] + 0.02, B[1] - 0.13, 'B（ここで止める）', fontsize=FS, color=INK, ha='center', va='top', fontweight='bold')
    ax.text(-0.13, -0.16, '肩の軸', fontsize=FS - 4, color=MUTED, ha='center', va='top')
    ax.set_xlim(-0.35, 1.45); ax.set_ylim(-0.95, 0.95)
    ax.set_aspect('equal'); ax.set_axis_off()
    # 右: 容器（内径 30 cm・高さ 30 cm、15 kg の水で深さ 21.2 cm）を、運び始めの向きと 30° 傾けた向きで
    bx.set_title('こぼれたとする傾き', fontsize=FS, color=INK, pad=6)
    R, H = 0.15, 0.30
    h = 0.015 / (np.pi * R ** 2)
    th = np.radians(TILT_DEG)
    assert abs(np.degrees(np.arctan((H - h) / R)) - TILT_DEG) < 1.0, h        # 水面が縁に届く傾き ≈ 30°
    from matplotlib.patches import Polygon as _Poly

    def cup(ox, ang, water):
        c, s = np.cos(ang), np.sin(ang)
        rot = lambda p: np.array([ox + c * p[0] - s * p[1], c * p[1] + s * p[0]])
        bx.add_patch(_Poly([rot(p) for p in water], closed=True, fc='#9cc3ea', ec='none', zorder=2))
        wall = [rot(p) for p in [(-R, H), (-R, 0), (R, 0), (R, H)]]
        bx.plot([p[0] for p in wall], [p[1] for p in wall], color=INK, lw=3, zorder=3)
        return rot
    cup(0.0, 0.0, [(-R, 0), (R, 0), (R, h), (-R, h)])
    t = np.tan(th)
    rot = cup(0.62, th, [(-R, 0), (R, 0), (R, h - R * t), (-R, h + R * t)])
    lo = rot((-R, H))
    bx.plot([lo[0] - 0.06, lo[0] + 0.36], [lo[1], lo[1]], color=NG, lw=1.5, ls=':', zorder=4)
    bx.text(lo[0] + 0.40, lo[1], '水面が\n縁に届く', fontsize=FS - 4, color=NG, ha='left', va='center', linespacing=1.1)
    # 傾きの角度（運び始めの向き＝鉛直から 30°）
    base = rot((0, 0))
    bx.plot([base[0], base[0]], [base[1], base[1] + 0.42], color=MUTED, lw=1.5, ls='--')
    ax_dir = rot((0, 0.42)) - base
    bx.plot([base[0], base[0] + ax_dir[0]], [base[1], base[1] + ax_dir[1]], color=MUTED, lw=1.5, ls='--')
    tt = np.linspace(np.pi / 2, np.pi / 2 + th, 30)
    bx.plot(base[0] + 0.36 * np.cos(tt), base[1] + 0.36 * np.sin(tt), color=NG, lw=2.5)
    bx.text(base[0] - 0.06, base[1] + 0.44, '30°', fontsize=FS, color=NG, ha='center', va='bottom', fontweight='bold')
    bx.text(0.0, -0.13, '運び始めの向き', fontsize=FS - 4, color=INK, ha='center', va='top')
    bx.text(0.0, -0.20, '内径 30 cm・高さ 30 cm\n水 15 kg で深さ 21 cm', fontsize=FS - 6, color=MUTED, ha='center', va='top', linespacing=1.2)
    bx.text(base[0] + 0.0, -0.13, '30° を超えたら\nこぼれたとして終える', fontsize=FS - 4, color=NG, ha='center', va='top', linespacing=1.2)
    bx.set_xlim(-0.25, 1.20); bx.set_ylim(-0.42, 0.62)
    bx.set_aspect('equal'); bx.set_axis_off()
    fig.text(0.5, 0.035, '合格：5 回とも 30° を超えずに B に止まり、最後の 1 秒間ずっと B から 35.5 mm 以内にある',
             fontsize=FS - 3, color=INK, ha='center', va='center')
    fig.text(0.75, 0.115, '水の揺れは計算しない', fontsize=FS - 6, color=MUTED, ha='center', va='center')
    save(fig, 'tilt_task.png')


def wall_task():
    """読み 82: 仕切りを越えて運ぶ（A と B の間に、運ぶ高さより高い仮想の仕切り。腕を止めず、腕の太さを含めた食い込みで判定）。"""
    F, cA, cB, r0, B, A = _carry_poses()
    x0, y0, z0, x1, y1, z1 = WALL
    FS = 22
    fig, ax, bx = _variant_fig(FS)
    ax.set_title('上から見た図', fontsize=FS, color=INK, pad=6)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc='#b5835a', ec='#7a5230', lw=1.5, zorder=2))
    _top_arm(F, ax, cA, r0, alpha=0.28)
    _top_arm(F, ax, cB, r0)
    tA, tB = np.arctan2(A[1], A[0]), np.arctan2(B[1], B[0])
    _arc(ax, 1.45, tA - 0.15, tB + 0.2, ACCENT)
    ax.text(1.52, 0.0, '旋回 90°', fontsize=FS - 2, color=ACCENT, fontweight='bold', ha='left', va='center')
    for P, al in ((A, 0.35), (B, 1.0)):
        ax.add_patch(Rectangle((P[0] - 0.08, P[1] - 0.08), 0.16, 0.16, fc='#374151', ec='none', alpha=al, zorder=6))
    ax.text(B[0] - 0.12, B[1] - 0.03, '荷物 15 kg', fontsize=FS - 4, color=INK, fontweight='bold', ha='right', va='center', zorder=7)
    ax.text(A[0] + 0.02, A[1] + 0.13, 'A（運び始め）', fontsize=FS, color=INK, ha='center', va='bottom')
    ax.text(B[0] + 0.02, B[1] - 0.13, 'B（ここで止める）', fontsize=FS, color=INK, ha='center', va='top', fontweight='bold')
    ax.text(0.45, 0.06, '仕切り\n長さ 1.0 m\n厚さ 5 cm', fontsize=FS - 4, color='#7a5230', ha='left', va='bottom', fontweight='bold', linespacing=1.15)
    ax.set_xlim(-0.35, 2.0); ax.set_ylim(-1.05, 1.05)
    ax.set_aspect('equal'); ax.set_axis_off()
    # 右: 仕切りの正面から（x–z）。腕は仕切りの手前（B の側）にあり、運ぶ高さ 0.8 m は仕切りの高さ 1.0 m より低い
    bx.set_title('仕切りの正面から見た図', fontsize=FS, color=INK, pad=6)
    bx.plot([-0.3, 1.35], [0, 0], color='#9ca3af', lw=2)
    rp = r0
    F.capsule(bx, (0, rp), np.array([0.0, cB[0][1][2]]), rp, '#8c8f9a')
    for (a_, b_, r), c in zip(cB[1:], F.LINK_COLORS):
        F.capsule(bx, np.array([a_[0], a_[2]]), np.array([b_[0], b_[2]]), r, c)
    bx.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fc='#b5835a', ec='#7a5230', lw=1.5, alpha=0.35, zorder=0))
    tip = cB[-1][1]
    bx.add_patch(Rectangle((tip[0] - 0.08, tip[2] - 0.08), 0.16, 0.16, fc='#374151', ec='none', zorder=6))
    xd = 1.24
    bx.annotate('', xy=(xd, 0), xytext=(xd, z1), arrowprops=dict(arrowstyle='<->', color='#7a5230', lw=1.8))
    bx.text(xd + 0.03, z1 * 0.62, '1.0 m', fontsize=FS - 2, color='#7a5230', ha='left', va='center', fontweight='bold')
    bx.plot([tip[0] + 0.09, 1.08], [tip[2], tip[2]], color=MUTED, lw=1, ls=':')
    bx.annotate('', xy=(1.08, 0), xytext=(1.08, tip[2]), arrowprops=dict(arrowstyle='<->', color=MUTED, lw=1.6))
    bx.text(1.05, tip[2] * 0.4, '0.8 m', fontsize=FS - 4, color=MUTED, ha='right', va='center')
    bx.text(0.65, 1.05, '腕を止めない仮想の仕切り（肩の軸から 15 cm 離す）\n腕の太さを含めた食い込みの深さを測る', fontsize=FS - 5, color=INK, ha='center', va='bottom', linespacing=1.2)
    bx.set_xlim(-0.3, 1.45); bx.set_ylim(-0.08, 1.35)
    bx.set_aspect('equal'); bx.set_axis_off()
    fig.text(0.5, 0.035, '合格：5 回とも仕切りへの食い込みが 0 のまま B に止まり、最後の 1 秒間ずっと B から 35.5 mm 以内にある',
             fontsize=FS - 3, color=INK, ha='center', va='center')
    save(fig, 'wall_task.png')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    if sys.argv[1:]:                     # 名前を渡したら、その図だけ（2026-12-07）
        for name in sys.argv[1:]:
            globals()[name]()
        sys.exit(0)
    crops()
    alloc_pair()
    eval_questions()
    three_layers()
    closed_loop()
    schedule()
    advice_panels()
    ranking_forms()
    pair_forms()
    ranking_bands()
    freeze_bands()
    payload_side()
    task_motion()
    arm3_forms()
