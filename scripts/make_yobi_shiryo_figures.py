#!/usr/bin/env python3
"""新方針の予備審査資料（docs/研究応用/執筆/予備審査論文/新方針_予備審査資料.md）の図のうち、切り出しが要るものを作る（2026-11-20）。

方針（ユーザー 11-20「スライドをそのまま使いすぎ。スライドに使った図形などを対応させてほしいだけで、図とパワポで入れた文字まで
一緒に入れてほしいわけではない。文字だけのスライドは入れないほうがいいし、スライドの図を使ってほしいだけでスライドのスクショを
はってほしいわけではない」）: 資料の図は、スライドに貼った画像ファイルそのもの（使えそうな画像データ/ の元のファイル）を使う。
スライドの題・リード文・注記（スライドに打った文字）は入れない。文字だけのスライドには図を置かない。

元のファイルをそのまま使えないのは次の 2 種類で、これが作る:
  1. スライド 12（③ 適性判定）は全体図 sysflow_slide.png をスライド上で切り抜いて貼っている。同じ範囲（左 59.68 %・右 19.41 % を
     落とす。スライドの画像の cropProperties を 11-20 に読んだ値）で切る → sysflow_stage3.png
     ⚠️ 2026-11-27: 資料の図 4（③）はデッキの 12 枚目に合わせて横長の flow_wide_stage3.png（make_flow_detail_figs.py）に替えたので、
     sysflow_stage3.png は資料から使われていない（図 2 も flow_wide_stages1-2.png に替えた。ユーザー「スライド変えたから次の図も…」）
  2. スライド 13（④ 三層の診断）とスライド 15（評価項目）の図は、画像ではなく図形で組んである。スライドの画像（2000×1125 px）から
     図の段だけ（リード文の下端から、下の注記またはページ番号の上端まで。位置はスライドの図形の座標〔EMU〕から求めた）を切り出す
     → diagnosis_layers.png・eval_items.png
     スライドの画像は Google スライドのコネクタ（read_slide_page_thumbnail、WIDTH2000_PX）で Claude が取り出し、s13.png・s15.png
     の名前で置く（シェルからは取り出せない）。スライドを直したら、取り出し直してからこれを回し、資料の PDF を作り直す。

使い方:
    python3 scripts/make_yobi_shiryo_figures.py <s13.png と s15.png のディレクトリ>
    → docs/研究応用/執筆/使えそうな画像データ/予備審査資料/{sysflow_stage3,diagnosis_layers,eval_items}.png

2026-12-07: デッキ「予備審査_秋田_最終」から修論構成版の資料を作り直したときの切り出し（--final）。
図形で組んだ図（全体の流れ・診断の三層・評価項目）と、画像が元のファイルに無い図（目的の図・タスクの 2 場面・
Stackelberg PPO の位相の図〔原論文 [5] の図〕）を、枚の画像（WIDTH2000_PX、s05・s08・s11・s12・s14・s15.png）から
インチの座標（スライドは 10 × 5.625 in）で切る。リード文・題・下の段の帯・ページ番号は入れない。
    python3 scripts/make_yobi_shiryo_figures.py --final <s05〜s15.png のディレクトリ>
    → 予備審査資料/*_1207.png
"""
import sys
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / 'docs' / '研究応用' / '執筆' / '使えそうな画像データ'
OUT = IMG / '予備審査資料'
SLIDE_H_EMU = 5143500          # 16:9（幅 9144000 EMU）
PAD = 20

# スライド 12 の画像の cropProperties（11-20 に read_presentation で読んだ値）
STAGE3_CROP = dict(left=0.5968383, right=0.19405292)
# 図形で組んだ図の縦の範囲（EMU）
DIAGRAMS = {
    # g409ccd5bbe6_0_78（リード文）の下端 〜 yb_f11_note（下の注記）の上端
    # 12-04: 箱の文が下へ伸びたので、下端をページ番号（y 4917240）の上まで下げた（下の注記の図形は今の 13 枚目に無い）
    's13.png': ('diagnosis_layers.png', 748025 + 0.1666 * 3000000, 4900000),
    # yb_req_c（リード文）の下端 〜 ページ番号の上
    # 12-04: 結果② の箱が y ≈ 5.0e6 まで伸びたので、下端をそこまで下げ、右下のページ番号は白で消す（PAGE_NO）
    's15.png': ('eval_items.png', 777240 + 0.1524 * 3000000, 5040000),
}


# ページ番号の図形（右下、x 8532810〜・y 4917240〜 EMU）。切り出す範囲に入るときは白で消す
PAGE_NO = (8532810, 4917240)


# --final（2026-12-07、予備審査_秋田_最終）: 枚の画像 → (出力, 左, 上, 右, 下〔in〕, 白で消す矩形〔in〕のリスト)
FINAL = {
    's05.png': ('aim_1207.png', 0.3, 2.7, 9.95, 5.5, [(9.6, 5.35, 10.0, 5.625)]),    # 目的: 手描き → 提案システム → モデル
    's08.png': ('sysflow_1207.png', 0.0, 1.45, 10.0, 5.4, []),                        # システムフロー（④ から ② へ戻る線まで）
    's11.png': ('sppo_phase_1207.png', 6.0, 3.0, 9.95, 4.5, []),                      # 原論文 [5] の設計と制御の位相の図
    's12.png': ('diagnosis_layers_1207.png', 0.0, 1.35, 10.0, 5.05, []),              # 診断の三層（下の段の帯は入れない）
    's14.png': ('eval_items_1207.png', 0.0, 1.35, 10.0, 5.5, [(9.6, 5.35, 10.0, 5.625)]),  # 評価項目と結果の対応
    's15.png': ('task_scenes_1207.png', 0.1, 1.6, 9.9, 3.85, []),                     # 到達と押しの場面
}


def final(src: Path):
    for name, (dst, l, t, r, b, wipes) in FINAL.items():
        im = Image.open(src / name).convert('RGB')
        k = im.width / 10.0
        for wl, wt, wr, wb in wipes:
            im.paste((255, 255, 255), (round(wl * k), round(wt * k), round(wr * k), round(wb * k)))
        im = trim(im.crop((round(l * k), round(t * k), round(r * k), round(b * k))))
        im.save(OUT / dst, optimize=True)
        print(f'{name} → {dst}  {im.width}×{im.height}')


def trim(im: Image.Image) -> Image.Image:
    diff = ImageChops.difference(im, Image.new('RGB', im.size, 'white'))
    box = ImageChops.add(diff, diff, 2.0, -20).getbbox()
    if not box:
        return im
    l, t, r, b = box
    return im.crop((max(0, l - PAD), max(0, t - PAD), min(im.width, r + PAD), min(im.height, b + PAD)))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--final':
        OUT.mkdir(parents=True, exist_ok=True)
        return final(Path(sys.argv[2]))
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    flow = Image.open(IMG / 'スライド用' / 'sysflow_slide.png').convert('RGB')
    w, h = flow.size
    st3 = flow.crop((round(w * STAGE3_CROP['left']), 0, round(w * (1 - STAGE3_CROP['right'])), h))
    st3.save(OUT / 'sysflow_stage3.png', optimize=True)
    print(f'sysflow_slide.png → sysflow_stage3.png  {st3.width}×{st3.height}')
    for name, (dst, top, bottom) in DIAGRAMS.items():
        im = Image.open(src / name).convert('RGB')
        k = im.height / SLIDE_H_EMU
        if bottom > PAGE_NO[1]:
            im.paste((255, 255, 255), (round(PAGE_NO[0] * k), round(PAGE_NO[1] * k), im.width, im.height))
        im = trim(im.crop((0, round(top * k), im.width, round(bottom * k))))
        im.save(OUT / dst, optimize=True)
        print(f'{name} → {dst}  {im.width}×{im.height}')


if __name__ == '__main__':
    main()
