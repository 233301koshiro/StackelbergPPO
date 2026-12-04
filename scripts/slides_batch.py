"""Google スライドへ Slides コネクタ（batchUpdate）で書き込む要求を組み立てる道具（2026-12-04、予備審査_秋田_先生指摘版で使った）。

使い方: 各回の生成スクリプトで `from slides_batch import *` し、shape/box/line/text/replace_text/ra/script で
グローバルの R に要求を積み、`json.dump(clean(R), ...)` で書き出して update_presentation に渡す。
書き込みは毎回 read で取った revisionId を writeControl.requiredRevisionId に付けて守る。

踏んだ罠（docs/研究応用/執筆/スライドの作り方.md §7 にも書いた）:
- コネクタで作った図形は基準の大きさが 3,000,000 EMU に直される。後から大きさを変えるときは
  比ではなく `tf()`（scale = インチ × 914400 / 3e6 の絶対値）で置く。
- objectId は 5〜50 字。4 字以下が 1 つでもあると batch 全体が通らない（何も当たらない）。
- 1 回の要求は大きすぎると通らない（66 KB で失敗した）。帯のような繰り返しは 1 つの文字の箱にまとめる。
- API の画像とユーザーの画面では字の幅が違う。箱は字に対して 1 割ほど余裕を持たせる。
- fontFamily を指定するとテーマのフォントから外れるので、書き出す前に clean() で落とす。
- 原稿の (N) 秒は script() が「空白と改行を除いた字数 ÷ 6.8」で付ける。
"""
import json, sys

EMU = 914400


def rgb(h):
    h = h.lstrip('#')
    return {"red": int(h[0:2], 16) / 255, "green": int(h[2:4], 16) / 255, "blue": int(h[4:6], 16) / 255}


BLACK = {"red": 0, "green": 0, "blue": 0}
R = []


def shape(oid, page, typ, x, y, w, h, fill=None, outline=None, weight=1.0, dash=None, nooutline=False):
    R.append({"createShape": {"objectId": oid, "shapeType": typ, "elementProperties": {
        "pageObjectId": page,
        "size": {"width": {"magnitude": w * EMU, "unit": "EMU"}, "height": {"magnitude": h * EMU, "unit": "EMU"}},
        "transform": {"scaleX": 1, "scaleY": 1, "translateX": x * EMU, "translateY": y * EMU, "unit": "EMU"}}}})
    props, fields = {}, []
    if fill:
        props["shapeBackgroundFill"] = {"solidFill": {"color": {"rgbColor": rgb(fill)}}}
        fields.append("shapeBackgroundFill.solidFill.color")
    elif typ != "TEXT_BOX":
        props["shapeBackgroundFill"] = {"propertyState": "NOT_RENDERED"}
        fields.append("shapeBackgroundFill.propertyState")
    if nooutline:
        props["outline"] = {"propertyState": "NOT_RENDERED"}
        fields.append("outline.propertyState")
    elif outline:
        props["outline"] = {"outlineFill": {"solidFill": {"color": {"rgbColor": rgb(outline)}}},
                            "weight": {"magnitude": weight, "unit": "PT"}}
        fields += ["outline.outlineFill.solidFill.color", "outline.weight"]
        if dash:
            props["outline"]["dashStyle"] = dash
            fields.append("outline.dashStyle")
    if fields:
        R.append({"updateShapeProperties": {"objectId": oid, "shapeProperties": props, "fields": ",".join(fields)}})


def text(oid, runs, align="START", valign=None, size=16):
    """runs: [(文字, {bold, color, size})]。全体を黒・Arial にしてから run ごとに上書き。"""
    full = "".join(r[0] for r in runs)
    R.append({"insertText": {"objectId": oid, "text": full, "insertionIndex": 0}})
    R.append({"updateTextStyle": {"objectId": oid, "textRange": {"type": "ALL"},
                                  "style": {"fontFamily": "Arial", "fontSize": {"magnitude": size, "unit": "PT"},
                                            "bold": False,
                                            "foregroundColor": {"opaqueColor": {"rgbColor": BLACK}}},
                                  "fields": "fontFamily,fontSize,bold,foregroundColor"}})
    i = 0
    for t, st in runs:
        n = len(t)
        if n and st:
            s, f = {}, []
            if "bold" in st:
                s["bold"] = st["bold"]; f.append("bold")
            if "color" in st:
                s["foregroundColor"] = {"opaqueColor": {"rgbColor": rgb(st["color"])}}; f.append("foregroundColor")
            if "size" in st:
                s["fontSize"] = {"magnitude": st["size"], "unit": "PT"}; f.append("fontSize")
            R.append({"updateTextStyle": {"objectId": oid, "textRange": {"type": "FIXED_RANGE", "startIndex": i, "endIndex": i + n},
                                          "style": s, "fields": ",".join(f)}})
        i += n
    R.append({"updateParagraphStyle": {"objectId": oid, "textRange": {"type": "ALL"},
                                       "style": {"alignment": align}, "fields": "alignment"}})
    if valign:
        R.append({"updateShapeProperties": {"objectId": oid, "shapeProperties": {"contentAlignment": valign},
                                            "fields": "contentAlignment"}})


def box(oid, page, x, y, w, h, runs, size=16, align="CENTER", valign="MIDDLE", typ="TEXT_BOX", **kw):
    shape(oid, page, typ, x, y, w, h, **kw)
    text(oid, runs, align=align, valign=valign, size=size)


def line(oid, page, x1, y1, x2, y2, color="#666666", weight=1.5, start=None, end=None, dash=None):
    x, y = min(x1, x2), min(y1, y2)
    w, h = abs(x2 - x1), abs(y2 - y1)
    R.append({"createLine": {"objectId": oid, "category": "STRAIGHT", "elementProperties": {
        "pageObjectId": page,
        "size": {"width": {"magnitude": max(w, 0.0001) * EMU, "unit": "EMU"}, "height": {"magnitude": max(h, 0.0001) * EMU, "unit": "EMU"}},
        "transform": {"scaleX": 1, "scaleY": 1, "translateX": x * EMU, "translateY": y * EMU, "unit": "EMU"}}}})
    lp = {"lineFill": {"solidFill": {"color": {"rgbColor": rgb(color)}}}, "weight": {"magnitude": weight, "unit": "PT"}}
    f = ["lineFill.solidFill.color", "weight"]
    if start:
        lp["startArrow"] = start; f.append("startArrow")
    if end:
        lp["endArrow"] = end; f.append("endArrow")
    if dash:
        lp["dashStyle"] = dash; f.append("dashStyle")
    R.append({"updateLineProperties": {"objectId": oid, "lineProperties": lp, "fields": ",".join(f)}})


def replace_text(oid, new, start=0, end=None):
    """notes など。[start,end) を消して new を入れる。end=None なら ALL。"""
    if end is None:
        R.append({"deleteText": {"objectId": oid, "textRange": {"type": "ALL"}}})
    else:
        R.append({"deleteText": {"objectId": oid, "textRange": {"type": "FIXED_RANGE", "startIndex": start, "endIndex": end}}})
    R.append({"insertText": {"objectId": oid, "text": new, "insertionIndex": start}})


def script(s):
    """原稿に (秒) を付ける。字数は空白・改行を除き 6.8 字/秒。"""
    n = len(s.replace(" ", "").replace("\u000b", "").replace("　", ""))
    return s + f"({round(n / 6.8)})"


def ra(page, old, new):
    R.append({"replaceAllText": {"containsText": {"text": old, "matchCase": True}, "replaceText": new, "pageObjectIds": [page]}})


GREY_FILL, GREY_LINE, ARROW_GREY = "#F2F2F2", "#999999", "#8C8C8C"
BROWN = "#8B5A2B"
RED = "#FF0000"
TAG = {"入力": "#1A73E8", "関節": "#F57C00", "寸法": "#D81B60", "評価": "#7B1FA2"}


E_IN = 914400
K_3M = E_IN / 3e6


def tf(oid, x, y, w, h):
    """コネクタで作った図形（基準 3,000,000 EMU）を、インチで絶対の位置と大きさに置く。"""
    R.append({"updatePageElementTransform": {"objectId": oid, "applyMode": "ABSOLUTE", "transform": {
        "scaleX": round(w * K_3M, 5), "scaleY": round(h * K_3M, 5), "shearX": 0, "shearY": 0,
        "translateX": round(x * E_IN), "translateY": round(y * E_IN), "unit": "EMU"}}})


def clean(o):
    """書き出す前に fontFamily を落とし、小数を丸める（テーマのフォントを保つ）。"""
    if isinstance(o, float): return round(o, 4)
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items() if k != "fontFamily"}
    if isinstance(o, list): return [clean(v) for v in o]
    if isinstance(o, str): return o.replace("fontFamily,", "")
    return o
