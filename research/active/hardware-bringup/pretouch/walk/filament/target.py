"""A4 landscape calibration sheet, all physical dimensions in mm."""
import math
import os
import sys
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


def sheet(path, regular, bold):
    pdfmetrics.registerFont(TTFont("CN", regular, subfontIndex=0))
    pdfmetrics.registerFont(TTFont("CNB", bold, subfontIndex=0))
    c = Canvas(str(path), pagesize=(297 * mm, 210 * mm), invariant=1)
    c.setTitle("BlindAssist 双点横移标靶")
    c.setAuthor("BlindAssist")
    ink, cool, pale, accent = "#122B38", "#506975", "#92A8B1", "#00645E"

    def text(x, y, label, size, face="CN", color=ink, align="left", limit=None):
        if limit and pdfmetrics.stringWidth(label, face, size) > limit * mm:
            raise ValueError("Text overflow " + label)
        c.setFillColor(HexColor(color))
        c.setFont(face, size)
        printer = {"left": c.drawString, "right": c.drawRightString,
                   "center": c.drawCentredString}[align]
        printer(x * mm, (210 - y) * mm, label)

    def line(x, y, a, b, color=pale, thickness=.18):
        c.setLineWidth(thickness * mm)
        c.setStrokeColor(HexColor(color))
        c.line(x * mm, (210 - y) * mm, a * mm, (210 - b) * mm)

    def disk(x, y, radius, value):
        c.setFillGray(value)
        c.circle(x * mm, (210 - y) * mm, radius * mm, stroke=0, fill=1)

    # Ruler. Its two outer ticks are centred exactly 100 mm apart.
    text(12, 10.4, "BLINDASSIST    /    OPTICAL BENCH     01", 8, "Helvetica-Bold", accent)
    text(12, 20.5, "双点横移标靶", 20, "CNB")
    text(64, 20.1, "每次只展示一组双点", 9, "CN", cool)
    text(182, 10.4, "打印校验尺", 8, "CNB", accent)
    text(282, 10.4, "A4    /    100%", 8, "Helvetica-Bold", accent, "right")
    line(182, 17, 282, 17, ink, .25)
    for k in range(101):
        size = 3.2 if k % 10 == 0 else 2.1 if k % 5 == 0 else 1.0
        line(182 + k, 17 - size, 182 + k, 17, ink, .20 if k % 10 == 0 else .11)
    for k, label in ((0, "0"), (50, "50"), (100, "100 mm")):
        text(182 + k, 21.2, label, 7.5, "Helvetica", cool, "center")
    line(12, 25, 285, 25, ink, .28)
    xs = (73.5, 223.5)
    hints = [
        ("打印", "选择实际大小", "核对上方 100 mm 刻度"),
        ("裁下", "沿角标裁下完整纸条", "先用白芯 9 mm 的一条"),
        ("放置", "纸条水平，黑环面向下", "距上视镜头约 27 cm"),
        ("移动", "参照第 2 页的转轴", "分开测平移与转头"),
    ]
    for k, d in enumerate((6, 9, 12, 15)):
        y = 47 + k * 38
        color = accent if d == 9 else ink
        text(12, y - 5.2, "0" + str(k + 1) + "   /   白芯", 8, "CNB", color)
        text(12, y + 4.7, str(d), 23, "Helvetica-Bold", color)
        unit_x = 14 + pdfmetrics.stringWidth(str(d), "Helvetica-Bold", 23) / mm
        text(unit_x, y + 4.7, "mm", 9, "Helvetica", color)
        text(12, y + 10.5, f"外径 {d * 2} mm", 8, "CN", cool)
        # Crop marks do not enter the active area or mimic a third spot.
        for x, sign in ((51, -1), (246, 1)):
            for side in (-1, 1):
                edge = y + side * 17.5
                line(x, edge, x + sign * 4, edge)
                line(x, edge, x, edge - side * 3)
        for side in (-1, 1):
            line(148.5, y + side * 17.5, 148.5, y + side * 16.2)
        for x in xs:
            disk(x, y, d, 0)
            disk(x, y, d / 2, 1)
        title, a, b = hints[k]
        text(253, y - 4, title, 10, "CNB", accent)
        for i, label in enumerate([a, b]):
            text(253, y + 2.8 + 5 * i, label, 7.8, "CN", cool, limit=33)
    for x in xs:
        line(x, 181, x, 185.5, cool, .22)
    line(xs[0], 183.25, 129, 183.25, cool)
    line(168, 183.25, xs[1], 183.25, cool)
    text(148.5, 184.4, "圆心间距 150 mm", 9, "CNB", ink, "center")
    line(12, 191.5, 285, 191.5)
    text(12, 198.5, "台架用途", 8, "CNB", accent)
    text(31, 198.5, "平移和转动分开测。记录图中每个白芯的直径、双点是否都在画面内，以及估计横移与刻度的差值。", 8, "CN", cool)
    text(285, 198.5, "01   /   02", 8, "Helvetica-Bold", cool, "right")
    c.showPage()

    # Top face of a separate carrier. The two marks are on its underside.
    # Rotating the pair about its own midpoint would offset the estimate
    # by 105*sin(yaw) mm. Align the ruler at the fixed pivot instead.
    text(12, 10.4, "BLINDASSIST    /    OPTICAL BENCH     02", 8, "Helvetica-Bold", accent)
    text(12, 20.5, "模拟头部转轴", 20, "CNB")
    text(65, 20.1, "俯视图     /     让印字的一面朝上，镜头从下方向上看", 9, "CN", cool)
    text(285, 10.4, "A4    /    100%", 8, "Helvetica-Bold", accent, "right")
    text(285, 20.1, "单面打印两页", 9, "CNB", ink, "right")
    line(12, 25, 285, 25, ink, .28)

    left, top, right, bottom = 51, 35, 246, 175
    mid, strip, pivot = 148.5, top + 17.5, bottom - 17.5
    assert pivot - strip == 105 and right - left == 195
    line(left, top, right, top, ink, .3)
    line(left, top, left, bottom, ink, .3)
    line(right, top, right, bottom, ink, .3)
    line(left, bottom, right, bottom, ink, .3)
    text(mid, 32, "前方", 8, "CNB", accent, "center")
    text(mid, 50.9, "纸条贴在背面，齐上沿和两侧", 10.5, "CNB", ink, "center")
    text(mid, 58.5, "195 × 35 mm", 9, "Helvetica", cool, "center")
    for x in xs:
        line(x - 5, strip, x + 5, strip)
        line(x, strip - 5, x, strip + 5)
        c.setLineWidth(.22 * mm)
        c.setStrokeColor(HexColor(cool))
        c.circle(x * mm, (210 - strip) * mm, 9 * mm, fill=0, stroke=1)
    line(left, 70, right, 70, cool, .2)
    for x in (mid, left + 1, right - 1):
        line(x, top, x, top + 2, accent, .4)
    for y in (strip, pivot):
        line(right - 12, y, right + 7, y, cool, .18)
        line(right + 5.5, y - 1, right + 7.5, y + 1, cool, .25)
    line(right + 6.5, strip, right + 6.5, pivot, cool, .18)
    text(256, 102.3, "105 mm", 11, "Helvetica-Bold", accent)
    text(256, 109, "转轴到双点连线", 8, "CN", cool)

    def radial(deg, radius):
        a = math.radians(deg)
        return mid + radius * math.sin(a), pivot - radius * math.cos(a)

    for i in range(-30, 31):
        a, b = radial(i, 63), radial(i, 63 + (4 if i % 5 == 0 else 1.8))
        line(*a, *b, cool, .25 if i % 5 == 0 else .12)
        if i < 30:
            line(*a, *radial(i + 1, 63), cool, .18)
    for deg, label in [(-25, "25°"), (0, "0°"), (25, "25°")]:
        line(mid, pivot, *radial(deg, 67), accent, .37)
        x, y = radial(deg, 73)
        text(x, y + 1, label, 10, "Helvetica-Bold", accent, "center")
    line(mid - 8, pivot, mid + 8, pivot, ink, .3)
    line(mid, pivot - 8, mid, pivot + 8, ink, .3)
    c.setStrokeColor(HexColor(ink))
    c.circle(mid * mm, (210 - pivot) * mm, 3 * mm, fill=0, stroke=1)
    text(mid, 171, "头中心   /   固定转轴", 9, "CNB", ink, "center")
    for x, number, title, a, b in [
            (60, "01", "做底板", "按外框裁 195 × 140 mm 硬纸板。", "正面贴本图，反面朝下贴双点。"),
            (190, "02", "只转头", "转轴对准固定中心，保持水平。", "让三条线轮流对齐同一前向线。"),
            (60, "03", "只平移", "下方刻度条固定在支架上。", "不转动，转轴左右移 4、8 cm。"),
            (190, "04", "看读数", "只转时估计横移应接近零。", "平移时比较读数与刻度之差。")]:
        y = 91 if number in ("01", "02") else 137
        text(x, y, number, 10, "Helvetica-Bold", accent)
        text(x + 7, y, title, 10, "CNB", ink)
        text(x, y + 7.5, a, 8, "CN", cool, limit=51)
        text(x, y + 13.5, b, 8, "CN", cool, limit=51)
    line(left, 182, right, 182)
    text(12, 191.5, "平移刻度条", 9, "CNB", accent)
    text(12, 197.3, "沿上方细线裁下", 8, "CN", cool)
    line(mid - 80, 193, mid + 80, 193, ink, .25)
    for k in range(-80, 81):
        size = 5 if k % 40 == 0 else 3 if k % 10 == 0 else 1
        line(mid + k, 193 - size, mid + k, 193, ink, .3 if k % 40 == 0 else .14)
        if k % 40 == 0:
            text(mid + k, 198.4, "0" if not k else f"{k:+d} mm", 8, "Helvetica-Bold", cool, "center")
    text(285, 198.5, "02   /   02", 8, "Helvetica-Bold", cool, "right")
    c.showPage()
    c.save()


if __name__ == "__main__":
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    destination = Path(sys.argv[1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    pair = sys.argv[2:] or [str(fonts / "msyh.ttc"), str(fonts / "msyhbd.ttc")]
    sheet(destination, *pair)
