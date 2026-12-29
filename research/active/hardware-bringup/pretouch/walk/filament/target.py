"""A4 landscape calibration sheet, all physical dimensions in mm."""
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
        ("移动", "向两侧各平移 4、8 cm", "再绕中点转动 25°"),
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
    text(285, 198.5, "01   /   01", 8, "Helvetica-Bold", cool, "right")
    c.showPage()
    c.save()


if __name__ == "__main__":
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    destination = Path(sys.argv[1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    pair = sys.argv[2:] or [str(fonts / "msyh.ttc"), str(fonts / "msyhbd.ttc")]
    sheet(destination, *pair)
