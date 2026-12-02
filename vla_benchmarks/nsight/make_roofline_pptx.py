"""Editable (native PowerPoint) roofline chart for the π0.5 action expert.
Run with python-pptx:  python make_roofline_pptx.py  → figures/roofline_action_expert.pptx"""
import copy
from lxml import etree
from pptx import Presentation
from pptx.chart.data import XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.util import Emu, Pt, Inches

BW, P16, P32 = 1.792, 209.0, 105.0
RIDGE = P16 / BW
OI, P_WALL, P_BUSY = 28.3, 3.66, 13.6
P_ROOF = OI * BW
INK, INK2, GREY, BLUE = "191919", "666666", "B3B3B3", "257DE0"
FONT = "Pretendard"

# (name, points, kind, color, extra)
SERIES = [
    ("Roofline (bf16 Tensor · DRAM)", [(1, BW), (RIDGE, P16), (3000, P16)], "line", INK, dict(w=2.25)),
    ("fp32 천장", [(P32 / BW, P32), (3000, P32)], "line", INK2, dict(w=1.0, dash=MSO_LINE_DASH_STYLE.DASH)),
    ("Ridge", [(RIDGE, 0.5), (RIDGE, 500)], "line", GREY, dict(w=0.75, dash=MSO_LINE_DASH_STYLE.ROUND_DOT)),
    ("AE 개선 여지", [(OI, P_WALL), (OI, P_ROOF)], "line", BLUE, dict(w=1.25, dash=MSO_LINE_DASH_STYLE.ROUND_DOT)),
    ("메모리 천장 @ OI 28", [(OI, P_ROOF)], "pt", INK, dict(fill=False, size=8,
        label=f"메모리 천장 @ OI 28 : {P_ROOF:.0f} TFLOP/s", pos=XL_LABEL_POSITION.LEFT)),
    ("커널 실행 시간만", [(OI, P_BUSY)], "pt", BLUE, dict(fill=False, size=10,
        label=f"커널 실행 시간만 : {P_BUSY:.1f} TFLOP/s (×{P_BUSY/P_WALL:.1f})", pos=XL_LABEL_POSITION.LEFT)),
    ("Action expert 실측", [(OI, P_WALL)], "pt", BLUE, dict(fill=True, size=11,
        label=f"Action expert ×10 실측 : {P_WALL:.1f} TFLOP/s · OI 28 (GPU idle 73 % 포함)", pos=XL_LABEL_POSITION.LEFT, bold=True)),
    ("Vision", [(119, 18.2)], "pt", GREY, dict(fill=True, size=8, label="Vision", pos=XL_LABEL_POSITION.RIGHT)),
    ("Prefix", [(374, 142.3)], "pt", GREY, dict(fill=True, size=8, label="Prefix", pos=XL_LABEL_POSITION.BELOW)),
]

prs = Presentation()
prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
s = prs.slides.add_slide(prs.slide_layouts[6])

def textbox(x, y, w, h, text, size, color=INK, bold=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    r = tf.paragraphs[0].add_run(); r.text = text
    r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT
    r.font.color.rgb = RGBColor.from_string(color)
    return tb

textbox(0.6, 0.3, 12, 0.6, "π0.5 Action expert — stage-level Roofline (RTX 5090 · eager · 추론 1회차)", 22, bold=True)

cd = XyChartData()
for name, pts, *_ in SERIES:
    ser = cd.add_series(name)
    for x, y in pts: ser.add_data_point(x, y)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(0.6), Inches(1.0), Inches(12.1), Inches(5.6), cd)
ch = gf.chart
ch.has_legend = False
ch.font.name, ch.font.size = FONT, Pt(12)

for plot_ser, (name, pts, kind, col, ex) in zip(ch.plots[0].series, SERIES):
    plot_ser.smooth = False
    ln = plot_ser.format.line
    if kind == "line":
        ln.color.rgb = RGBColor.from_string(col); ln.width = Pt(ex["w"])
        if "dash" in ex: ln.dash_style = ex["dash"]
        plot_ser.marker.style = XL_MARKER_STYLE.NONE
    else:
        ln.fill.background()                       # no connecting line
        m = plot_ser.marker; m.style = XL_MARKER_STYLE.CIRCLE; m.size = ex["size"]
        m.format.line.color.rgb = RGBColor.from_string(col if not ex["fill"] else "FFFFFF")
        m.format.line.width = Pt(2 if not ex["fill"] else 1.5)
        if ex["fill"]:
            m.format.fill.solid(); m.format.fill.fore_color.rgb = RGBColor.from_string(col)
        else:
            m.format.fill.solid(); m.format.fill.fore_color.rgb = RGBColor.from_string("FFFFFF")
        dl = plot_ser.points[0].data_label
        dl.position = ex["pos"]
        tf = dl.text_frame; r = tf.paragraphs[0].add_run(); r.text = ex["label"]
        r.font.size, r.font.name = Pt(12 if ex.get("bold") else 11), FONT
        r.font.bold = bool(ex.get("bold"))
        r.font.color.rgb = RGBColor.from_string(INK if col != GREY else INK2)

def setup_axis(ax, lo, hi, title):
    ax.minimum_scale, ax.maximum_scale = lo, hi
    scaling = ax._element.find("{http://schemas.openxmlformats.org/drawingml/2006/chart}scaling")
    lb = etree.SubElement(scaling, "{http://schemas.openxmlformats.org/drawingml/2006/chart}logBase"); lb.set("val", "10")
    scaling.remove(lb); scaling.insert(0, lb)        # logBase must be first child
    ax.has_major_gridlines = True
    ax.major_gridlines.format.line.color.rgb = RGBColor.from_string("E6E6E6")
    ax.major_gridlines.format.line.width = Pt(0.75)
    ax.format.line.color.rgb = RGBColor.from_string(INK2)
    ax.tick_labels.font.size, ax.tick_labels.font.name = Pt(12), FONT
    ax.tick_labels.font.color.rgb = RGBColor.from_string(INK2)
    ax.has_title = True
    r = ax.axis_title.text_frame.paragraphs[0].add_run(); r.text = title
    r.font.size, r.font.name, r.font.bold = Pt(13), FONT, False
    r.font.color.rgb = RGBColor.from_string(INK)

setup_axis(ch.category_axis, 1, 3000, "연산 강도 Operational intensity (FLOP / DRAM byte)")
setup_axis(ch.value_axis, 0.5, 500, "성능 Performance (TFLOP/s)")
ch.value_axis.tick_labels.number_format = "General"; ch.value_axis.tick_labels.number_format_is_linked = False
ch.category_axis.tick_labels.number_format = "General"; ch.category_axis.tick_labels.number_format_is_linked = False

# roof / ridge labels as text boxes (편집 가능)
textbox(9.3, 1.25, 3.2, 0.35, "bf16 Tensor ~209 TFLOP/s", 11)
textbox(9.3, 2.3, 3.2, 0.35, "fp32 ~105 TFLOP/s", 10, INK2)
textbox(7.75, 5.75, 2.5, 0.35, f"ridge ≈ {RIDGE:.0f} FLOP/B", 10, INK2)
textbox(0.6, 6.75, 12, 0.3, "FLOP: PyTorch FlopCounterMode · Byte: nsys GPU metrics DRAM % × 1,792 GB/s · 시간: nsys GPU projection · 천장값은 스펙 근사", 9, INK2)

out = "vla_benchmarks/nsight/figures/roofline_action_expert.pptx"
prs.save(out); print(out)
