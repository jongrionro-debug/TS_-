import copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

INK, SUB, ACC, RED, LIGHT = RGBColor(0x11, 0x11, 0x11), RGBColor(0x66, 0x66, 0x66), RGBColor(0x2A, 0x78, 0xD6), RGBColor(0xD9, 0x3B, 0x2B), RGBColor(0xF2, 0xF5, 0xF9)
TABLE_STYLE = "{ACE6D67D-1850-4A69-B503-C5925C7B66CB}"


class Deck:
    def __init__(self, template):
        self.p = Presentation(template)
        # drop every slide of the template, keep masters/theme
        sldIdLst = self.p.slides._sldIdLst
        for sldId in list(sldIdLst):
            self.p.part.drop_rel(sldId.rId); sldIdLst.remove(sldId)
        self.blank = [l for l in self.p.slide_layouts if l.name == "BLANK"][0]
        self.n = 0

    def slide(self, title, section=None, subtitle=None, page=True, hidden=False):
        s = self.p.slides.add_slide(self.blank); self.n += 1
        if title:
            self.text(s, title, .5, .31, 9.0, .56, 21, bold=True)
        if section:
            self.text(s, section, 6.5, .06, 3.0, .27, 10, bold=True, color=ACC, align=PP_ALIGN.RIGHT)
        if subtitle:
            self.text(s, subtitle, .5, .84, 9.0, .3, 12, color=SUB)
        if page:
            self.text(s, str(self.n), 9.14, 5.23, .31, .18, 8, color=SUB, align=PP_ALIGN.RIGHT)
        if hidden:
            s._element.set("show", "0")
        return s

    def text(self, s, txt, x, y, w, h, size=14, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=None):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(.05); tf.margin_top = tf.margin_bottom = Inches(.02)
        paras = txt if isinstance(txt, list) else [txt]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            if spacing: p.space_after = Pt(spacing)
            runs = para if isinstance(para, list) else [(para, {})]
            for r in runs:
                if isinstance(r, str): r = (r, {})
                t, o = r
                run = p.add_run(); run.text = t
                f = run.font; f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold)
                f.color.rgb = o.get("color", color); f.name = "Arial"
        return tb

    def table(self, s, rows, x, y, colw, rowh=.36, size=12, bold_rows=(0,), hl_rows=(), align=None, colors=None):
        nr, nc = len(rows), len(rows[0])
        gs = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(colw)), Inches(rowh * nr))
        t = gs.table
        tblPr = t._tbl.tblPr
        for ch in list(tblPr): tblPr.remove(ch)
        for a in ("firstRow", "bandRow"): tblPr.attrib.pop(a, None)
        etree.SubElement(tblPr, qn("a:noFill"))
        sid = etree.SubElement(tblPr, qn("a:tableStyleId")); sid.text = TABLE_STYLE
        for j, w in enumerate(colw): t.columns[j].width = Inches(w)
        for i in range(nr):
            t.rows[i].height = Inches(rowh)
            for j in range(nc):
                c = t.cell(i, j); c.text = ""
                c.margin_left = c.margin_right = Inches(.08); c.margin_top = c.margin_bottom = Inches(.04)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = c.text_frame.paragraphs[0]
                p.alignment = (align[j] if align else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT))
                r = p.add_run(); r.text = str(rows[i][j])
                r.font.size = Pt(size); r.font.name = "Arial"
                r.font.bold = i in bold_rows or i in hl_rows
                col = INK
                if colors and (i, j) in colors: col = colors[(i, j)]
                elif i in hl_rows: col = ACC
                r.font.color.rgb = col
        return gs

    def image(self, s, path, x, y, w=None, h=None):
        return s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)

    def box(self, s, x, y, w, h, fill=LIGHT, line=None):
        from pptx.enum.shapes import MSO_SHAPE
        b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        b.fill.solid(); b.fill.fore_color.rgb = fill
        if line is None: b.line.fill.background()
        else: b.line.color.rgb = line; b.line.width = Pt(1)
        b.shadow.inherit = False
        return b

    def notes(self, s, txt):
        s.notes_slide.notes_text_frame.text = txt

    def save(self, path):
        self.p.save(path)
