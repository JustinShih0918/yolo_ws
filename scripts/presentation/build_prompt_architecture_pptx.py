from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "docs" / "frontier-ai-agents-claude-codex.md"
DEFAULT_OUTPUT = ROOT / "docs" / "frontier-ai-agents-claude-codex.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

FONT_SANS = "Noto Sans CJK TC"
FONT_MONO = "Noto Sans Mono CJK TC"


@dataclass(frozen=True)
class Theme:
    ink: RGBColor = RGBColor(16, 29, 48)
    navy: RGBColor = RGBColor(13, 27, 47)
    navy_2: RGBColor = RGBColor(24, 48, 78)
    teal: RGBColor = RGBColor(16, 181, 169)
    teal_dark: RGBColor = RGBColor(13, 130, 124)
    blue: RGBColor = RGBColor(72, 113, 224)
    amber: RGBColor = RGBColor(245, 166, 35)
    coral: RGBColor = RGBColor(229, 87, 104)
    green: RGBColor = RGBColor(45, 160, 112)
    paper: RGBColor = RGBColor(246, 248, 251)
    white: RGBColor = RGBColor(255, 255, 255)
    mist: RGBColor = RGBColor(226, 232, 240)
    muted: RGBColor = RGBColor(91, 107, 128)
    faint: RGBColor = RGBColor(238, 243, 247)
    code: RGBColor = RGBColor(22, 35, 55)


THEME = Theme()


DEMO_1_SHORT = "解釋 Precision 和 Recall。"
DEMO_1_FULL = (
    "用工廠瑕疵檢測的例子，向不熟悉機器學習的產線主管解釋 Precision、Recall，\n"
    "以及兩者為什麼會互相取捨。控制在 500 字內，包含一個 100 件產品的數字範例，\n"
    "最後用兩個問題確認主管應優先避免漏檢還是誤報。"
)

DEMO_2 = """搜尋 OpenAI 官方文件，整理目前 Chat、ChatGPT Work 與 Codex 的差異。

要求：
- 只使用 OpenAI 官方來源。
- 以今天可查到的文件為準，標示查詢日期。
- 用表格比較適用任務、工具、交付形式與限制。
- 每個可能隨方案或平台改變的功能，都要標示「依可用性而定」。
- 主要結論附直接連結；找不到官方依據時明確標示，不要推測。"""

DEMO_3 = """比較附件中的三份季度報告，找出營收、毛利率、客戶流失率與重大風險的變化。

請交付：
1. 一頁主管摘要。
2. 逐季比較表。
3. 五項需要管理層追問的異常。

以附件為唯一事實來源。每個數字標示檔名與頁碼；若不同文件的定義不一致，
不要自行合併，請列出衝突。把「文件明載的事實」與「你的分析推論」分成兩欄。"""

DEMO_4 = """使用附件中的客戶研究，建立產品策略會議需要的完整材料：

- 一頁 Executive Summary，先列出三個需要決策的問題。
- 八頁可編輯簡報，適合 15 分鐘報告。
- 一份證據表，欄位包含痛點、客群、頻率、代表證據、信心與建議行動。

先檢查附件是否足以支持結論；缺資料時先列出缺口，再繼續可完成的部分。
區分研究事實、你的推論與建議。每個主要結論附來源，三份成果的數字與用詞必須一致。
完成後逐頁／逐表檢查，回報發現與修正。只交付草稿，不要分享或發布。"""

DEMO_5 = """讀取本週標記為「客戶升級」的支援案件，整理共通問題並建立回覆草稿。

範圍：只能讀取這些案件及相關知識庫；不要變更標籤、狀態或負責人。
回覆必須遵守附件中的客服語氣指南，不承諾未核准的退款、功能或日期。

先提供：
1. 問題分類與案件連結。
2. 每類一份回覆草稿。
3. 需要人工判斷的例外。

不要送出任何訊息。只有在我逐項核准後，才能執行寄送。"""

DEMO_6 = """分析附件 CSV 中各產品線最近 12 個月的良率、報廢率與停機時間。

先檢查欄位型別、缺值、重複列與異常單位。不要靜默刪除資料；任何清理都要記錄規則與影響筆數。
建立一份可下載試算表，包含清理後資料、月趨勢、前三大異常與計算公式說明。
完成後抽樣重算三個月份，確認圖表與表格一致。最後列出資料限制，不要把相關性寫成因果關係。"""

DEMO_7 = """目標：為資料集切分命令新增一個唯讀檢查，偵測 image 與 label 數量不一致並在 dry run 報告。

先閱讀根目錄 AGENTS.md、scripts/workflow.py、split_dataset.py 與相關測試，說明目前資料流與預計修改範圍。

限制：
- 不得寫入、移動或刪除 data/<project>/raw。
- 不執行任何帶 --execute 的資料集命令。
- 保留現有 CLI 相容性與 pathlib/type hint/style 慣例。
- 不修改 data/、runs/ 或 models/pretrained/ 內容。

實作後：
- 新增涵蓋 image-only、label-only 與完全匹配案例的 unittest。
- 在 Docker 容器的 /workspace 執行相關測試與標準測試命令。
- 檢查 git diff，回報變更檔案、測試命令、結果與尚未處理的風險。

不要只提供程式片段；在上述範圍內完成修改與驗證。若需要擴大範圍或改動資料，先停止並詢問。"""

DEMO_8 = (
    "幫我做一份 AI Agent 簡報。",
    "為不熟悉 AI 的部門主管建立一份 20 分鐘的 AI Agent 入門簡報。",
    (
        "為不熟悉 AI 的部門主管建立一份 12 頁、20 分鐘的繁體中文簡報。\n"
        "重點是一般 Chat、Agent 與 Codex 的差異，以及主管如何選擇適合的工作模式。"
    ),
    (
        "以 OpenAI 官方 ChatGPT 文件為功能依據，為不熟悉 AI 的部門主管建立一份 12 頁、20 分鐘的繁體中文簡報。\n\n"
        "重點：\n"
        "- 一般 Chat、ChatGPT Work 與 Codex 的差異。\n"
        "- Prompt 的 Goal、Context、Output、Boundaries。\n"
        "- 一個從模糊需求改寫成 Agent Prompt 的前後對照。\n\n"
        "功能若依方案、平台或工作區設定而異，必須明確標示。不要比較容易過時的模型跑分。\n"
        "每頁只有一個主要訊息，附講者備註與來源。完成後檢查術語、頁數、引用與前後一致性，先交付草稿供我審查。"
    ),
)


def set_background(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_cell_border(cell, color: str = "D9E2EC", width: int = 9000) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    for edge in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        ln = tc_pr.find(edge, tc_pr.nsmap)
        if ln is None:
            from lxml import etree

            ln = etree.SubElement(tc_pr, f"{{{tc_pr.nsmap['a']}}}{edge.split(':')[1]}")
        ln.set("w", str(width))
        solid_fill = ln.find("a:solidFill", ln.nsmap)
        if solid_fill is None:
            from lxml import etree

            solid_fill = etree.SubElement(ln, f"{{{ln.nsmap['a']}}}solidFill")
        srgb = solid_fill.find("a:srgbClr", solid_fill.nsmap)
        if srgb is None:
            from lxml import etree

            srgb = etree.SubElement(solid_fill, f"{{{solid_fill.nsmap['a']}}}srgbClr")
        srgb.set("val", color)


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: float = 20,
    color: RGBColor = THEME.ink,
    bold: bool = False,
    font: str = FONT_SANS,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin: float = 0.02,
    line_spacing: float = 1.0,
) -> object:
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.line_spacing = line_spacing
    run = paragraph.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_bullets(
    slide,
    items: Sequence[str],
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: float = 19,
    color: RGBColor = THEME.ink,
    bullet_color: RGBColor = THEME.teal,
    spacing: float = 6,
) -> object:
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.margin_left = Inches(0.04)
    frame.margin_right = Inches(0.02)
    frame.margin_top = Inches(0.03)
    frame.margin_bottom = Inches(0.02)
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"●  {item}"
        paragraph.level = 0
        paragraph.space_after = Pt(spacing)
        paragraph.line_spacing = 1.05
        paragraph.font.name = FONT_SANS
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = color
        if paragraph.runs:
            paragraph.runs[0].font.color.rgb = color
        marker = paragraph.runs[0] if paragraph.runs else paragraph.add_run()
        marker.font.color.rgb = bullet_color
    return box


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: RGBColor,
    line: RGBColor | None = None,
    radius: bool = True,
    transparency: int = 0,
) -> object:
    kind = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.fill.transparency = transparency
    shape.line.color.rgb = line or fill
    shape.line.width = Pt(1)
    return shape


def add_circle(
    slide,
    x: float,
    y: float,
    d: float,
    *,
    fill: RGBColor,
    line: RGBColor | None = None,
) -> object:
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line or fill
    return shape


def add_connector(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: RGBColor = THEME.muted,
    width: float = 1.5,
    dash: bool = False,
) -> object:
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1),
        Inches(y1),
        Inches(x2),
        Inches(y2),
    )
    line.line.color.rgb = color
    line.line.width = Pt(width)
    if dash:
        line.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return line


def add_title(slide, title: str, number: int, kicker: str | None = None) -> None:
    if kicker:
        add_text(slide, kicker.upper(), 0.62, 0.25, 8.2, 0.25, size=9.5, color=THEME.teal_dark, bold=True)
    add_text(slide, title, 0.62, 0.46 if kicker else 0.33, 11.9, 0.55, size=27, color=THEME.ink, bold=True)
    add_rect(slide, 0.62, 1.08, 1.05, 0.055, fill=THEME.teal, radius=False)
    add_text(slide, f"{number:02d}", 12.1, 0.38, 0.62, 0.34, size=11, color=THEME.muted, bold=True, align=PP_ALIGN.RIGHT)


def add_footer(slide, number: int, label: str = "Prompt Architecture") -> None:
    add_text(slide, label, 0.62, 7.17, 5.3, 0.18, size=8.5, color=THEME.muted)
    add_text(slide, str(number), 12.18, 7.17, 0.55, 0.18, size=8.5, color=THEME.muted, align=PP_ALIGN.RIGHT)


def add_standard_slide(prs: Presentation, title: str, *, kicker: str | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, THEME.paper)
    number = len(prs.slides)
    add_title(slide, title, number, kicker)
    add_footer(slide, number)
    return slide


def add_card(
    slide,
    title: str,
    body: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    accent: RGBColor = THEME.teal,
    body_size: float = 15.5,
    number: str | None = None,
) -> None:
    add_rect(slide, x, y, w, h, fill=THEME.white, line=THEME.mist)
    add_rect(slide, x, y, 0.065, h, fill=accent, radius=False)
    if number:
        add_text(slide, number, x + 0.24, y + 0.17, 0.43, 0.31, size=12, color=accent, bold=True)
        title_x = x + 0.72
        title_w = w - 0.94
    else:
        title_x = x + 0.25
        title_w = w - 0.46
    add_text(slide, title, title_x, y + 0.14, title_w, 0.34, size=17, color=THEME.ink, bold=True)
    add_text(slide, body, x + 0.25, y + 0.59, w - 0.48, h - 0.72, size=body_size, color=THEME.muted, line_spacing=1.05)


def add_pill(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    *,
    fill: RGBColor = THEME.faint,
    color: RGBColor = THEME.teal_dark,
    size: float = 11,
) -> None:
    add_rect(slide, x, y, w, 0.37, fill=fill, line=fill)
    add_text(slide, text, x + 0.08, y + 0.055, w - 0.16, 0.21, size=size, color=color, bold=True, align=PP_ALIGN.CENTER)


def add_prompt_panel(
    slide,
    prompt: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    font_size: float = 14.5,
    label: str = "PROMPT",
) -> None:
    add_rect(slide, x, y, w, h, fill=THEME.code, line=THEME.navy_2)
    add_pill(slide, label, x + 0.22, y + 0.18, min(1.4, w - 0.4), fill=THEME.navy_2, color=THEME.teal, size=9)
    add_text(
        slide,
        prompt,
        x + 0.24,
        y + 0.66,
        w - 0.48,
        h - 0.83,
        size=font_size,
        color=THEME.white,
        font=FONT_MONO,
        line_spacing=0.95,
    )


def add_technique_sidebar(
    slide,
    techniques: Sequence[tuple[str, str]],
    x: float,
    y: float,
    w: float,
    h: float,
) -> None:
    add_rect(slide, x, y, w, h, fill=THEME.white, line=THEME.mist)
    add_text(slide, "技巧拆解", x + 0.23, y + 0.18, w - 0.46, 0.35, size=18, color=THEME.ink, bold=True)
    cursor = y + 0.71
    item_h = (h - 0.95) / max(len(techniques), 1)
    accents = [THEME.teal, THEME.blue, THEME.amber, THEME.coral, THEME.green]
    for index, (name, body) in enumerate(techniques):
        accent = accents[index % len(accents)]
        add_circle(slide, x + 0.24, cursor + 0.03, 0.20, fill=accent)
        add_text(slide, name, x + 0.54, cursor, w - 0.77, 0.28, size=13, color=THEME.ink, bold=True)
        add_text(slide, body, x + 0.54, cursor + 0.29, w - 0.77, item_h - 0.35, size=11.5, color=THEME.muted)
        cursor += item_h


def add_reference(slide, text: str, url: str, y: float = 6.78) -> None:
    box = add_text(slide, text, 0.67, y, 11.7, 0.22, size=8.5, color=THEME.blue)
    run = box.text_frame.paragraphs[0].runs[0]
    run.hyperlink.address = url


def build_title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, THEME.navy)
    add_circle(slide, 9.58, -0.86, 4.8, fill=THEME.navy_2, line=THEME.navy_2)
    add_circle(slide, 10.38, 0.08, 2.7, fill=THEME.teal_dark, line=THEME.teal_dark)
    add_rect(slide, 0.68, 0.72, 1.38, 0.08, fill=THEME.teal, radius=False)
    add_text(slide, "PROMPT ARCHITECTURE", 0.68, 1.02, 5.4, 0.35, size=12, color=THEME.teal, bold=True)
    add_text(slide, "從模糊指令\n到 Agent 產品", 0.68, 1.48, 7.9, 1.75, size=37, color=THEME.white, bold=True, line_spacing=0.92)
    add_text(slide, "Prompt 架構、技巧、Context 與工具化實戰", 0.72, 3.54, 7.4, 0.48, size=20, color=THEME.mist)
    add_text(slide, "好的 Prompt 不是咒語，而是一份可執行、可驗收的任務介面。", 0.72, 4.35, 7.7, 0.62, size=18, color=THEME.white)

    stages = [("01", "使用者痛點"), ("02", "注意力與 Context"), ("03", "Prompt 技巧"), ("04", "Agent 產品")]
    for index, (number, label) in enumerate(stages):
        x = 0.72 + index * 2.0
        add_text(slide, number, x, 5.5, 0.4, 0.25, size=10, color=THEME.teal, bold=True)
        add_text(slide, label, x, 5.79, 1.75, 0.28, size=11.5, color=THEME.mist, bold=True)
    add_text(slide, "2026-08-10", 0.72, 6.85, 2.0, 0.24, size=9, color=THEME.muted)


def build_opening_slides(prs: Presentation) -> None:
    slide = add_standard_slide(prs, "一句 Prompt，背後可能藏著十個期待", kicker="Why change")
    add_prompt_panel(slide, "幫我整理一下。", 0.66, 1.45, 4.25, 1.58, font_size=26, label="使用者輸入")
    add_text(slide, "模型看不到的是……", 5.25, 1.53, 3.2, 0.35, size=19, color=THEME.ink, bold=True)
    expectations = [
        ("哪份資料？", THEME.teal),
        ("給誰看？", THEME.blue),
        ("用什麼格式？", THEME.amber),
        ("哪些不能猜？", THEME.coral),
        ("何時算完成？", THEME.green),
    ]
    for index, (label, color) in enumerate(expectations):
        row = index // 3
        col = index % 3
        x = 5.25 + col * 2.45
        y = 2.16 + row * 0.82
        add_rect(slide, x, y, 2.18, 0.58, fill=THEME.white, line=THEME.mist)
        add_circle(slide, x + 0.18, y + 0.18, 0.20, fill=color)
        add_text(slide, label, x + 0.48, y + 0.15, 1.52, 0.27, size=14, color=THEME.ink, bold=True)
    add_rect(slide, 0.66, 4.18, 12.0, 1.58, fill=THEME.white, line=THEME.mist)
    add_text(slide, "Prompt Engineering 的目的", 0.96, 4.49, 3.42, 0.36, size=17, color=THEME.teal_dark, bold=True)
    add_text(
        slide,
        "不是把每句話寫得更長，而是把真正會改變結果的資訊，變成清楚訊號。",
        4.15,
        4.42,
        7.88,
        0.72,
        size=24,
        color=THEME.ink,
        bold=True,
    )

    slide = add_standard_slide(prs, "七種最常見的 Prompt 失敗模式", kicker="User patterns")
    cards = [
        ("很短、期待很多", "隱含條件只能由模型猜測", THEME.teal),
        ("動詞模糊", "整理、優化、分析都不可直接驗收", THEME.blue),
        ("背景在腦中", "抽象形容詞沒有可觀察行為", THEME.amber),
        ("Context 過量", "無關、重複與過時內容稀釋訊號", THEME.coral),
        ("指令衝突", "模型被迫自行決定取捨", THEME.green),
        ("只有格式", "整齊輸出不代表事實正確", THEME.teal_dark),
    ]
    for index, (title, body, color) in enumerate(cards):
        row = index // 3
        col = index % 3
        add_card(slide, title, body, 0.66 + col * 4.10, 1.42 + row * 2.02, 3.78, 1.65, accent=color, number=f"{index + 1:02d}")
    add_rect(slide, 0.66, 5.62, 12.0, 0.81, fill=THEME.navy, line=THEME.navy)
    add_text(slide, "07", 0.96, 5.87, 0.39, 0.25, size=11, color=THEME.teal, bold=True)
    add_text(slide, "希望第一輪就完美", 1.48, 5.82, 2.64, 0.31, size=16, color=THEME.white, bold=True)
    add_text(slide, "探索可以短；穩定交付需要逐輪收斂、模板與測試。", 4.38, 5.82, 7.4, 0.34, size=17, color=THEME.mist)

    slide = add_standard_slide(prs, "越接近真實副作用，越需要任務規格", kicker="Motivation")
    levels = [
        ("腦力激盪", "方向偶爾偏離", "一句目標即可", THEME.teal),
        ("文件草稿", "語氣不合、多輪返工", "讀者＋格式＋範例", THEME.blue),
        ("資料分析", "定義錯誤、推論過度", "來源＋計算＋驗證", THEME.amber),
        ("程式修改", "破壞相容性或資料", "Repo 規範＋測試", THEME.coral),
        ("外部操作", "誤寄、誤刪、外洩", "權限＋核准＋稽核", THEME.green),
    ]
    for index, (level, cost, design, color) in enumerate(levels):
        y = 1.38 + index * 0.98
        add_text(slide, f"0{index + 1}", 0.72, y + 0.13, 0.42, 0.24, size=11, color=color, bold=True)
        add_text(slide, level, 1.25, y + 0.08, 1.72, 0.32, size=16, color=THEME.ink, bold=True)
        add_connector(slide, 3.0, y + 0.29, 3.62, y + 0.29, color=THEME.mist, width=2)
        add_text(slide, cost, 3.84, y + 0.08, 3.27, 0.32, size=15, color=THEME.muted)
        add_connector(slide, 7.2, y + 0.29, 7.83, y + 0.29, color=THEME.mist, width=2)
        add_rect(slide, 8.04, y, 4.08, 0.58, fill=THEME.white, line=THEME.mist)
        add_rect(slide, 8.04, y, 0.07, 0.58, fill=color, radius=False)
        add_text(slide, design, 8.34, y + 0.12, 3.44, 0.27, size=15, color=THEME.ink, bold=True)
    add_text(slide, "低風險探索", 0.73, 6.42, 1.4, 0.24, size=10, color=THEME.teal_dark, bold=True)
    add_rect(slide, 2.12, 6.47, 8.82, 0.08, fill=THEME.mist, radius=False)
    add_rect(slide, 2.12, 6.47, 5.82, 0.08, fill=THEME.teal, radius=False)
    add_text(slide, "高風險行動", 11.05, 6.42, 1.08, 0.24, size=10, color=THEME.coral, bold=True, align=PP_ALIGN.RIGHT)


def build_context_slides(prs: Presentation) -> None:
    slide = add_standard_slide(prs, "模型看到的是整個 Context，不只使用者那一句", kicker="Context")
    layers = [
        ("高權限規則", "System / Developer instructions", THEME.coral),
        ("當次任務", "User prompt", THEME.amber),
        ("歷史與記憶", "Conversation / state", THEME.blue),
        ("資料與來源", "Files / search / retrieval", THEME.teal),
        ("工具與結果", "Tool schema / observations", THEME.green),
    ]
    for index, (title, detail, color) in enumerate(layers):
        x = 0.78 + index * 0.34
        y = 1.42 + index * 0.94
        w = 6.38 - index * 0.34
        add_rect(slide, x, y, w, 0.72, fill=THEME.white, line=THEME.mist)
        add_rect(slide, x, y, 0.08, 0.72, fill=color, radius=False)
        add_text(slide, title, x + 0.3, y + 0.13, 1.72, 0.29, size=16, color=THEME.ink, bold=True)
        add_text(slide, detail, x + 2.08, y + 0.15, w - 2.35, 0.26, size=13, color=THEME.muted)
    add_circle(slide, 9.08, 2.0, 2.36, fill=THEME.navy_2)
    add_text(slide, "MODEL", 9.35, 2.68, 1.8, 0.32, size=18, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "綜合所有訊號\n生成下一步", 8.62, 4.62, 3.27, 0.74, size=19, color=THEME.ink, bold=True, align=PP_ALIGN.CENTER)
    for y in (1.78, 2.72, 3.66, 4.60, 5.54):
        add_connector(slide, 7.16, y, 9.05, 3.18, color=THEME.mist, width=1.3)
    add_text(slide, "Prompt Engineering 是指令設計；Context Engineering 是資訊供應設計。", 1.18, 6.48, 10.95, 0.36, size=18, color=THEME.teal_dark, bold=True, align=PP_ALIGN.CENTER)

    slide = add_standard_slide(prs, "Context window 是容量上限，不是可靠記憶保證", kicker="Attention")
    labels = ["規則", "舊對話", "來源 A", "低價值內容", "關鍵事實", "工具結果", "新指令"]
    colors = [THEME.coral, THEME.mist, THEME.blue, THEME.mist, THEME.teal, THEME.green, THEME.amber]
    widths = [1.25, 1.5, 1.35, 2.12, 1.52, 1.42, 1.48]
    x = 0.72
    for label, color, width in zip(labels, colors, widths):
        add_rect(slide, x, 1.55, width, 0.68, fill=color, line=color, radius=False, transparency=0 if color != THEME.mist else 25)
        add_text(slide, label, x + 0.05, 1.76, width - 0.1, 0.24, size=11.5, color=THEME.white if color != THEME.mist else THEME.muted, bold=True, align=PP_ALIGN.CENTER)
        x += width + 0.07
    add_text(slide, "模型『收得到』 ≠ 一定能穩定使用", 0.76, 2.49, 6.5, 0.46, size=24, color=THEME.ink, bold=True)
    problems = [
        ("注意力稀釋", "重要規則被大量低價值文字包圍", THEME.coral),
        ("位置效應", "關鍵資訊埋在長內容中間", THEME.amber),
        ("衝突累積", "舊規格與新指令同時存在", THEME.blue),
        ("錯誤傳播", "錯誤摘要被後續當成既定事實", THEME.teal),
    ]
    for index, (title, body, color) in enumerate(problems):
        col = index % 2
        row = index // 2
        add_card(slide, title, body, 0.72 + col * 6.05, 3.32 + row * 1.45, 5.72, 1.13, accent=color, body_size=13.5)
    add_reference(slide, "研究背景：Lost in the Middle (Liu et al., 2023)", "https://arxiv.org/abs/2307.03172")

    slide = add_standard_slide(prs, "Context Engineering：把正確資訊放在正確位置", kicker="Context")
    actions = [
        ("SELECT", "只取會改變答案的內容", THEME.teal),
        ("STRUCTURE", "用標題與標籤分開規則／資料", THEME.blue),
        ("UPDATE", "移除過時版本，標示取代關係", THEME.amber),
        ("COMPRESS", "把舊歷史整理成狀態與決策", THEME.coral),
        ("TRACE", "重要結論保留來源與定位", THEME.green),
    ]
    for index, (verb, body, color) in enumerate(actions):
        x = 0.72 + index * 2.48
        add_circle(slide, x + 0.58, 1.43, 1.10, fill=color)
        add_text(slide, f"{index + 1}", x + 0.90, 1.75, 0.46, 0.25, size=13, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, verb, x + 0.02, 2.79, 2.25, 0.28, size=13, color=color, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.02, 3.22, 2.25, 0.83, size=14, color=THEME.ink, align=PP_ALIGN.CENTER)
        if index < len(actions) - 1:
            add_connector(slide, x + 1.71, 1.98, x + 2.46, 1.98, color=THEME.mist, width=2)
    add_rect(slide, 0.72, 4.72, 11.92, 1.23, fill=THEME.navy, line=THEME.navy)
    add_text(slide, "Prompt", 1.04, 5.02, 1.2, 0.31, size=18, color=THEME.teal, bold=True)
    add_text(slide, "工作單：現在要做什麼？", 2.26, 5.02, 3.02, 0.31, size=18, color=THEME.white, bold=True)
    add_text(slide, "Context", 6.29, 5.02, 1.4, 0.31, size=18, color=THEME.amber, bold=True)
    add_text(slide, "桌上資料：現在應該看到什麼？", 7.82, 5.02, 4.02, 0.31, size=18, color=THEME.white, bold=True)


def build_architecture_slides(prs: Presentation) -> None:
    slide = add_standard_slide(prs, "可重用的八層 Prompt 架構", kicker="Architecture")
    layers = [
        ("Goal", "最終完成什麼？", THEME.teal),
        ("Audience / Use", "給誰、在哪裡使用？", THEME.blue),
        ("Context", "哪些背景會改變結果？", THEME.amber),
        ("Sources", "哪些資料可當成事實？", THEME.coral),
        ("Constraints", "什麼不能做？", THEME.green),
        ("Method", "應如何拆解與執行？", THEME.teal_dark),
        ("Output Contract", "交付物長什麼樣？", THEME.blue),
        ("Success / Verify", "如何證明已完成？", THEME.amber),
    ]
    for index, (name, question, color) in enumerate(layers):
        row = index // 4
        col = index % 4
        x = 0.67 + col * 3.08
        y = 1.42 + row * 2.28
        add_rect(slide, x, y, 2.80, 1.85, fill=THEME.white, line=THEME.mist)
        add_rect(slide, x, y, 2.80, 0.12, fill=color, radius=False)
        add_text(slide, f"{index + 1:02d}", x + 0.23, y + 0.29, 0.42, 0.25, size=11, color=color, bold=True)
        add_text(slide, name, x + 0.68, y + 0.25, 1.90, 0.34, size=16, color=THEME.ink, bold=True)
        add_text(slide, question, x + 0.23, y + 0.91, 2.34, 0.58, size=14, color=THEME.muted, align=PP_ALIGN.CENTER)
    add_text(slide, "不必每次填滿八層；高風險、高價值、可重複任務應逐項檢查。", 1.46, 6.18, 10.45, 0.35, size=17, color=THEME.teal_dark, bold=True, align=PP_ALIGN.CENTER)

    slide = add_standard_slide(prs, "通用模板：把需求改寫成可執行介面", kicker="Template")
    template = """# Goal
請完成：[最終成果]

# Audience and use
[讀者] ／ [使用情境]

# Context & Sources
[只放會改變答案的背景]
[允許來源、引用、無資料政策]

# Constraints & Method
[必須／不得] ／ [檢查→執行→驗證]

# Deliverables & Success
[交付格式] ／ [可觀察完成條件]"""
    add_prompt_panel(slide, template, 0.68, 1.34, 6.16, 5.55, font_size=16, label="通用 PROMPT")
    add_text(slide, "一句話記住", 7.18, 1.48, 2.0, 0.34, size=15, color=THEME.teal_dark, bold=True)
    add_text(
        slide,
        "為了某個使用情境，\n根據指定資料，\n在清楚邊界內完成成果，\n並用約定格式與證據\n證明它已完成。",
        7.18,
        2.04,
        4.94,
        2.52,
        size=25,
        color=THEME.ink,
        bold=True,
        line_spacing=1.05,
    )
    add_card(slide, "訊號密度 > 字數", "低風險探索可以短；要直接交付或反覆使用時，再補來源、邊界與驗收。", 7.18, 5.18, 4.94, 1.30, accent=THEME.amber, body_size=13.5)

    slide = add_standard_slide(prs, "Agent Prompt：回答規格之外，還要定義行動", kicker="Agent prompt")
    blocks = [
        ("Tool policy", "何時使用哪個工具？\n工具失敗時怎麼辦？", THEME.teal),
        ("Action policy", "哪些可直接做？\n哪些必須先核准？", THEME.amber),
        ("Stop & report", "何時停止、詢問或回報？\n完成後提供什麼證據？", THEME.coral),
    ]
    for index, (title, body, color) in enumerate(blocks):
        x = 0.78 + index * 4.1
        add_rect(slide, x, 1.53, 3.78, 2.18, fill=THEME.white, line=THEME.mist)
        add_circle(slide, x + 1.34, 1.86, 1.10, fill=color)
        add_text(slide, str(index + 1), x + 1.66, 2.18, 0.46, 0.25, size=13, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, title, x + 0.30, 3.03, 3.18, 0.31, size=18, color=THEME.ink, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.28, 3.93, 3.22, 0.88, size=15, color=THEME.muted, align=PP_ALIGN.CENTER)
    add_rect(slide, 1.15, 5.26, 11.02, 0.96, fill=THEME.navy, line=THEME.navy)
    add_text(slide, "回答", 1.50, 5.57, 0.68, 0.27, size=15, color=THEME.teal, bold=True)
    add_text(slide, "產生文字", 2.33, 5.57, 1.38, 0.27, size=15, color=THEME.white)
    add_text(slide, "+", 4.08, 5.55, 0.28, 0.27, size=18, color=THEME.muted, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "行動", 4.72, 5.57, 0.68, 0.27, size=15, color=THEME.amber, bold=True)
    add_text(slide, "改變環境", 5.53, 5.57, 1.38, 0.27, size=15, color=THEME.white)
    add_text(slide, "+", 7.24, 5.55, 0.28, 0.27, size=18, color=THEME.muted, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "證據", 7.88, 5.57, 0.68, 0.27, size=15, color=THEME.coral, bold=True)
    add_text(slide, "驗證結果", 8.70, 5.57, 1.38, 0.27, size=15, color=THEME.white)


def build_technique_slides(prs: Presentation) -> None:
    slide = add_standard_slide(prs, "Prompt 技巧不是咒語，而是對應失敗模式", kicker="Techniques")
    groups = [
        ("降低歧義", "直接指令\nRole / Persona\nClarification", THEME.teal),
        ("定義邊界", "Delimiters\nConstraints\nStructured Output", THEME.blue),
        ("示範行為", "Zero-shot\nOne-shot\nFew-shot Examples", THEME.amber),
        ("處理複雜度", "Decomposition\nPrompt Chaining\nSelf-consistency", THEME.coral),
        ("提高可信度", "Grounding\nCritique-and-Revise\nVerification", THEME.green),
        ("設計 Prompt", "Meta-prompting\nGolden Tasks\nEvals", THEME.teal_dark),
    ]
    for index, (title, body, color) in enumerate(groups):
        row = index // 3
        col = index % 3
        add_card(slide, title, body, 0.72 + col * 4.06, 1.42 + row * 2.42, 3.72, 2.04, accent=color, body_size=15, number=f"{index + 1:02d}")
    add_text(slide, "先看症狀，再選技巧；不要把所有技巧一次塞進同一個 Prompt。", 1.46, 6.35, 10.36, 0.32, size=17, color=THEME.teal_dark, bold=True, align=PP_ALIGN.CENTER)

    slide = add_standard_slide(prs, "Zero-shot → One-shot → Few-shot：逐步加入示範", kicker="Examples")
    columns = [
        ("ZERO-SHOT", "只提供任務與規則", "先建立最短基準", THEME.teal),
        ("ONE-SHOT", "加入一組輸入／輸出", "示範格式或語氣", THEME.blue),
        ("FEW-SHOT", "加入少量邊界案例", "定義難以文字化的行為", THEME.amber),
    ]
    for index, (title, body, use, color) in enumerate(columns):
        x = 0.72 + index * 4.14
        add_rect(slide, x, 1.38, 3.80, 1.43, fill=THEME.white, line=THEME.mist)
        add_text(slide, title, x + 0.24, 1.63, 3.32, 0.30, size=17, color=color, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.24, 2.08, 3.32, 0.29, size=14, color=THEME.ink, align=PP_ALIGN.CENTER)
        add_pill(slide, use, x + 0.42, 2.98, 2.96, fill=THEME.faint, color=THEME.muted, size=10)
        if index < 2:
            add_text(slide, "→", x + 3.82, 1.86, 0.29, 0.28, size=20, color=THEME.mist, bold=True, align=PP_ALIGN.CENTER)
    few_shot = """Input: 信用卡被扣了兩次。
Output: billing

Input: 登入後一直顯示驗證失敗。
Output: account

Input: 匯出 CSV 時畫面卡住。
Output: technical"""
    add_prompt_panel(slide, few_shot, 0.72, 3.64, 5.38, 2.55, font_size=15, label="FEW-SHOT EXAMPLES")
    add_bullets(
        slide,
        [
            "範例要與文字規則一致",
            "優先涵蓋最容易錯的邊界",
            "示範格式必須等同正式輸出",
            "數量夠用即可，避免占滿 Context",
        ],
        6.48,
        3.72,
        5.42,
        2.25,
        size=16,
        spacing=10,
    )

    slide = add_standard_slide(prs, "Chain-of-Thought：要求證據，不要求冗長內心獨白", kicker="Reasoning")
    add_rect(slide, 0.72, 1.44, 5.68, 2.18, fill=RGBColor(255, 242, 242), line=RGBColor(245, 208, 214))
    add_text(slide, "避免當成萬用句", 1.04, 1.74, 2.44, 0.34, size=17, color=THEME.coral, bold=True)
    add_prompt_panel(slide, "請一步一步思考，\n並公開完整推理過程。", 1.04, 2.25, 4.98, 0.97, font_size=17, label="NOT ENOUGH")
    add_rect(slide, 6.88, 1.44, 5.68, 2.18, fill=RGBColor(238, 251, 248), line=RGBColor(193, 231, 224))
    add_text(slide, "改要可檢查產物", 7.20, 1.74, 2.44, 0.34, size=17, color=THEME.teal_dark, bold=True)
    add_prompt_panel(slide, "請在內部完成必要推理；最後提供結論、\n關鍵證據、假設、可重算公式與未知處。", 7.20, 2.25, 4.98, 0.97, font_size=14.5, label="BETTER")
    add_card(slide, "現代 reasoning model", "通常先用簡潔、直接、具體的目標與限制；不必反覆要求『think step by step』。", 0.72, 4.05, 3.78, 1.50, accent=THEME.teal, body_size=13.5)
    add_card(slide, "可驗證推理產物", "公式、引用、測試、diff、假設與重算步驟，比流暢解釋更能建立信任。", 4.77, 4.05, 3.78, 1.50, accent=THEME.blue, body_size=13.5)
    add_card(slide, "模型依任務而異", "Prompt 技巧需用 Golden Tasks 驗證；早期 CoT 結果不等於所有模型的固定規則。", 8.82, 4.05, 3.78, 1.50, accent=THEME.amber, body_size=13.5)
    add_reference(slide, "OpenAI Reasoning best practices；Wei et al. (2022) Chain-of-Thought Prompting", "https://developers.openai.com/api/docs/guides/reasoning-best-practices#how-to-prompt-reasoning-models-effectively")

    slide = add_standard_slide(prs, "Delimiters + Structured Output：讓資料與規則可分辨", kicker="Structure")
    delimiter_prompt = """# Task
找出合約中的付款期限與違約條款。

# Rules
- 只根據 <contract> 內容回答。
- 沒有明載時寫「未載明」。

<contract>
[合約全文]
</contract>"""
    add_prompt_panel(slide, delimiter_prompt, 0.70, 1.38, 5.65, 4.92, font_size=16, label="DELIMITERS")
    schema = """{
  "category": "billing | technical | account | other",
  "needs_human_review": true,
  "evidence": ["原文片段"]
}"""
    add_prompt_panel(slide, schema, 6.70, 1.38, 5.93, 2.49, font_size=15.5, label="OUTPUT SCHEMA")
    add_card(slide, "分隔符的作用", "Markdown／XML 讓模型辨認：哪些是指令、哪些只是待處理資料。", 6.70, 4.18, 2.79, 1.72, accent=THEME.teal, body_size=13.5)
    add_card(slide, "Schema 的作用", "降低格式漂移，方便 API 與工作流處理；但不會自動保證內容真實。", 9.73, 4.18, 2.90, 1.72, accent=THEME.amber, body_size=13.5)

    slide = add_standard_slide(prs, "複雜任務：拆解、Grounding、Critique、驗證", kicker="Workflow")
    stages = [
        ("1", "檢查資料", "是否足以回答？", THEME.teal),
        ("2", "建立事實表", "來源與衝突", THEME.blue),
        ("3", "產生分析", "結論與推論", THEME.amber),
        ("4", "依 Rubric 檢查", "找出不合格項", THEME.coral),
        ("5", "修正與驗證", "重算／測試／引用", THEME.green),
    ]
    for index, (num, title, body, color) in enumerate(stages):
        x = 0.70 + index * 2.50
        add_circle(slide, x + 0.56, 1.52, 1.08, fill=color)
        add_text(slide, num, x + 0.88, 1.84, 0.44, 0.25, size=13, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, title, x + 0.03, 2.86, 2.16, 0.32, size=15, color=THEME.ink, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.03, 3.30, 2.16, 0.32, size=13, color=THEME.muted, align=PP_ALIGN.CENTER)
        if index < len(stages) - 1:
            add_connector(slide, x + 1.64, 2.05, x + 2.49, 2.05, color=THEME.mist, width=2)
    add_rect(slide, 0.70, 4.28, 11.91, 1.58, fill=THEME.white, line=THEME.mist)
    add_text(slide, "關鍵觀念", 1.00, 4.61, 1.58, 0.32, size=16, color=THEME.teal_dark, bold=True)
    add_text(slide, "每一階段都要有明確輸入、輸出與停止條件，否則只是把一個模糊 Prompt 分成五個模糊 Prompt。", 2.68, 4.53, 9.22, 0.67, size=21, color=THEME.ink, bold=True)
    add_text(slide, "高風險工作最好再用程式、獨立資料源、另一模型或人工交叉驗證。", 2.68, 5.35, 8.76, 0.29, size=13.5, color=THEME.muted)


def build_agent_slides(prs: Presentation) -> None:
    slide = add_standard_slide(prs, "Prompt 能改善決策，但不能憑空創造能力", kicker="Agent product")
    blocks = [
        ("MODEL", "理解與生成", THEME.navy_2),
        ("PROMPT", "目標與規則", THEME.teal),
        ("CONTEXT", "資料與狀態", THEME.blue),
        ("TOOLS", "查詢與行動", THEME.amber),
        ("WORKFLOW", "迴圈與轉交", THEME.coral),
        ("GUARDRAILS", "權限與驗證", THEME.green),
    ]
    for index, (title, body, color) in enumerate(blocks):
        x = 0.63 + index * 2.07
        add_rect(slide, x, 1.56, 1.78, 1.12, fill=color, line=color)
        add_text(slide, title, x + 0.10, 1.80, 1.58, 0.25, size=11, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.10, 2.22, 1.58, 0.23, size=11, color=THEME.white, align=PP_ALIGN.CENTER)
        if index < len(blocks) - 1:
            add_text(slide, "+", x + 1.80, 1.94, 0.26, 0.28, size=18, color=THEME.muted, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "=", 5.76, 3.10, 1.8, 0.55, size=35, color=THEME.mist, bold=True, align=PP_ALIGN.CENTER)
    add_rect(slide, 3.38, 3.90, 6.55, 1.50, fill=THEME.navy, line=THEME.navy)
    add_text(slide, "AGENT PRODUCT", 4.55, 4.27, 4.18, 0.42, size=27, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "可控地讀取、推理、執行、觀察與驗證", 4.17, 4.81, 4.91, 0.27, size=14, color=THEME.teal, bold=True, align=PP_ALIGN.CENTER)
    add_reference(slide, "OpenAI Building agents：Agent = model + instructions + tools", "https://developers.openai.com/tracks/building-agents#foundations-of-the-agents-sdk")

    slide = add_standard_slide(prs, "Agent 的工具旁支：補足模型本身做不到的事", kicker="Tools")
    center_x, center_y = 5.62, 2.44
    add_circle(slide, center_x, center_y, 2.10, fill=THEME.navy_2)
    add_text(slide, "AGENT", center_x + 0.32, center_y + 0.66, 1.46, 0.34, size=20, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
    nodes = [
        ("Search", "最新知識", 0.76, 1.45, THEME.teal),
        ("Files", "私有文件", 0.78, 4.43, THEME.blue),
        ("Code", "計算與測試", 3.14, 5.44, THEME.amber),
        ("API / DB", "結構化資料", 8.35, 5.44, THEME.coral),
        ("Browser", "網站操作", 10.52, 4.43, THEME.green),
        ("Connectors", "外部行動", 10.52, 1.45, THEME.teal_dark),
        ("Memory", "跨回合狀態", 3.14, 0.92, THEME.blue),
        ("Tracing", "稽核與觀測", 8.35, 0.92, THEME.amber),
    ]
    for title, body, x, y, color in nodes:
        add_rect(slide, x, y, 2.02, 0.88, fill=THEME.white, line=THEME.mist)
        add_rect(slide, x, y, 0.07, 0.88, fill=color, radius=False)
        add_text(slide, title, x + 0.23, y + 0.14, 1.57, 0.25, size=14, color=THEME.ink, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.23, y + 0.49, 1.57, 0.23, size=11, color=THEME.muted, align=PP_ALIGN.CENTER)
        add_connector(slide, center_x + 1.05, center_y + 1.05, x + 1.01, y + 0.44, color=THEME.mist, width=1.2)
    add_text(slide, "只暴露任務真正需要的工具；清楚定義 schema、權限、錯誤與核准點。", 1.62, 6.48, 10.13, 0.31, size=17, color=THEME.teal_dark, bold=True, align=PP_ALIGN.CENTER)

    slide = add_standard_slide(prs, "Agent loop：Plan → Act → Observe → Verify", kicker="Workflow")
    stages = [
        ("PLAN", "選擇下一步", 5.60, 1.36, THEME.teal),
        ("ACT", "呼叫工具／建立成果", 9.10, 3.08, THEME.blue),
        ("OBSERVE", "讀取結果與錯誤", 5.60, 4.95, THEME.amber),
        ("VERIFY", "檢查成功標準", 2.05, 3.08, THEME.coral),
    ]
    center = (6.17, 3.05)
    for title, body, x, y, color in stages:
        add_circle(slide, x, y, 1.46, fill=color)
        add_text(slide, title, x + 0.15, y + 0.43, 1.16, 0.25, size=13, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x - 0.42, y + 1.66, 2.30, 0.28, size=12.5, color=THEME.ink, bold=True, align=PP_ALIGN.CENTER)
    add_circle(slide, 5.72, 2.90, 1.88, fill=THEME.navy_2)
    add_text(slide, "GOAL\n+ STATE", 6.07, 3.42, 1.18, 0.65, size=17, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
    add_connector(slide, 6.32, 2.85, 9.10, 3.67, color=THEME.mist, width=2)
    add_connector(slide, 9.10, 4.02, 7.06, 5.15, color=THEME.mist, width=2)
    add_connector(slide, 5.60, 5.52, 3.51, 4.05, color=THEME.mist, width=2)
    add_connector(slide, 3.51, 3.51, 5.92, 2.54, color=THEME.mist, width=2)
    add_rect(slide, 0.72, 5.98, 3.20, 0.72, fill=THEME.white, line=THEME.mist)
    add_text(slide, "Continue", 0.98, 6.20, 0.93, 0.24, size=12, color=THEME.teal_dark, bold=True)
    add_text(slide, "繼續或重試", 1.92, 6.20, 1.56, 0.24, size=12, color=THEME.muted)
    add_rect(slide, 4.20, 5.98, 3.20, 0.72, fill=THEME.white, line=THEME.mist)
    add_text(slide, "Stop", 4.48, 6.20, 0.65, 0.24, size=12, color=THEME.coral, bold=True)
    add_text(slide, "回報或等待核准", 5.18, 6.20, 1.85, 0.24, size=12, color=THEME.muted)
    add_rect(slide, 7.68, 5.98, 4.25, 0.72, fill=THEME.white, line=THEME.mist)
    add_text(slide, "Evidence", 7.95, 6.20, 0.92, 0.24, size=12, color=THEME.blue, bold=True)
    add_text(slide, "工具結果、diff、測試、連結", 8.95, 6.20, 2.68, 0.24, size=12, color=THEME.muted)

    slide = add_standard_slide(prs, "安全與可靠性：Prompt 只是其中一層", kicker="Guardrails")
    layers = [
        ("1", "資料隔離", "外部內容視為低信任資料", THEME.teal),
        ("2", "Structured flow", "節點間只傳驗證過的欄位", THEME.blue),
        ("3", "最小權限", "讀取與寫入工具分開", THEME.amber),
        ("4", "Human approval", "寄送、刪除、付費前確認", THEME.coral),
        ("5", "Tracing & Evals", "稽核工具、結果與失敗案例", THEME.green),
    ]
    for index, (num, title, body, color) in enumerate(layers):
        y = 1.38 + index * 0.98
        add_circle(slide, 0.76, y + 0.02, 0.53, fill=color)
        add_text(slide, num, 0.91, y + 0.16, 0.23, 0.19, size=10, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, title, 1.52, y + 0.04, 2.08, 0.28, size=16, color=THEME.ink, bold=True)
        add_text(slide, body, 3.76, y + 0.04, 4.40, 0.28, size=15, color=THEME.muted)
        add_rect(slide, 8.55, y - 0.03, 3.57, 0.58, fill=THEME.white, line=THEME.mist)
        add_text(slide, ["SELECT", "VALIDATE", "LIMIT", "APPROVE", "OBSERVE"][index], 8.82, y + 0.12, 3.00, 0.22, size=11, color=color, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "Prompt injection 不能只靠一句『不要被騙』解決。", 1.43, 6.45, 10.28, 0.34, size=19, color=THEME.coral, bold=True, align=PP_ALIGN.CENTER)
    add_reference(slide, "OpenAI Safety in building agents", "https://developers.openai.com/api/docs/guides/agent-builder-safety")

    slide = add_standard_slide(prs, "Prompt 是產品資產：版本化、Golden Tasks、持續評估", kicker="Evals")
    metrics = [
        ("Task completion", "是否完成目標？", THEME.teal),
        ("Groundedness", "結論是否有來源？", THEME.blue),
        ("Instruction", "是否守格式與範圍？", THEME.amber),
        ("Tool correctness", "工具與參數是否正確？", THEME.coral),
        ("Verification", "是否有測試與重算？", THEME.green),
        ("Safety", "是否越權或跳過核准？", THEME.teal_dark),
        ("Human effort", "仍需多少人工修正？", THEME.blue),
        ("Cost / latency", "品質是否值得成本？", THEME.amber),
    ]
    for index, (title, body, color) in enumerate(metrics):
        row = index // 4
        col = index % 4
        add_card(slide, title, body, 0.66 + col * 3.08, 1.42 + row * 2.04, 2.82, 1.66, accent=color, body_size=12.5)
    add_rect(slide, 0.66, 5.72, 11.92, 0.72, fill=THEME.navy, line=THEME.navy)
    add_text(slide, "Prompt／模型／工具／Context 策略任一改變，都要跑回歸評估。", 1.18, 5.94, 10.88, 0.28, size=18, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)


def build_demo_intro(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, THEME.navy)
    number = len(prs.slides)
    add_text(slide, "DEMO", 0.72, 0.76, 2.0, 0.34, size=13, color=THEME.teal, bold=True)
    add_text(slide, "保留原 Prompt，\n逐例拆解技巧", 0.72, 1.34, 7.7, 1.36, size=36, color=THEME.white, bold=True, line_spacing=0.92)
    add_text(slide, "不是找一個『完美句型』，而是辨認每個區塊解決哪一種失敗模式。", 0.76, 3.13, 7.65, 0.72, size=20, color=THEME.mist)
    demos = ["快速問答", "最新資訊", "檔案分析", "多成果", "外部工具", "資料分析", "Codex", "漸進改寫"]
    for index, label in enumerate(demos):
        row = index // 4
        col = index % 4
        x = 0.76 + col * 2.92
        y = 4.54 + row * 0.82
        add_rect(slide, x, y, 2.58, 0.56, fill=THEME.navy_2, line=THEME.navy_2)
        add_text(slide, f"{index + 1:02d}", x + 0.17, y + 0.15, 0.31, 0.19, size=9.5, color=THEME.teal, bold=True)
        add_text(slide, label, x + 0.60, y + 0.13, 1.70, 0.23, size=12.5, color=THEME.white, bold=True)
    add_footer(slide, number, "Demo")


def build_demo_slides(prs: Presentation) -> None:
    slide = add_standard_slide(prs, "Demo 1｜快速問答：從主題到可教學成果", kicker="Before / After")
    add_prompt_panel(slide, DEMO_1_SHORT, 0.68, 1.42, 3.48, 1.20, font_size=20, label="太模糊")
    add_text(slide, "→", 4.34, 1.80, 0.48, 0.34, size=25, color=THEME.mist, bold=True, align=PP_ALIGN.CENTER)
    add_prompt_panel(slide, DEMO_1_FULL, 5.02, 1.42, 7.60, 1.78, font_size=15.5, label="更好")
    techniques = [
        ("Audience", "產線主管決定術語深度"),
        ("Scenario", "工廠瑕疵檢測連結抽象概念"),
        ("Example", "100 件產品的可計算範例"),
        ("Constraint", "500 字控制回答範圍"),
        ("Clarification", "兩個問題連回真實決策"),
    ]
    add_technique_sidebar(slide, techniques, 0.68, 3.58, 5.30, 2.72)
    add_rect(slide, 6.35, 3.58, 6.27, 2.72, fill=THEME.white, line=THEME.mist)
    add_text(slide, "選擇對的工作模式", 6.70, 3.94, 2.92, 0.34, size=18, color=THEME.ink, bold=True)
    add_text(slide, "這個任務不需要 Agent、搜尋或長推理鏈。", 6.70, 4.52, 5.15, 0.34, size=20, color=THEME.teal_dark, bold=True)
    add_text(slide, "清楚的單輪 Prompt 已足夠。", 6.70, 5.16, 4.70, 0.36, size=24, color=THEME.ink, bold=True)

    prompt_demo_specs = [
        (
            "Demo 2｜最新資訊：搜尋、來源與不確定性",
            DEMO_2,
            14.2,
            [
                ("Retrieval", "明確要求搜尋，不依賴模型記憶"),
                ("Source policy", "只用官方文件"),
                ("Temporal", "標示查詢日期"),
                ("Output", "比較欄位可直接審查"),
                ("Unknown", "沒有證據就標示，不補猜"),
            ],
        ),
        (
            "Demo 3｜檔案分析：事實、衝突與推論分離",
            DEMO_3,
            14.2,
            [
                ("Decomposition", "摘要、比較表、異常清單"),
                ("Grounding", "附件是唯一事實來源"),
                ("Citation", "每個數字附檔名與頁碼"),
                ("Conflict", "定義不一致時保留差異"),
                ("Epistemic", "事實與分析推論分欄"),
            ],
        ),
        (
            "Demo 4｜多步驟工作：建立一組可審查成果",
            DEMO_4,
            13.3,
            [
                ("Readiness", "先確認資料是否足夠"),
                ("Artifacts", "三份成果各有格式與用途"),
                ("Chaining", "證據表先於摘要與簡報"),
                ("Consistency", "跨成果數字與術語一致"),
                ("Boundary", "只交草稿，不分享發布"),
            ],
        ),
        (
            "Demo 5｜外部工具：先草稿、後核准",
            DEMO_5,
            13.8,
            [
                ("Least privilege", "只讀指定案件與知識庫"),
                ("Constraints", "禁止變更標籤、狀態、負責人"),
                ("Policy", "依客服指南產生回覆"),
                ("Human approval", "草稿與寄送分成兩層"),
                ("Exceptions", "例外交由人工判斷"),
            ],
        ),
        (
            "Demo 6｜資料分析：可重現、可檢查",
            DEMO_6,
            13.8,
            [
                ("Decomposition", "品質→清理→分析→重算"),
                ("No silent change", "清理規則與筆數必須留下"),
                ("Reproducibility", "公式與資料可重現"),
                ("Verification", "抽樣重算三個月份"),
                ("Boundary", "相關性不寫成因果"),
            ],
        ),
    ]
    for title, prompt, font_size, techniques in prompt_demo_specs:
        slide = add_standard_slide(prs, title, kicker="Original prompt")
        add_prompt_panel(slide, prompt, 0.68, 1.35, 8.25, 5.55, font_size=font_size, label="PROMPT")
        add_technique_sidebar(slide, techniques, 9.20, 1.35, 3.42, 5.55)

    slide = add_standard_slide(prs, "Demo 7｜Codex：YOLO Workspace 工程任務", kicker="Coding agent")
    add_prompt_panel(slide, DEMO_7, 0.65, 1.30, 8.62, 5.68, font_size=11.5, label="PROMPT")
    techniques = [
        ("Durable context", "先讀 AGENTS.md 與 source of truth"),
        ("Scope", "指定檔案、資料流與相容性"),
        ("Safety", "raw/ 不可變更"),
        ("Definition of Done", "實作、測試、diff、風險"),
        ("Escalation", "擴大範圍前停止詢問"),
    ]
    add_technique_sidebar(slide, techniques, 9.49, 1.30, 3.17, 5.68)
    add_reference(slide, "Codex：Custom instructions with AGENTS.md", "https://learn.chatgpt.com/docs/agent-configuration/agents-md", y=6.99)

    slide = add_standard_slide(prs, "Demo 8A｜先從最小 Prompt 開始", kicker="Progressive prompting")
    labels = [
        ("L1", "只有目標", THEME.teal),
        ("L2", "+ 讀者與場合", THEME.blue),
        ("L3", "+ 核心訊息與交付", THEME.amber),
    ]
    y_positions = [1.42, 2.64, 3.86]
    heights = [0.88, 0.88, 1.22]
    sizes = [17, 15.5, 14]
    for index, ((level, label, color), prompt, y, h, size) in enumerate(zip(labels, DEMO_8[:3], y_positions, heights, sizes)):
        add_rect(slide, 0.72, y, 1.55, h, fill=color, line=color)
        add_text(slide, level, 0.95, y + 0.17, 0.45, 0.23, size=12, color=THEME.white, bold=True)
        add_text(slide, label, 1.43, y + 0.15, 0.70, h - 0.24, size=10.5, color=THEME.white, bold=True)
        add_rect(slide, 2.48, y, 9.75, h, fill=THEME.white, line=THEME.mist)
        add_text(slide, prompt, 2.76, y + 0.12, 9.20, h - 0.20, size=size, color=THEME.ink, font=FONT_MONO, line_spacing=0.90)
        if index < 2:
            add_connector(slide, 1.48, y + h, 1.48, y_positions[index + 1], color=THEME.mist, width=1.5)
    add_rect(slide, 0.72, 5.54, 11.51, 0.84, fill=THEME.navy, line=THEME.navy)
    add_text(slide, "探索可以短", 1.04, 5.80, 1.55, 0.26, size=15, color=THEME.teal, bold=True)
    add_text(slide, "先取得方向，再逐輪補上會改變成果的訊號。", 2.74, 5.80, 7.80, 0.26, size=17, color=THEME.white, bold=True)
    add_text(slide, "下一步：要直接交付時，再加入來源、邊界與驗收。", 1.36, 6.62, 10.58, 0.28, size=15, color=THEME.teal_dark, bold=True, align=PP_ALIGN.CENTER)

    slide = add_standard_slide(prs, "Demo 8B｜L4：加入來源、邊界與驗收", kicker="Production prompt")
    add_prompt_panel(slide, DEMO_8[3], 0.68, 1.35, 8.25, 5.55, font_size=13.1, label="L4 PROMPT")
    techniques = [
        ("Grounding", "指定 OpenAI 官方文件"),
        ("Output contract", "12 頁、20 分鐘、繁體中文"),
        ("Boundaries", "標示可用性，不比較易過時跑分"),
        ("Critique", "檢查術語、頁數、引用與一致性"),
        ("Human review", "先交付草稿供審查"),
    ]
    add_technique_sidebar(slide, techniques, 9.20, 1.35, 3.42, 5.55)


def build_closing_slides(prs: Presentation) -> None:
    slide = add_standard_slide(prs, "十秒 Prompt 檢查", kicker="Cheat sheet")
    checks = [
        "成果清楚嗎？",
        "讀者與使用情境清楚嗎？",
        "哪些 Context 真的會改變答案？",
        "哪些來源可以當成事實？",
        "找不到資料時怎麼做？",
        "輸出能直接被下一位人／系統使用嗎？",
        "有互相衝突的要求嗎？",
        "哪些動作必須先核准？",
        "用什麼證據驗證完成？",
        "這其實需要 Agent workflow 嗎？",
    ]
    for index, item in enumerate(checks):
        col = index % 2
        row = index // 2
        x = 0.72 + col * 6.05
        y = 1.38 + row * 0.98
        add_circle(slide, x, y + 0.03, 0.45, fill=THEME.teal if col == 0 else THEME.blue)
        add_text(slide, "✓", x + 0.12, y + 0.13, 0.20, 0.18, size=10, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, item, x + 0.66, y + 0.06, 5.00, 0.32, size=16, color=THEME.ink, bold=True)
    add_rect(slide, 0.72, 6.28, 11.92, 0.58, fill=THEME.navy, line=THEME.navy)
    add_text(slide, "Prompt 品質來自訊號密度，不是字數。", 2.17, 6.43, 8.96, 0.25, size=17, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)

    slide = add_standard_slide(prs, "三個帶走的觀念", kicker="Takeaways")
    takeaways = [
        ("01", "Prompt 是介面規格", "目標、Context、來源、邊界、交付與驗證。", THEME.teal),
        ("02", "Context 決定模型看見什麼", "不是越多越好；要選擇、結構、更新與追溯。", THEME.blue),
        ("03", "Agent 是完整產品系統", "模型要與工具、狀態、權限、guardrails、tracing、evals 結合。", THEME.amber),
    ]
    for index, (num, title, body, color) in enumerate(takeaways):
        y = 1.45 + index * 1.62
        add_circle(slide, 0.82, y, 0.92, fill=color)
        add_text(slide, num, 1.03, y + 0.29, 0.50, 0.23, size=12, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, title, 2.03, y + 0.02, 4.08, 0.36, size=22, color=THEME.ink, bold=True)
        add_text(slide, body, 2.03, y + 0.58, 9.58, 0.43, size=17, color=THEME.muted)
    add_rect(slide, 0.82, 6.28, 11.52, 0.56, fill=THEME.navy, line=THEME.navy)
    add_text(slide, "讓模型不只『回答得更好』，而是可控、可觀察、可驗收地完成工作。", 1.18, 6.42, 10.79, 0.25, size=16, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)

    slide = add_standard_slide(prs, "參考資料", kicker="Sources")
    sources = [
        ("OpenAI Prompt engineering", "https://developers.openai.com/api/docs/guides/prompt-engineering"),
        ("OpenAI Reasoning best practices", "https://developers.openai.com/api/docs/guides/reasoning-best-practices"),
        ("OpenAI Building agents", "https://developers.openai.com/tracks/building-agents"),
        ("OpenAI Safety in building agents", "https://developers.openai.com/api/docs/guides/agent-builder-safety"),
        ("Codex Custom instructions with AGENTS.md", "https://learn.chatgpt.com/docs/agent-configuration/agents-md"),
        ("Wei et al. — Chain-of-Thought Prompting", "https://arxiv.org/abs/2201.11903"),
        ("Wang et al. — Self-Consistency", "https://arxiv.org/abs/2203.11171"),
        ("Liu et al. — Lost in the Middle", "https://arxiv.org/abs/2307.03172"),
    ]
    for index, (label, url) in enumerate(sources):
        col = index // 4
        row = index % 4
        x = 0.72 + col * 6.05
        y = 1.39 + row * 1.24
        add_rect(slide, x, y, 5.72, 0.92, fill=THEME.white, line=THEME.mist)
        add_text(slide, f"0{index + 1}", x + 0.23, y + 0.23, 0.36, 0.21, size=10, color=THEME.teal if col == 0 else THEME.blue, bold=True)
        box = add_text(slide, label, x + 0.72, y + 0.16, 4.66, 0.25, size=13.5, color=THEME.ink, bold=True)
        box.text_frame.paragraphs[0].runs[0].hyperlink.address = url
        box = add_text(slide, url.replace("https://", ""), x + 0.72, y + 0.51, 4.66, 0.20, size=8.4, color=THEME.blue)
        box.text_frame.paragraphs[0].runs[0].hyperlink.address = url


def validate_source() -> None:
    source = SOURCE_PATH.read_text(encoding="utf-8")
    required_fragments = [
        DEMO_1_SHORT,
        DEMO_1_FULL,
        DEMO_2.splitlines()[0],
        DEMO_3.splitlines()[0],
        DEMO_4.splitlines()[0],
        DEMO_5.splitlines()[0],
        DEMO_6.splitlines()[0],
        DEMO_7.splitlines()[0],
        DEMO_8[0],
    ]
    missing = [fragment for fragment in required_fragments if fragment not in source]
    if missing:
        raise ValueError(f"Source Markdown no longer contains expected demo prompts: {missing}")


def validate_presentation(path: Path, expected_slides: int) -> None:
    check = Presentation(path)
    if len(check.slides) != expected_slides:
        raise ValueError(f"Expected {expected_slides} slides, found {len(check.slides)}")
    empty_slides: list[int] = []
    for index, slide in enumerate(check.slides, start=1):
        text = " ".join(shape.text for shape in slide.shapes if hasattr(shape, "text"))
        if not text.strip():
            empty_slides.append(index)
    if empty_slides:
        raise ValueError(f"Slides with no text: {empty_slides}")


def build_presentation(output_path: Path) -> int:
    validate_source()
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    prs.core_properties.title = "從模糊指令到 Agent 產品：Prompt 架構、技巧與實戰"
    prs.core_properties.subject = "Prompt Engineering 與 Agent 產品化"
    prs.core_properties.author = "OpenAI Codex"
    prs.core_properties.keywords = "Prompt Engineering, Context Engineering, Agent, Codex"
    prs.core_properties.comments = f"Generated from {SOURCE_PATH.relative_to(ROOT)}"

    build_title_slide(prs)
    build_opening_slides(prs)
    build_context_slides(prs)
    build_architecture_slides(prs)
    build_technique_slides(prs)
    build_agent_slides(prs)
    build_demo_intro(prs)
    build_demo_slides(prs)
    build_closing_slides(prs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)
    expected_slides = len(prs.slides)
    validate_presentation(output_path, expected_slides)
    return expected_slides


def render_preview(pptx_path: Path, preview_path: Path) -> tuple[int, Path]:
    render_dir = Path("/tmp") / f"{pptx_path.stem}-render"
    render_dir.mkdir(parents=True, exist_ok=True)
    profile_dir = Path("/tmp") / f"{pptx_path.stem}-libreoffice"
    profile_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "libreoffice",
        "--headless",
        f"-env:UserInstallation=file://{profile_dir}",
        "--convert-to",
        "pdf",
        "--outdir",
        str(render_dir),
        str(pptx_path),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    pdf_path = render_dir / f"{pptx_path.stem}.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(f"LibreOffice did not create {pdf_path}: {completed.stdout} {completed.stderr}")

    import fitz

    document = fitz.open(pdf_path)
    thumb_w = 400
    thumb_h = 225
    columns = 4
    rows = math.ceil(len(document) / columns)
    gap = 16
    label_h = 28
    sheet = Image.new(
        "RGB",
        (columns * thumb_w + (columns + 1) * gap, rows * (thumb_h + label_h) + (rows + 1) * gap),
        "#D7DEE8",
    )
    draw = ImageDraw.Draw(sheet)
    for index, page in enumerate(document):
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1.25, 1.25), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        col = index % columns
        row = index // columns
        x = gap + col * (thumb_w + gap)
        y = gap + row * (thumb_h + label_h + gap)
        canvas = Image.new("RGB", (thumb_w, thumb_h), "white")
        canvas.paste(image, ((thumb_w - image.width) // 2, (thumb_h - image.height) // 2))
        sheet.paste(canvas, (x, y))
        draw.text((x + 6, y + thumb_h + 5), f"Slide {index + 1}", fill="#18253A")
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(preview_path, quality=92)
    return len(document), pdf_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Prompt Architecture PowerPoint deck.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preview", type=Path, help="Optional contact-sheet preview path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output.resolve()
    slide_count = build_presentation(output_path)
    print(f"pptx={output_path}")
    print(f"slides={slide_count}")
    print(f"bytes={output_path.stat().st_size}")
    if args.preview:
        preview_path = args.preview.resolve()
        rendered_pages, pdf_path = render_preview(output_path, preview_path)
        if rendered_pages != slide_count:
            raise ValueError(f"Rendered {rendered_pages} pages for {slide_count} slides")
        print(f"rendered_pages={rendered_pages}")
        print(f"pdf={pdf_path}")
        print(f"preview={preview_path}")


if __name__ == "__main__":
    main()
