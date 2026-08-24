"""Build a Traditional Chinese executive deck for CV-versus-YOLO box results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "reports" / "cv_yolo_bbox_comparison_report_zh_tw.pptx"
SLIDE_WIDTH = 13.333
SLIDE_HEIGHT = 7.5
FONT = "Microsoft JhengHei"


@dataclass(frozen=True)
class Theme:
    navy: RGBColor = RGBColor(17, 31, 52)
    navy_2: RGBColor = RGBColor(30, 53, 83)
    ink: RGBColor = RGBColor(28, 42, 61)
    muted: RGBColor = RGBColor(92, 108, 127)
    paper: RGBColor = RGBColor(247, 249, 252)
    white: RGBColor = RGBColor(255, 255, 255)
    line: RGBColor = RGBColor(216, 224, 234)
    faint: RGBColor = RGBColor(235, 240, 246)
    teal: RGBColor = RGBColor(17, 153, 142)
    teal_light: RGBColor = RGBColor(219, 244, 241)
    orange: RGBColor = RGBColor(232, 137, 46)
    orange_light: RGBColor = RGBColor(253, 235, 214)
    magenta: RGBColor = RGBColor(215, 34, 185)
    green: RGBColor = RGBColor(38, 181, 93)
    yellow: RGBColor = RGBColor(232, 203, 32)
    red: RGBColor = RGBColor(210, 65, 70)
    red_light: RGBColor = RGBColor(252, 228, 229)
    blue: RGBColor = RGBColor(52, 101, 196)


THEME = Theme()


@dataclass(frozen=True)
class GroupData:
    name: str
    summary: dict[str, object]
    rows: list[dict[str, str]]

    @property
    def detected(self) -> list[dict[str, str]]:
        return [row for row in self.rows if row["detected"] == "True"]

    def statistic(self, metric: str, value: str = "mean") -> float:
        statistics_by_metric = self.summary["statistics"]
        assert isinstance(statistics_by_metric, dict)
        metric_statistics = statistics_by_metric[metric]
        assert isinstance(metric_statistics, dict)
        result = metric_statistics[value]
        assert isinstance(result, (int, float))
        return float(result)

    def row_by_rank(self, metric: str, rank: str) -> dict[str, str]:
        ordered = sorted(self.detected, key=lambda row: float(row[metric]))
        if rank == "best":
            return ordered[-1]
        if rank == "worst":
            return ordered[0]
        if rank == "median":
            median_value = self.statistic(metric, "median")
            return min(ordered, key=lambda row: abs(float(row[metric]) - median_value))
        raise ValueError(f"Unknown rank: {rank}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_group(workspace: Path, name: str) -> GroupData:
    analysis_dir = workspace / "experiments" / name / "bbox_analysis"
    summary = json.loads((analysis_dir / "summary.json").read_text(encoding="utf-8"))
    with (analysis_dir / "metrics.csv").open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if len(rows) != int(summary["total_rows"]):
        raise ValueError(f"{name}: metrics row count does not match summary")
    return GroupData(name, summary, rows)


def set_background(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    size: float = 16,
    color: RGBColor = THEME.ink,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin: float = 0.04,
) -> object:
    shape = slide.shapes.add_textbox(
        Inches(x),
        Inches(y),
        Inches(width),
        Inches(height),
    )
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_after = Pt(0)
    run = paragraph.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return shape


def add_rect(
    slide,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    fill: RGBColor,
    line: RGBColor | None = None,
    radius: bool = True,
    transparency: int = 0,
) -> object:
    shape_type = (
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE
        if radius
        else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    )
    shape = slide.shapes.add_shape(
        shape_type,
        Inches(x),
        Inches(y),
        Inches(width),
        Inches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.fill.transparency = transparency
    shape.line.color.rgb = line or fill
    shape.line.width = Pt(1)
    return shape


def add_line(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: RGBColor = THEME.line,
    width: float = 1,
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
    return line


def add_circle(
    slide,
    x: float,
    y: float,
    diameter: float,
    *,
    fill: RGBColor,
    line: RGBColor | None = None,
    transparency: int = 0,
) -> object:
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.OVAL,
        Inches(x),
        Inches(y),
        Inches(diameter),
        Inches(diameter),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.fill.transparency = transparency
    shape.line.color.rgb = line or fill
    return shape


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    title_shape = add_text(slide, title, 0.65, 0.34, 12.0, 0.56, size=26.5, bold=True)
    title_shape.text_frame.word_wrap = False
    if subtitle:
        add_text(slide, subtitle, 0.67, 0.87, 11.7, 0.32, size=11.5, color=THEME.muted)
    add_line(slide, 0.67, 1.18, 12.67, 1.18, color=THEME.line, width=1)


def add_footer(slide, page: int, *, dark: bool = False) -> None:
    color = RGBColor(168, 181, 198) if dark else THEME.muted
    add_text(
        slide,
        "CV–YOLO bbox 成果報告｜N / F / F_light 分別評估",
        0.67,
        7.15,
        6.2,
        0.2,
        size=8.5,
        color=color,
    )
    page_shape = add_text(
        slide,
        str(page),
        11.25,
        7.15,
        1.4,
        0.2,
        size=8.5,
        color=color,
        align=PP_ALIGN.RIGHT,
    )
    page_shape.text_frame.word_wrap = False


def add_card(
    slide,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    title: str,
    value: str,
    note: str,
    accent: RGBColor,
    value_size: float = 27,
) -> None:
    add_rect(slide, x, y, width, height, fill=THEME.white, line=THEME.line)
    add_rect(slide, x, y, 0.08, height, fill=accent, line=accent, radius=False)
    add_text(slide, title, x + 0.23, y + 0.18, width - 0.4, 0.28, size=11, color=THEME.muted)
    add_text(slide, value, x + 0.22, y + 0.53, width - 0.4, 0.5, size=value_size, bold=True, color=accent)
    add_text(slide, note, x + 0.23, y + 1.13, width - 0.43, height - 1.28, size=11.5, color=THEME.ink)


def add_progress_bar(
    slide,
    x: float,
    y: float,
    width: float,
    value: float,
    *,
    color: RGBColor,
    label: str,
    detail: str,
) -> None:
    add_text(slide, label, x, y - 0.05, 1.05, 0.3, size=16, bold=True)
    add_rect(slide, x + 1.05, y, width, 0.28, fill=THEME.faint, line=THEME.faint, radius=True)
    add_rect(
        slide,
        x + 1.05,
        y,
        max(0.05, width * value),
        0.28,
        fill=color,
        line=color,
        radius=True,
    )
    add_text(slide, f"{value:.1%}", x + 1.05 + width + 0.15, y - 0.06, 0.8, 0.35, size=16, bold=True, color=color)
    add_text(slide, detail, x + 1.05, y + 0.38, width + 0.8, 0.38, size=11.5, color=THEME.muted)


def add_picture_contain(
    slide,
    path: Path,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    background: RGBColor = THEME.navy,
) -> object:
    add_rect(slide, x, y, width, height, fill=background, line=THEME.line, radius=False)
    with Image.open(path) as image:
        image_width, image_height = image.size
    scale = min(width / image_width, height / image_height)
    rendered_width = image_width * scale
    rendered_height = image_height * scale
    return slide.shapes.add_picture(
        str(path),
        Inches(x + (width - rendered_width) / 2.0),
        Inches(y + (height - rendered_height) / 2.0),
        width=Inches(rendered_width),
        height=Inches(rendered_height),
    )


def add_panel_title(slide, title: str, x: float, y: float, width: float, color: RGBColor) -> None:
    add_rect(slide, x, y, 0.1, 0.35, fill=color, line=color, radius=False)
    add_text(slide, title, x + 0.2, y - 0.01, width - 0.2, 0.34, size=16, bold=True)


def add_scatter(
    slide,
    rows: Sequence[Mapping[str, str]],
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    limit: float,
    color: RGBColor,
    title: str,
) -> None:
    add_rect(slide, x, y, width, height, fill=THEME.white, line=THEME.line, radius=False)
    center_x = x + width / 2.0
    center_y = y + height / 2.0
    add_line(slide, x + 0.18, center_y, x + width - 0.18, center_y, color=THEME.muted, width=0.8)
    add_line(slide, center_x, y + 0.18, center_x, y + height - 0.18, color=THEME.muted, width=0.8)
    for row in rows:
        delta_x = float(row["center_delta_x"])
        delta_y = float(row["center_delta_y"])
        point_x = x + width * (delta_x + limit) / (2.0 * limit)
        point_y = y + height * (limit - delta_y) / (2.0 * limit)
        point_x = min(max(point_x, x + 0.03), x + width - 0.08)
        point_y = min(max(point_y, y + 0.03), y + height - 0.08)
        add_circle(slide, point_x - 0.035, point_y - 0.035, 0.07, fill=color, line=color, transparency=25)
    add_text(slide, title, x, y - 0.35, width, 0.3, size=14, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, f"−{limit:.0f}", x - 0.05, y + height + 0.04, 0.5, 0.2, size=8.5, color=THEME.muted)
    add_text(slide, "0", center_x - 0.1, y + height + 0.04, 0.25, 0.2, size=8.5, color=THEME.muted, align=PP_ALIGN.CENTER)
    add_text(slide, f"+{limit:.0f}px → X", x + width - 0.65, y + height + 0.04, 0.75, 0.2, size=8.5, color=THEME.muted, align=PP_ALIGN.RIGHT)
    add_text(slide, "Y 正值向下", x + 0.08, y + 0.06, 0.85, 0.2, size=8.5, color=THEME.muted)


def add_metric_bar(
    slide,
    x: float,
    y: float,
    width: float,
    *,
    label: str,
    n_value: float,
    f_value: float,
    maximum: float,
    formatter: str = ".3f",
) -> None:
    add_text(slide, label, x, y, 1.35, 0.3, size=11.5, bold=True)
    bar_x = x + 1.45
    track_width = width - 2.35
    add_rect(slide, bar_x, y + 0.02, track_width, 0.12, fill=THEME.faint, line=THEME.faint, radius=True)
    add_rect(slide, bar_x, y + 0.02, max(0.03, track_width * n_value / maximum), 0.12, fill=THEME.teal, line=THEME.teal, radius=True)
    add_text(slide, format(n_value, formatter), x + width - 0.82, y - 0.07, 0.8, 0.25, size=10.5, color=THEME.teal, bold=True, align=PP_ALIGN.RIGHT)
    add_rect(slide, bar_x, y + 0.23, track_width, 0.12, fill=THEME.faint, line=THEME.faint, radius=True)
    add_rect(slide, bar_x, y + 0.23, max(0.03, track_width * f_value / maximum), 0.12, fill=THEME.orange, line=THEME.orange, radius=True)
    add_text(slide, format(f_value, formatter), x + width - 0.82, y + 0.14, 0.8, 0.25, size=10.5, color=THEME.orange, bold=True, align=PP_ALIGN.RIGHT)


def add_definition_table(
    slide,
    rows: Sequence[tuple[str, str, str]],
    *,
    x: float = 0.68,
    y: float = 1.4,
    width: float = 11.98,
    row_height: float = 0.5,
) -> None:
    columns = (2.75, 3.0, width - 5.75)
    headers = ("欄位", "計算／方向", "自然語言意義")
    colors = (THEME.navy_2, THEME.navy_2, THEME.navy_2)
    current_y = y
    current_x = x
    for header, column_width, color in zip(headers, columns, colors):
        add_rect(slide, current_x, current_y, column_width, 0.43, fill=color, line=THEME.white, radius=False)
        add_text(slide, header, current_x + 0.08, current_y + 0.07, column_width - 0.16, 0.25, size=11.5, bold=True, color=THEME.white)
        current_x += column_width
    current_y += 0.43
    for index, (field, calculation, meaning) in enumerate(rows):
        fill = THEME.white if index % 2 == 0 else THEME.paper
        current_x = x
        display_field = field.replace("_", "_\u200b").replace("/", "/\u200b")
        for text, column_width in zip((display_field, calculation, meaning), columns):
            add_rect(slide, current_x, current_y, column_width, row_height, fill=fill, line=THEME.line, radius=False)
            add_text(
                slide,
                text,
                current_x + 0.08,
                current_y + 0.07,
                column_width - 0.16,
                row_height - 0.1,
                size=10.2,
                color=THEME.ink,
                bold=(current_x == x),
                valign=MSO_ANCHOR.MIDDLE,
            )
            current_x += column_width
        current_y += row_height


def format_statistic(metric: str, value: float) -> str:
    if metric in {
        "confidence",
        "area_ratio",
        "iou",
        "normalized_region_difference",
    }:
        return f"{value:.3f}"
    if metric in {
        "model_area",
        "area_delta",
        "intersection_area",
        "union_area",
        "symmetric_difference_area",
    }:
        return f"{value:.0f}"
    return f"{value:.2f}"


def add_statistics_table(
    slide,
    data: GroupData,
    metrics: Sequence[str],
    *,
    y: float = 1.48,
    row_height: float = 0.4,
) -> None:
    headers = ("metric", "n", "mean", "median", "std", "min", "max", "p05", "p95")
    columns = (2.35, 0.58, 1.29, 1.29, 1.29, 1.29, 1.29, 1.29, 1.29)
    x = 0.68
    all_values: list[tuple[str, ...]] = [headers]
    for metric in metrics:
        stats = data.summary["statistics"][metric]
        assert isinstance(stats, dict)
        all_values.append(
            (
                metric,
                str(int(stats["count"])),
                *(format_statistic(metric, float(stats[key])) for key in headers[2:]),
            )
        )
    canvas_width = 1435
    target_height = 0.42 + len(metrics) * row_height
    canvas_height = round(canvas_width * target_height / sum(columns))
    header_pixels = round(canvas_height * 0.42 / target_height)
    available_row_pixels = canvas_height - header_pixels
    data_font_size = max(13, min(18, round(available_row_pixels / len(metrics)) - 9))
    image = Image.new("RGB", (canvas_width, canvas_height), tuple(THEME.paper))
    draw = ImageDraw.Draw(image)
    font_candidates = (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    )
    bold_candidates = (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
    )
    font_path = next((path for path in font_candidates if path.exists()), None)
    bold_path = next((path for path in bold_candidates if path.exists()), font_path)
    regular_font = ImageFont.truetype(str(font_path), data_font_size) if font_path else ImageFont.load_default()
    bold_font = ImageFont.truetype(str(bold_path), data_font_size) if bold_path else regular_font
    header_font = ImageFont.truetype(str(bold_path), max(15, data_font_size)) if bold_path else bold_font
    scale = canvas_width / sum(columns)
    pixel_columns = [round(width * scale) for width in columns]
    pixel_columns[-1] += canvas_width - sum(pixel_columns)
    navy = tuple(THEME.navy_2)
    ink = tuple(THEME.ink)
    white = tuple(THEME.white)
    paper = tuple(THEME.paper)
    line = tuple(THEME.line)
    for row_index, values in enumerate(all_values):
        top = 0 if row_index == 0 else header_pixels + round((row_index - 1) * available_row_pixels / len(metrics))
        bottom = header_pixels if row_index == 0 else header_pixels + round(row_index * available_row_pixels / len(metrics))
        fill = navy if row_index == 0 else (white if row_index % 2 else paper)
        left = 0
        for column_index, (text, width) in enumerate(zip(values, pixel_columns)):
            right = left + width
            draw.rectangle((left, top, right, bottom), fill=fill, outline=white if row_index == 0 else line, width=1)
            if row_index == 0:
                draw.text(((left + right) / 2, (top + bottom) / 2), text, fill=white, font=header_font, anchor="mm")
            elif column_index == 0:
                draw.text((left + 8, (top + bottom) / 2), text, fill=ink, font=bold_font, anchor="lm")
            else:
                draw.text((right - 8, (top + bottom) / 2), text, fill=ink, font=regular_font, anchor="rm")
            left = right
    stream = BytesIO()
    image.save(stream, format="PNG")
    stream.seek(0)
    slide.shapes.add_picture(
        stream,
        Inches(x),
        Inches(y),
        width=Inches(sum(columns)),
        height=Inches(target_height),
    )


def crop_image_path(workspace: Path, group: str, row: Mapping[str, str]) -> Path:
    return (
        workspace
        / "experiments"
        / group
        / "model_bbox_visuals"
        / "crop"
        / f"{row['pin_name']}.png"
    )


def correlation(rows: Sequence[Mapping[str, str]], first: str, second: str) -> float:
    x_values = [float(row[first]) for row in rows]
    y_values = [float(row[second]) for row in rows]
    mean_x = statistics.fmean(x_values)
    mean_y = statistics.fmean(y_values)
    numerator = sum(
        (x_value - mean_x) * (y_value - mean_y)
        for x_value, y_value in zip(x_values, y_values)
    )
    denominator = math.sqrt(
        sum((value - mean_x) ** 2 for value in x_values)
        * sum((value - mean_y) ** 2 for value in y_values)
    )
    return numerator / denominator if denominator else 0.0


def build_deck(workspace: Path, output_path: Path) -> Path:
    n_data = load_group(workspace, "N")
    f_data = load_group(workspace, "F")
    light_data = load_group(workspace, "F_light")
    presentation = Presentation()
    presentation.slide_width = Inches(SLIDE_WIDTH)
    presentation.slide_height = Inches(SLIDE_HEIGHT)
    blank = presentation.slide_layouts[6]

    # 1 — Cover
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.navy)
    add_rect(slide, 0, 0, 0.18, SLIDE_HEIGHT, fill=THEME.teal, line=THEME.teal, radius=False)
    add_text(slide, "CV × YOLO", 0.8, 0.88, 4.5, 0.5, size=17, color=THEME.teal, bold=True)
    add_text(slide, "Pin bbox 偵測成果與對比報告", 0.78, 1.47, 8.4, 0.9, size=34, color=THEME.white, bold=True)
    add_text(slide, "綠色 CV 輸出框與 YOLO 模型框的定位、重疊與風險分析", 0.82, 2.45, 8.8, 0.5, size=17, color=RGBColor(201, 213, 228))
    add_rect(slide, 0.82, 3.27, 4.4, 0.43, fill=THEME.navy_2, line=THEME.navy_2)
    add_text(slide, "資料：N 73 張｜F 183 張｜F_light 403 張", 1.02, 3.35, 4.0, 0.24, size=12, color=THEME.white, bold=True)
    add_text(slide, "報告日期｜2026-08-12", 0.82, 6.62, 3.4, 0.3, size=11, color=RGBColor(168, 181, 198))
    # Decorative nested boxes communicate the coordinate alignment.
    add_rect(slide, 9.42, 1.3, 2.55, 2.55, fill=THEME.navy, line=THEME.yellow, radius=False)
    add_rect(slide, 9.93, 1.77, 1.5, 1.42, fill=THEME.navy, line=THEME.green, radius=False)
    add_rect(slide, 10.17, 2.05, 1.08, 0.9, fill=THEME.navy, line=THEME.magenta, radius=False)
    add_circle(slide, 10.67, 2.43, 0.1, fill=THEME.green, line=THEME.green)
    add_text(slide, "180×180 input", 9.4, 4.08, 2.6, 0.25, size=10.5, color=THEME.yellow, align=PP_ALIGN.CENTER)
    add_text(slide, "CV bbox", 9.4, 4.4, 2.6, 0.25, size=10.5, color=THEME.green, align=PP_ALIGN.CENTER)
    add_text(slide, "YOLO bbox", 9.4, 4.72, 2.6, 0.25, size=10.5, color=THEME.magenta, align=PP_ALIGN.CENTER)
    add_footer(slide, 1, dark=True)

    # 2 — Executive summary
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "主管摘要：三組資料呈現不同的失效模式", "N / F / F_light 應分別評估；跨組差異用於找改善方向，不直接宣告因果")
    summary_cards = (
        (0.68, "N｜偵測覆蓋率", "98.6%", "平均 IoU 0.295｜YOLO 面積 1.60×", THEME.teal),
        (4.45, "F｜偵測覆蓋率", "48.6%", "平均 IoU 0.517｜94 張 miss", THEME.orange),
        (8.22, "F_light｜偵測覆蓋率", "89.8%", "平均 IoU 0.431｜YOLO 面積 0.47×", THEME.blue),
    )
    for x, title, value, note, accent in summary_cards:
        add_card(slide, x, 1.45, 3.45, 1.55, title=title, value=value, note=note, accent=accent, value_size=26)
    add_panel_title(slide, "三個管理層結論", 0.68, 3.42, 4.0, THEME.navy_2)
    conclusions = (
        ("01", "N｜覆蓋率成熟，定位與框尺寸是主要問題", "平均向左 7 px、向下 15 px；YOLO 面積平均比 CV 大 60%。", THEME.teal),
        ("02", "F｜成功框最接近 CV，但漏檢仍是首要風險", "只有 89/183 張成功；成功框中位 IoU 0.534，但 p05 已降到 0。", THEME.orange),
        ("03", "F_light｜覆蓋率大幅提高，但 bbox 明顯偏小", "362/403 張成功、平均中心距離最低；YOLO 面積平均僅 CV 的 47.5%。", THEME.blue),
    )
    for index, (number, title, note, accent) in enumerate(conclusions):
        y = 3.93 + index * 0.88
        add_circle(slide, 0.75, y, 0.42, fill=accent, line=accent)
        add_text(slide, number, 0.75, y + 0.09, 0.42, 0.2, size=10, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, title, 1.38, y - 0.01, 6.0, 0.28, size=14.5, bold=True)
        add_text(slide, note, 1.38, y + 0.32, 10.8, 0.28, size=11.5, color=THEME.muted)
    add_footer(slide, 2)

    # 3 — Method and coordinates
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "比較方法：先還原綠色 CV bbox，再與 YOLO 對齊", "所有幾何計算均在同一個 180×180 crop-local 座標系完成")
    steps = (
        ("1", "定位模型 crop", "檔名 cx/cy 是 input 中心\n左上角 = (cx−90, cy−90)", THEME.yellow),
        ("2", "還原 CV bbox", "分離綠色像素並取 3-pixel\n框線的中心位置", THEME.green),
        ("3", "讀取 YOLO bbox", "CSV 的 x1/y1/x2/y2 已是\n180×180 local 座標", THEME.magenta),
        ("4", "計算差異", "中心距離、寬高面積、IoU\n與區域差異", THEME.blue),
    )
    for index, (number, title, note, accent) in enumerate(steps):
        x = 0.68 + index * 2.18
        add_rect(slide, x, 1.55, 1.92, 1.65, fill=THEME.white, line=THEME.line)
        add_circle(slide, x + 0.13, 1.72, 0.38, fill=accent, line=accent)
        add_text(slide, number, x + 0.13, 1.81, 0.38, 0.18, size=10, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, title, x + 0.62, 1.73, 1.12, 0.3, size=13.5, bold=True)
        add_text(slide, note, x + 0.14, 2.22, 1.62, 0.7, size=10.5, color=THEME.muted, align=PP_ALIGN.CENTER)
        if index < len(steps) - 1:
            add_text(slide, "→", x + 1.92, 2.16, 0.28, 0.3, size=19, color=THEME.muted, bold=True, align=PP_ALIGN.CENTER)
    example_row = n_data.row_by_rank("iou", "best")
    example_path = crop_image_path(workspace, "N", example_row)
    add_picture_contain(slide, example_path, 9.65, 1.48, 2.55, 2.55)
    add_text(slide, "範例：綠框＝CV 輸出｜紫框＝YOLO", 9.45, 4.12, 2.95, 0.3, size=10.5, color=THEME.muted, align=PP_ALIGN.CENTER)
    add_panel_title(slide, "座標與顏色的正確意義", 0.68, 3.75, 5.0, THEME.navy_2)
    legends = (
        (THEME.yellow, "黃色框", "YOLO 實際吃到的 180×180 input"),
        (THEME.green, "綠色框／十字", "CV 輸出 bbox 與中心"),
        (THEME.magenta, "紫紅色框", "YOLO 模型輸出 bbox"),
        (THEME.blue, "藍色框", "CV 的 input ROI，不作為輸出真值框"),
    )
    for index, (color, label, meaning) in enumerate(legends):
        y = 4.25 + index * 0.56
        add_rect(slide, 0.78, y + 0.02, 0.28, 0.18, fill=THEME.paper, line=color, radius=False)
        add_text(slide, label, 1.22, y - 0.02, 1.35, 0.25, size=11.5, bold=True)
        add_text(slide, meaning, 2.72, y - 0.02, 5.65, 0.25, size=11.5, color=THEME.muted)
    add_rect(slide, 8.95, 4.63, 3.28, 1.28, fill=THEME.orange_light, line=THEME.orange)
    add_text(slide, "重要限制", 9.16, 4.82, 1.1, 0.28, size=13, bold=True, color=THEME.orange)
    add_text(slide, "本報告以 CV 綠框作為比較基準；它是工程 proxy，不等同人工標註 ground truth。", 9.16, 5.19, 2.82, 0.55, size=11.5)
    add_footer(slide, 3)

    # 4 — Detection coverage
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "偵測覆蓋率：F_light 明顯高於 F，但仍須控制條件驗證", "detected=True 只代表模型有產生 bbox，不代表 bbox 與 CV 重疊良好")
    coverage_rows = (
        (1.65, n_data, "N pin", THEME.teal, "72 / 73 張有 YOLO bbox；僅 1 張 miss。"),
        (2.88, f_data, "F pin", THEME.orange, "89 / 183 張有 YOLO bbox；94 張 miss。"),
        (4.11, light_data, "F_light", THEME.blue, "362 / 403 張有 YOLO bbox；41 張 miss。"),
    )
    for y, data, label, color, detail in coverage_rows:
        add_progress_bar(slide, 0.9, y, 6.8, float(data.summary["detection_rate"]), color=color, label=label, detail=detail)
    add_rect(slide, 9.7, 1.48, 2.72, 4.38, fill=THEME.white, line=THEME.line)
    add_text(slide, "自然語言解讀", 9.95, 1.78, 2.1, 0.34, size=15, bold=True)
    interpretations = (
        ("N", "『看得到』已非瓶頸，應改善框的位置與尺寸。", THEME.teal),
        ("F", "每兩張約一張漏檢，量產風險首先來自無輸出。", THEME.orange),
        ("F_light", "接近九成有框；相較 F 高 41.2pp，但不能只憑此歸因照明。", THEME.blue),
    )
    for index, (label, meaning, color) in enumerate(interpretations):
        y = 2.32 + index * 1.03
        add_text(slide, label, 9.94, y, 0.82, 0.3, size=11.8, bold=True, color=color)
        add_text(slide, meaning, 10.82, y - 0.02, 1.31, 0.72, size=10.5)
    add_rect(slide, 0.9, 5.55, 8.25, 0.82, fill=THEME.faint, line=THEME.line)
    add_text(slide, "管理意義", 1.15, 5.76, 1.0, 0.3, size=13, bold=True, color=THEME.navy_2)
    add_text(slide, "覆蓋率回答『有沒有框』；IoU 與中心距離才回答『框得準不準』，兩者必須一起驗收。", 2.18, 5.72, 6.55, 0.36, size=12.2)
    add_footer(slide, 4)

    # 5 — Center deviation
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "中心偏差：F_light 平均誤差最低；F 仍有最嚴重長尾", "center_delta = YOLO 中心 − 綠色 CV 中心；X 正值向右、Y 正值向下")
    scatter_groups = (
        (n_data, 0.65, 45, THEME.teal, "N｜±45 px"),
        (f_data, 4.55, 120, THEME.orange, "F｜±120 px"),
        (light_data, 8.45, 80, THEME.blue, "F_light｜±80 px"),
    )
    for data, x, limit, color, title in scatter_groups:
        add_scatter(slide, data.detected, x, 1.82, 3.32, 3.32, limit=limit, color=color, title=title)
        direction_x = data.statistic("center_delta_x")
        direction_y = data.statistic("center_delta_y")
        horizontal = f"向右 {abs(direction_x):.1f}" if direction_x >= 0 else f"向左 {abs(direction_x):.1f}"
        vertical = f"向下 {abs(direction_y):.1f}" if direction_y >= 0 else f"向上 {abs(direction_y):.1f}"
        add_rect(slide, x, 5.52, 3.32, 0.92, fill=THEME.white, line=color)
        add_text(slide, f"平均 {horizontal} px、{vertical} px", x + 0.16, 5.68, 3.0, 0.27, size=11.5, bold=True, color=color, align=PP_ALIGN.CENTER)
        add_text(slide, f"平均距離 {data.statistic('center_distance'):.1f} px｜p95 {data.statistic('center_distance', 'p95'):.1f} px", x + 0.16, 6.02, 3.0, 0.24, size=10.5, color=THEME.muted, align=PP_ALIGN.CENTER)
    add_footer(slide, 5)

    # 6 — IoU and size
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "框重疊與尺寸：F 重疊最佳；F_light 的框最明顯偏小", "IoU 越接近 1 越一致；area_ratio = YOLO 面積 ÷ CV 面積")
    comparison_groups = (
        (n_data, 0.68, THEME.teal, "定位重疊偏低，且 YOLO 框平均偏大。"),
        (f_data, 4.48, THEME.orange, "成功偵測時重疊最佳，但低端仍有 IoU=0。"),
        (light_data, 8.28, THEME.blue, "覆蓋率提高，但 YOLO 框平均只有 CV 的 47.5%。"),
    )
    for data, x, color, interpretation in comparison_groups:
        add_rect(slide, x, 1.48, 3.38, 4.95, fill=THEME.white, line=THEME.line)
        add_panel_title(slide, data.name, x + 0.22, 1.75, 2.8, color)
        add_text(slide, "平均 IoU", x + 0.25, 2.3, 1.25, 0.25, size=11, color=THEME.muted)
        add_text(slide, f"{data.statistic('iou'):.3f}", x + 1.62, 2.22, 1.25, 0.42, size=23, bold=True, color=color, align=PP_ALIGN.RIGHT)
        add_text(slide, "中位 IoU", x + 0.25, 2.85, 1.25, 0.25, size=11, color=THEME.muted)
        add_text(slide, f"{data.statistic('iou', 'median'):.3f}", x + 1.62, 2.8, 1.25, 0.35, size=17, bold=True, align=PP_ALIGN.RIGHT)
        add_text(slide, "p05 IoU", x + 0.25, 3.3, 1.25, 0.25, size=11, color=THEME.muted)
        add_text(slide, f"{data.statistic('iou', 'p05'):.3f}", x + 1.62, 3.25, 1.25, 0.35, size=17, bold=True, align=PP_ALIGN.RIGHT)
        add_line(slide, x + 0.25, 3.75, x + 3.1, 3.75)
        add_text(slide, "YOLO / CV 面積", x + 0.25, 3.98, 1.5, 0.25, size=11, color=THEME.muted)
        add_text(slide, f"{data.statistic('area_ratio'):.2f}×", x + 1.75, 3.9, 1.12, 0.4, size=20, bold=True, color=color, align=PP_ALIGN.RIGHT)
        add_text(slide, "平均寬高差", x + 0.25, 4.48, 1.25, 0.25, size=11, color=THEME.muted)
        add_text(slide, f"{data.statistic('width_delta'):+.1f} / {data.statistic('height_delta'):+.1f} px", x + 1.42, 4.46, 1.45, 0.3, size=12.5, bold=True, align=PP_ALIGN.RIGHT)
        add_rect(slide, x + 0.23, 5.07, 2.92, 0.92, fill=THEME.paper, line=color)
        add_text(slide, interpretation, x + 0.42, 5.27, 2.54, 0.5, size=10.8, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_footer(slide, 6)

    # 7 — Best examples
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "代表案例：三組資料都存在高度對齊的成功框", "圖片均為原始 180×180 crop 的 4× 放大視圖")
    best_examples = (
        (n_data, 0.65, THEME.teal, THEME.teal_light),
        (f_data, 4.55, THEME.orange, THEME.orange_light),
        (light_data, 8.45, THEME.blue, THEME.faint),
    )
    for data, x, color, fill in best_examples:
        row = data.row_by_rank("iou", "best")
        add_picture_contain(slide, crop_image_path(workspace, data.name, row), x, 1.52, 3.55, 3.55)
        add_rect(slide, x, 5.07, 3.55, 1.15, fill=fill, line=color)
        add_text(slide, f"{data.name} 最佳案例", x + 0.18, 5.25, 1.45, 0.25, size=12.5, bold=True, color=color)
        add_text(slide, f"IoU {float(row['iou']):.3f}｜中心距離 {float(row['center_distance']):.1f} px", x + 0.18, 5.62, 3.18, 0.25, size=10.8)
        add_text(slide, f"YOLO / CV 面積 {float(row['area_ratio']):.2f}×", x + 0.18, 5.91, 3.18, 0.22, size=10.5, color=THEME.muted)
    add_footer(slide, 7)

    # 8 — Median examples
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "中位數案例：呈現各組最接近 median IoU 的典型結果", "median 比 mean 更不容易被少數極端值影響，適合代表一般情況")
    median_examples = (
        (n_data, 0.65, THEME.teal, THEME.teal_light),
        (f_data, 4.55, THEME.orange, THEME.orange_light),
        (light_data, 8.45, THEME.blue, THEME.faint),
    )
    for data, x, color, fill in median_examples:
        row = data.row_by_rank("iou", "median")
        add_picture_contain(slide, crop_image_path(workspace, data.name, row), x, 1.52, 3.55, 3.55)
        add_rect(slide, x, 5.07, 3.55, 1.22, fill=fill, line=color)
        add_text(slide, f"{data.name} median IoU 案例", x + 0.18, 5.23, 2.2, 0.25, size=12.2, bold=True, color=color)
        add_text(slide, f"IoU {float(row['iou']):.3f}｜中心距離 {float(row['center_distance']):.1f} px", x + 0.18, 5.57, 3.18, 0.25, size=10.7)
        add_text(slide, f"conf {float(row['confidence']):.3f}｜YOLO / CV 面積 {float(row['area_ratio']):.2f}×", x + 0.18, 5.87, 3.18, 0.24, size=10.4, color=THEME.muted)
    add_text(slide, "案例挑選規則：在 detected=True 的樣本中，選擇 IoU 最接近該組 summary median 的一張。", 1.0, 6.5, 11.3, 0.28, size=11.5, color=THEME.muted, align=PP_ALIGN.CENTER)
    add_footer(slide, 8)

    # 9 — Failure cases and confidence
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "風險案例：三組資料的 Confidence 都不足以代表定位品質", "confidence 是模型『有把握偵測到』的程度，不是與 CV bbox 一致性的分數")
    risk_examples = (
        (n_data, 0.65, THEME.teal),
        (f_data, 4.55, THEME.orange),
        (light_data, 8.45, THEME.blue),
    )
    for data, x, color in risk_examples:
        row = data.row_by_rank("iou", "worst")
        corr = correlation(data.detected, "confidence", "iou")
        add_picture_contain(slide, crop_image_path(workspace, data.name, row), x, 1.52, 3.55, 3.55)
        add_rect(slide, x, 5.07, 3.55, 1.2, fill=THEME.red_light, line=THEME.red)
        add_text(slide, f"{data.name} 最差 IoU 案例", x + 0.18, 5.23, 1.75, 0.25, size=12.2, bold=True, color=THEME.red)
        add_text(slide, f"conf {float(row['confidence']):.3f}｜IoU {float(row['iou']):.3f}｜距離 {float(row['center_distance']):.1f}px", x + 0.18, 5.58, 3.18, 0.25, size=10.6)
        add_text(slide, f"confidence–IoU 相關係數 {corr:+.2f}", x + 0.18, 5.9, 3.18, 0.24, size=10.5, color=color, bold=True)
    add_text(slide, "管理結論：Confidence 只能作為偵測篩選；定位品質仍需另外設定 IoU 與中心距離門檻。", 1.2, 6.5, 10.9, 0.3, size=12.5, bold=True, color=THEME.red, align=PP_ALIGN.CENTER)
    add_footer(slide, 9)

    # 10 — Recommendations
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "建議行動：依三組主要失效模式排定改善順序", "CV 綠框是本次工程比較基準；正式量產門檻仍應由人工 ground truth 校準")
    action_panels = (
        (
            0.65,
            "N｜先校正定位",
            THEME.teal,
            (
                "釐清向左 7 px、向下 15 px 的系統性偏移來源。",
                "統一 CV 與標註端的 bbox 邊界定義。",
                "補強低 IoU、但高 confidence 的定位困難案例。",
            ),
        ),
        (
            4.55,
            "F｜先降低漏檢",
            THEME.orange,
            (
                "先將 94 張 miss 依亮度、位置、遮擋與姿態分類。",
                "補齊 miss 型態資料後，再校正 confidence 門檻。",
                "針對 IoU=0 與 86 px 長尾加入 hard negatives。",
            ),
        ),
        (
            8.45,
            "F_light｜先修框偏小",
            THEME.blue,
            (
                "核對 YOLO 框僅為 CV 面積 47.5% 的邊界定義。",
                "檢查 crop、resize 與標註流程是否造成框縮小。",
                "固定其他條件後，再驗證照明對覆蓋率的實際貢獻。",
            ),
        ),
    )
    for x, title, color, actions in action_panels:
        add_rect(slide, x, 1.46, 3.55, 4.2, fill=THEME.white, line=THEME.line)
        add_rect(slide, x, 1.46, 3.55, 0.58, fill=color, line=color, radius=False)
        add_text(slide, title, x + 0.2, 1.61, 3.15, 0.25, size=14.5, bold=True, color=THEME.white)
        for index, action in enumerate(actions, start=1):
            y = 2.35 + (index - 1) * 0.98
            add_circle(slide, x + 0.23, y, 0.34, fill=color, line=color)
            add_text(slide, str(index), x + 0.23, y + 0.08, 0.34, 0.17, size=9, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)
            add_text(slide, action, x + 0.72, y - 0.02, 2.58, 0.68, size=11.1)
    add_rect(slide, 0.65, 5.88, 11.35, 0.78, fill=THEME.navy_2, line=THEME.navy_2)
    add_text(slide, "共同治理", 0.9, 6.08, 1.05, 0.25, size=12.5, bold=True, color=THEME.white)
    add_text(
        slide,
        "人工 GT 驗證集  •  各組獨立門檻  •  miss／低 IoU 回歸測試  •  confidence 不取代定位品質",
        2.0,
        6.07,
        9.7,
        0.28,
        size=11.3,
        color=THEME.white,
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, 10)

    # 11 — Final architecture conclusion
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "最終結論：N / F × Step1 / Step2 應訓練四個獨立模型", "四類圖片的用途、目標邊界與影像分布不同；共用模型會迫使一組權重同時折衷四種任務")
    add_text(slide, "Pin 類型", 0.74, 1.46, 1.1, 0.28, size=12, bold=True, color=THEME.muted, align=PP_ALIGN.CENTER)
    add_rect(slide, 1.9, 1.38, 2.45, 0.52, fill=THEME.navy_2, line=THEME.navy_2, radius=False)
    add_rect(slide, 4.47, 1.38, 2.45, 0.52, fill=THEME.navy_2, line=THEME.navy_2, radius=False)
    add_text(slide, "Step1", 1.9, 1.51, 2.45, 0.25, size=13.5, bold=True, color=THEME.white, align=PP_ALIGN.CENTER)
    add_text(slide, "Step2", 4.47, 1.51, 2.45, 0.25, size=13.5, bold=True, color=THEME.white, align=PP_ALIGN.CENTER)
    quadrant_rows = (
        (2.04, "N", (("N × Step1", "n_step1.pt", THEME.teal_light, THEME.teal), ("N × Step2", "n_step2.pt", THEME.faint, THEME.blue))),
        (3.62, "F", (("F × Step1", "f_step1.pt", THEME.orange_light, THEME.orange), ("F × Step2", "f_step2.pt", THEME.red_light, THEME.red))),
    )
    for y, pin_type, cells in quadrant_rows:
        add_rect(slide, 0.74, y, 1.02, 1.36, fill=THEME.white, line=THEME.line)
        add_text(slide, pin_type, 0.74, y + 0.45, 1.02, 0.4, size=22, bold=True, align=PP_ALIGN.CENTER)
        for cell_index, (label, model_name, fill, color) in enumerate(cells):
            x = 1.9 + cell_index * 2.57
            add_rect(slide, x, y, 2.45, 1.36, fill=fill, line=color)
            add_text(slide, label, x + 0.18, y + 0.26, 2.09, 0.3, size=14, bold=True, color=color, align=PP_ALIGN.CENTER)
            add_text(slide, model_name, x + 0.18, y + 0.75, 2.09, 0.28, size=12, color=THEME.ink, align=PP_ALIGN.CENTER)
    add_rect(slide, 7.42, 1.38, 5.18, 3.6, fill=THEME.white, line=THEME.line)
    add_panel_title(slide, "程式端模型切換", 7.7, 1.7, 4.55, THEME.magenta)
    routing_steps = (
        ("1", "讀取 pin_type：N 或 F"),
        ("2", "讀取 process_step：Step1 或 Step2"),
        ("3", "以 (pin_type, process_step) 查表載入權重"),
        ("4", "各模型獨立設定 threshold 與版本"),
    )
    for index, (number, text) in enumerate(routing_steps):
        y = 2.3 + index * 0.56
        add_circle(slide, 7.75, y, 0.3, fill=THEME.magenta, line=THEME.magenta)
        add_text(slide, number, 7.75, y + 0.07, 0.3, 0.16, size=8.5, bold=True, color=THEME.white, align=PP_ALIGN.CENTER)
        add_text(slide, text, 8.22, y - 0.01, 3.95, 0.32, size=11.2)
    add_rect(slide, 7.73, 4.48, 4.56, 0.72, fill=THEME.navy, line=THEME.navy)
    add_text(slide, "model = registry[(pin_type, process_step)]", 7.94, 4.69, 4.14, 0.25, size=10.6, color=THEME.white, align=PP_ALIGN.CENTER)
    add_rect(slide, 0.74, 5.48, 11.86, 1.05, fill=THEME.navy_2, line=THEME.navy_2)
    add_text(slide, "決策原則", 1.0, 5.77, 1.2, 0.28, size=13.5, bold=True, color=THEME.white)
    add_text(slide, "四個模型分開訓練、驗證、定門檻與版控；程式若收到未知組合，應明確報錯，不可默認套用其他模型。", 2.18, 5.72, 9.92, 0.4, size=12, color=THEME.white, align=PP_ALIGN.CENTER)
    add_footer(slide, 11)

    # 12 — Appendix: identity and coordinate fields
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "附錄 A｜來源、狀態與座標欄位", "global 指原始 2448×2048 圖片；local 指 180×180 模型 crop")
    add_definition_table(
        slide,
        (
            ("pin_name / image_path", "CSV key／圖片路徑", "每一列對應哪一張來源圖片。"),
            ("detected", "True / False", "YOLO 是否有產生 bbox；False 就是 miss。"),
            ("confidence", "0～1", "模型對『有偵測到』的把握，不代表 bbox 一定準。"),
            ("input_center_x/y_global", "檔名 cx / cy", "CV input 與 180×180 crop 的中心；不是綠框中心。"),
            ("crop_left/top_global", "cx−90 / cy−90", "模型 crop 左上角在原始圖片的位置。"),
            ("cv_x1/y1/x2/y2_global", "由綠色框線像素還原", "CV 輸出 bbox 在原始圖片上的四條邊。"),
            ("cv_center_x/y_global", "CV bbox 兩邊平均", "綠色 CV bbox 的實際中心點。"),
            ("cv_*_local", "CV global − crop 左上角", "把綠框轉進與 YOLO 相同的 180×180 座標。"),
            ("model_*_local", "CSV x1/y1/x2/y2", "YOLO bbox 在模型 crop 內的四條邊。"),
        ),
        row_height=0.55,
    )
    add_footer(slide, 12)

    # 13 — Appendix: edge and center metrics
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "附錄 B｜邊界與中心差異", "所有 delta 都是 YOLO − CV；正負號用來判斷偏移方向")
    add_definition_table(
        slide,
        (
            ("left_edge_delta", "model x1 − cv x1", "正值＝YOLO 左邊界更靠右；負值＝更靠左。"),
            ("top_edge_delta", "model y1 − cv y1", "正值＝YOLO 上邊界更靠下；負值＝更靠上。"),
            ("right_edge_delta", "model x2 − cv x2", "正值＝YOLO 右邊界更靠右；負值＝更靠左。"),
            ("bottom_edge_delta", "model y2 − cv y2", "正值＝YOLO 下邊界更靠下；負值＝更靠上。"),
            ("center_delta_x", "YOLO center x − CV center x", "正值偏右，負值偏左；平均值可看系統性水平偏差。"),
            ("center_delta_y", "YOLO center y − CV center y", "正值偏下，負值偏上；平均值可看系統性垂直偏差。"),
            ("abs_center_delta_x/y", "|dx| / |dy|", "只看偏差大小，不區分方向。"),
            ("center_distance", "√(dx²+dy²)", "兩個 bbox 中心相隔幾個 pixel；越小越接近。"),
        ),
        row_height=0.6,
    )
    add_footer(slide, 13)

    # 14 — Appendix: size and overlap metrics
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "附錄 C｜尺寸、面積與重疊指標", "尺寸相同不代表位置相同，因此必須搭配中心距離與 IoU")
    add_definition_table(
        slide,
        (
            ("cv/model_width", "x2 − x1", "CV 或 YOLO bbox 的水平尺寸。"),
            ("cv/model_height", "y2 − y1", "CV 或 YOLO bbox 的垂直尺寸。"),
            ("width/height_delta", "YOLO 尺寸 − CV 尺寸", "正值＝YOLO 較大；負值＝YOLO 較小。"),
            ("cv/model_area", "width × height", "各 bbox 覆蓋的 pixel² 面積。"),
            ("area_delta", "YOLO area − CV area", "正值代表 YOLO 整體框得更大。"),
            ("area_ratio", "YOLO area ÷ CV area", "1＝同面積；1.6＝YOLO 大 60%；0.73＝YOLO 小 27%。"),
            ("intersection_area", "兩框交集", "同時被 CV 與 YOLO 覆蓋的區域。"),
            ("union_area", "兩框聯集", "兩框合併後總共覆蓋的區域。"),
            ("iou", "intersection ÷ union", "0＝不重疊，1＝完全一致；越高越好。"),
            ("symmetric_difference_area", "只被其中一框覆蓋", "兩框不同區域的 pixel²；越小越好。"),
            ("normalized_region_difference", "差異面積 ÷ union = 1−IoU", "0＝完全一致，1＝完全不重疊；越低越好。"),
        ),
        row_height=0.43,
    )
    add_footer(slide, 14)

    # 15 — Appendix: summary statistics and chart reading
    slide = presentation.slides.add_slide(blank)
    set_background(slide, THEME.paper)
    add_title(slide, "附錄 D｜Summary 統計與圖表怎麼讀", "bbox 統計只納入 detected=True；miss 只計入 detection rate")
    add_definition_table(
        slide,
        (
            ("total/detected/missed_rows", "總數／有框／無框", "描述資料量與漏檢規模。"),
            ("detection_rate", "detected ÷ total", "多少比例圖片成功產生 YOLO bbox。"),
            ("count", "有效數值筆數", "有多少 detected bbox 參與該項統計。"),
            ("mean", "算術平均", "看整體趨勢；容易受極端值影響。"),
            ("median", "第 50 百分位", "典型案例，比 mean 更不受少數異常值影響。"),
            ("std", "母體標準差", "越大代表結果越分散、穩定度越差。"),
            ("min / max", "最小／最大", "觀察完整範圍與極端案例。"),
            ("p05 / p95", "第 5／95 百分位", "低端與高端尾巴；p95 距離適合看較差 5% 的風險。"),
        ),
        y=1.36,
        row_height=0.48,
    )
    add_rect(slide, 0.68, 5.92, 11.98, 0.72, fill=THEME.white, line=THEME.line)
    add_text(slide, "圖表閱讀", 0.9, 6.13, 1.0, 0.25, size=12.5, bold=True, color=THEME.navy_2)
    add_text(slide, "中心散點越靠近原點越好；IoU 分布越靠近 1 越好；confidence–IoU 若無明顯上升關係，代表 confidence 不能替代定位驗收。", 2.0, 6.08, 10.25, 0.35, size=11.5)
    add_footer(slide, 15)

    # 16–20 — Complete detected-row statistics with section guides
    location_metrics = (
        "confidence",
        "left_edge_delta",
        "top_edge_delta",
        "right_edge_delta",
        "bottom_edge_delta",
        "center_delta_x",
        "center_delta_y",
        "abs_center_delta_x",
        "abs_center_delta_y",
        "center_distance",
    )
    size_metrics = (
        "model_width",
        "model_height",
        "width_delta",
        "height_delta",
        "model_area",
        "area_delta",
        "area_ratio",
    )
    overlap_metrics = (
        "intersection_area",
        "union_area",
        "iou",
        "symmetric_difference_area",
        "normalized_region_difference",
    )
    all_statistics_metrics = location_metrics + size_metrics + overlap_metrics
    page = 16
    for group_index, data in enumerate((n_data, f_data, light_data)):
        if group_index:
            slide = presentation.slides.add_slide(blank)
            set_background(slide, THEME.paper)
            add_title(
                slide,
                f"統計導讀｜{data.name}",
                "下一頁列出全部 detected-row 統計；本頁先呈現最重要的三個讀法",
            )
            add_card(
                slide,
                0.8,
                1.55,
                3.55,
                1.65,
                title="偵測覆蓋率",
                value=f"{float(data.summary['detection_rate']):.1%}",
                note=f"{data.summary['detected_rows']} detected / {data.summary['missed_rows']} miss",
                accent=THEME.orange if data.name == "F" else THEME.blue,
            )
            add_card(
                slide,
                4.88,
                1.55,
                3.55,
                1.65,
                title="中位 IoU",
                value=f"{data.statistic('iou', 'median'):.3f}",
                note=f"p05 {data.statistic('iou', 'p05'):.3f}｜p95 {data.statistic('iou', 'p95'):.3f}",
                accent=THEME.orange if data.name == "F" else THEME.blue,
            )
            add_card(
                slide,
                8.96,
                1.55,
                3.55,
                1.65,
                title="中位中心距離",
                value=f"{data.statistic('center_distance', 'median'):.1f} px",
                note=f"p95 {data.statistic('center_distance', 'p95'):.1f} px",
                accent=THEME.orange if data.name == "F" else THEME.blue,
            )
            add_rect(slide, 0.8, 3.72, 11.71, 1.72, fill=THEME.white, line=THEME.line)
            add_panel_title(slide, "自然語言解讀", 1.08, 4.0, 3.1, THEME.navy_2)
            add_text(slide, f"• YOLO / CV 平均面積比：{data.statistic('area_ratio'):.3f}×", 1.13, 4.55, 4.8, 0.28, size=13)
            add_text(slide, f"• 中心距離平均／標準差：{data.statistic('center_distance'):.2f} / {data.statistic('center_distance', 'std'):.2f} px", 1.13, 4.94, 5.5, 0.28, size=13)
            add_text(slide, "下一頁的 mean、median、std、min、max、p05、p95 可用來判斷整體趨勢、典型案例、穩定度與尾端風險。", 6.25, 4.52, 5.75, 0.72, size=12, color=THEME.muted, valign=MSO_ANCHOR.MIDDLE)
            add_footer(slide, page)
            page += 1
        slide = presentation.slides.add_slide(blank)
        set_background(slide, THEME.paper)
        add_title(
            slide,
            f"完整統計附表｜{data.name}",
            f"total {data.summary['total_rows']}｜detected {data.summary['detected_rows']}｜miss {data.summary['missed_rows']}｜detection rate {float(data.summary['detection_rate']):.1%}；下表僅統計 detected=True",
        )
        add_statistics_table(slide, data, all_statistics_metrics, y=1.36, row_height=0.235)
        add_footer(slide, page)
        page += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(output_path)
    return output_path


def main() -> None:
    args = parse_args()
    workspace = args.workspace_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    result = build_deck(workspace, output)
    print(f"Presentation written to {result}")


if __name__ == "__main__":
    main()
