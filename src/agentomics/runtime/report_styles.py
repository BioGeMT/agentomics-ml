from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, Table, TableStyle

from agentomics.runtime.report_data import RunMeta


_STYLE_DIR = Path(__file__).parent
_STYLE_CONFIG = yaml.safe_load((_STYLE_DIR / "report_styles.yaml").read_text(encoding="utf-8"))
REPORT_PALETTE = _STYLE_CONFIG["palette"]


def apply_pub_style() -> None:
    plt.style.use(_STYLE_DIR / "report.mplstyle")


def pdf_color(name: str):
    return colors.HexColor(REPORT_PALETTE[name])


def build_styles():
    styles = getSampleStyleSheet()
    for name, definition in _STYLE_CONFIG["paragraph_styles"].items():
        properties = dict(definition)
        parent_name = properties.pop("parent")
        for key in ("textColor", "backColor"):
            color_name = properties.get(key)
            if color_name is not None:
                properties[key] = pdf_color(color_name)
        styles.add(
            ParagraphStyle(
                name=name,
                parent=styles[parent_name],
                **properties,
            )
        )
    return styles


def escape_report_text(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def format_metric(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        if abs(value) >= 1e6 or (abs(value) > 0 and abs(value) < 1e-3):
            return f"{value:.3g}"
        return f"{value:.6g}"
    return str(value)


def run_meta_flowables(meta: RunMeta):
    rows = [
        ("Agent ID", meta.agent_id),
        ("Model", meta.model_name),
        ("Dataset", meta.dataset),
        ("Task", meta.task_type),
        ("Optimized Metric", meta.val_metric or "—"),
        (
            "Split Allowed Iterations",
            meta.split_allowed_iterations if meta.split_allowed_iterations is not None else "—",
        ),
        (
            "Exploration Iterations",
            meta.exploration_iterations if meta.exploration_iterations is not None else "—",
        ),
    ]
    data = [[key, str(value)] for key, value in rows]

    table = Table(data, colWidths=[5 * cm, 10 * cm], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("BACKGROUND", (0, 0), (0, -1), pdf_color("pale_blue")),
                ("TEXTCOLOR", (0, 0), (0, -1), pdf_color("navy")),
                ("BACKGROUND", (1, 0), (1, -1), pdf_color("white")),
                ("GRID", (0, 0), (-1, -1), 0.35, pdf_color("grid")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table
