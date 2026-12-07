from __future__ import annotations

import matplotlib.pyplot as plt
from cycler import cycler
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, Table, TableStyle

from agentomics.runtime.report_data import RunMeta


REPORT_PALETTE = {
    "navy": "#17324D",
    "teal": "#007F86",
    "green": "#00876C",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "slate": "#526575",
    "grid": "#D5DEE5",
    "pale_blue": "#EAF1F5",
    "pale_teal": "#DCEFEA",
    "pale_gold": "#FFF1CC",
    "pale_gray": "#F3F6F8",
    "white": "#FFFFFF",
}

_PARAGRAPH_STYLES = {
    "H1": {
        "parent": "Heading1",
        "fontName": "Helvetica-Bold",
        "fontSize": 18,
        "textColor": "navy",
        "spaceAfter": 12,
    },
    "H2": {
        "parent": "Heading2",
        "fontName": "Helvetica-Bold",
        "fontSize": 13,
        "textColor": "teal",
        "spaceBefore": 12,
        "spaceAfter": 6,
    },
    "Body": {
        "parent": "BodyText",
        "fontName": "Helvetica",
        "fontSize": 10,
        "leading": 14,
        "textColor": "slate",
        "spaceAfter": 6,
    },
    "Muted": {
        "parent": "BodyText",
        "fontName": "Helvetica",
        "fontSize": 9.5,
        "leading": 12,
        "textColor": "slate",
        "spaceAfter": 6,
    },
    "Quote": {
        "parent": "BodyText",
        "fontName": "Helvetica-Oblique",
        "fontSize": 9.8,
        "leading": 13,
        "textColor": "navy",
        "leftIndent": 14,
        "spaceBefore": 4,
        "spaceAfter": 8,
    },
    "MiniHeader": {
        "parent": "Body",
        "fontName": "Helvetica-Bold",
        "fontSize": 10.5,
        "textColor": "teal",
        "spaceBefore": 8,
        "spaceAfter": 4,
    },
    "CodeBlock": {
        "parent": "BodyText",
        "fontName": "Courier",
        "fontSize": 9,
        "leading": 11,
        "textColor": "navy",
        "backColor": "pale_gray",
        "borderPadding": 6,
        "spaceBefore": 4,
        "spaceAfter": 8,
    },
}

_PLOT_STYLE = {
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "figure.figsize": (6.2, 4.0),
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.8,
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "lines.markersize": 4,
    "axes.labelcolor": REPORT_PALETTE["navy"],
    "xtick.color": REPORT_PALETTE["slate"],
    "ytick.color": REPORT_PALETTE["slate"],
    "text.color": REPORT_PALETTE["navy"],
    "figure.facecolor": REPORT_PALETTE["white"],
    "axes.facecolor": REPORT_PALETTE["white"],
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
}


def apply_pub_style() -> None:
    style = _PLOT_STYLE | {"grid.color": REPORT_PALETTE["grid"]}
    style["axes.prop_cycle"] = cycler(
        color=[
            REPORT_PALETTE[name]
            for name in ("teal", "vermilion", "navy", "orange", "green")
        ]
    )
    plt.rcParams.update(style)


def pdf_color(name: str):
    return colors.HexColor(REPORT_PALETTE[name])


def build_styles():
    styles = getSampleStyleSheet()
    for name, definition in _PARAGRAPH_STYLES.items():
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
