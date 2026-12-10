"""Plain SVG charts of the evaluation results (no plotting library)."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

SERIES = ("#257de0", "#f47230")
TEXT = "#1f2328"
MUTED = "#59636e"
GRID = "#d1d9e0"
SURFACE = "#ffffff"
FONT = "Mona Sans, -apple-system, BlinkMacSystemFont, Segoe UI, Noto Sans, Helvetica, Arial, sans-serif"


def _svg(width: int, height: int, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{escape(title)}" style="max-width:100%;height:auto;font-family:{FONT};font-size:12px">'
        f'<title>{escape(title)}</title><rect width="{width}" height="{height}" fill="{SURFACE}"/>{body}</svg>'
    )


def bar_chart(
    rows: Sequence[tuple[str, Sequence[float | None]]],
    series: Sequence[str],
    title: str,
    axis_label: str,
    max_value: float = 1.0,
    percent: bool = True,
) -> str:
    """Horizontal grouped bars: one row per method, one bar per series (None = not applicable)."""
    w, left, right, top = 640, 190, 56, 44
    bar_h, gap, group_gap = 14, 2, 14
    group_h = len(series) * (bar_h + gap) - gap
    plot_h = len(rows) * (group_h + group_gap) - group_gap
    h = top + plot_h + 44
    pw = w - left - right

    def sx(value: float) -> float:
        return left + (value / max_value) * pw

    def fmt(value: float) -> str:
        return f"{value:.0%}" if percent else f"{value:.2f}"

    body: list[str] = []
    for i in range(5):
        t = max_value * i / 4
        body.append(
            f'<line x1="{sx(t):.1f}" y1="{top - 4}" x2="{sx(t):.1f}" y2="{top + plot_h + 4}" stroke="{GRID}" stroke-width="1"/>'
            f'<text x="{sx(t):.1f}" y="{top + plot_h + 20}" fill="{MUTED}" text-anchor="middle">{fmt(t)}</text>'
        )
    body.append(
        f'<text x="{left + pw / 2:.1f}" y="{h - 6}" fill="{MUTED}" text-anchor="middle">{escape(axis_label)}</text>'
    )

    if len(series) > 1:
        cursor = left
        for name, color in zip(series, SERIES):
            body.append(
                f'<rect x="{cursor}" y="14" width="10" height="10" rx="2" fill="{color}"/>'
                f'<text x="{cursor + 15}" y="23" fill="{TEXT}">{escape(name)}</text>'
            )
            cursor += 15 + 7 * len(name) + 24

    y = top
    for label, values in rows:
        body.append(
            f'<text x="{left - 10}" y="{y + group_h / 2 + 4:.1f}" fill="{TEXT}" text-anchor="end">{escape(label)}</text>'
        )
        for j, value in enumerate(values):
            by = y + j * (bar_h + gap)
            if value is None:
                body.append(f'<text x="{left + 4}" y="{by + bar_h - 3}" fill="{MUTED}">n/a</text>')
                continue
            x_end = max(sx(value), left + 2)
            body.append(
                f'<path d="M{left},{by} H{x_end - 3:.1f} q3,0 3,3 V{by + bar_h - 3} q0,3 -3,3 H{left} Z" fill="{SERIES[j]}">'
                f"<title>{escape(label)}, {escape(series[j])}: {fmt(value)}</title></path>"
                f'<text x="{x_end + 6:.1f}" y="{by + bar_h - 3}" fill="{TEXT}">{fmt(value)}</text>'
            )
        y += group_h + group_gap
    return _svg(w, h, "".join(body), title)


def hit_rate_chart(metrics: dict) -> str:
    k = metrics["top_k"]

    def get(block: dict, key: str):
        return block[key]["rate"] if key in block else None

    rows = [
        ("Classifier", [get(metrics["classifier"], "top1"), get(metrics["classifier"], f"top{k}")]),
        ("Semantic search", [get(metrics["semantic"], "top1"), get(metrics["semantic"], f"top{k}")]),
        ("Agreement rule (app)", [get(metrics["combined"], "top1"), None]),
        (
            "TF-IDF reply match",
            [
                get(metrics["baselines"]["tfidf_response"], "top1"),
                get(metrics["baselines"]["tfidf_response"], f"top{k}"),
            ],
        ),
        (
            "TF-IDF nearest question",
            [
                get(metrics["baselines"]["tfidf_question"], "top1"),
                get(metrics["baselines"]["tfidf_question"], f"top{k}"),
            ],
        ),
    ]
    if "semantic_question" in metrics.get("experiments", {}):
        block = metrics["experiments"]["semantic_question"]
        rows.insert(3, ("Nearest question (meaning)", [get(block, "top1"), get(block, f"top{k}")]))
    return bar_chart(rows, ["Top-1", f"Top-{k}"], "Exact reply found, held-out test messages", "Share of test messages")


def agreement_k_chart(metrics: dict) -> str:
    sweep = metrics.get("experiments", {}).get("agreement_k", {})
    rows = [(f"Top {k}" + (" (in use)" if int(k) == metrics["top_k"] else ""), [r["rate"]]) for k, r in sweep.items()]
    top = max([r["rate"] for r in sweep.values()] + [0.05])
    return bar_chart(
        rows,
        ["Exact reply"],
        "Semantic matches the rule checks",
        "Share of test messages",
        max_value=min(1.0, top * 1.25),
    )


def token_f1_chart(metrics: dict) -> str:
    rows = [
        ("Classifier", [metrics["classifier"]["token_f1"]]),
        ("Semantic search", [metrics["semantic"]["token_f1"]]),
        ("Agreement rule (app)", [metrics["combined"]["token_f1"]]),
        ("TF-IDF reply match", [metrics["baselines"]["tfidf_response"]["token_f1"]]),
        ("TF-IDF nearest question", [metrics["baselines"]["tfidf_question"]["token_f1"]]),
    ]
    if "semantic_question" in metrics.get("experiments", {}):
        rows.insert(3, ("Nearest question (meaning)", [metrics["experiments"]["semantic_question"]["token_f1"]]))
    return bar_chart(
        rows,
        ["Token F1"],
        "Word overlap with the true reply",
        "Mean token F1 (0 = no shared words, 1 = same words)",
        percent=False,
    )
