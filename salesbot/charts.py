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
    width, left, right, top = 640, 190, 56, 44
    bar_height, bar_gap, group_gap = 14, 2, 14
    group_height = len(series) * (bar_height + bar_gap) - bar_gap
    plot_height = len(rows) * (group_height + group_gap) - group_gap
    height = top + plot_height + 44
    plot_width = width - left - right

    def x_of(value: float) -> float:
        return left + (value / max_value) * plot_width

    def fmt(value: float) -> str:
        return f"{value:.0%}" if percent else f"{value:.2f}"

    body: list[str] = []
    # Grid lines and labels at 0%, 25%, 50%, 75% and 100% of max_value
    for i in range(5):
        tick = max_value * i / 4
        body.append(
            f'<line x1="{x_of(tick):.1f}" y1="{top - 4}" x2="{x_of(tick):.1f}" y2="{top + plot_height + 4}" stroke="{GRID}" stroke-width="1"/>'
            f'<text x="{x_of(tick):.1f}" y="{top + plot_height + 20}" fill="{MUTED}" text-anchor="middle">{fmt(tick)}</text>'
        )
    body.append(
        f'<text x="{left + plot_width / 2:.1f}" y="{height - 6}" fill="{MUTED}" text-anchor="middle">{escape(axis_label)}</text>'
    )

    if len(series) > 1:
        # Legend above the plot; the next entry starts after an estimated 7 px per character
        legend_x = left
        for name, color in zip(series, SERIES):
            body.append(
                f'<rect x="{legend_x}" y="14" width="10" height="10" rx="2" fill="{color}"/>'
                f'<text x="{legend_x + 15}" y="23" fill="{TEXT}">{escape(name)}</text>'
            )
            legend_x += 15 + 7 * len(name) + 24

    group_y = top
    for label, values in rows:
        body.append(
            f'<text x="{left - 10}" y="{group_y + group_height / 2 + 4:.1f}" fill="{TEXT}" text-anchor="end">{escape(label)}</text>'
        )
        for j, value in enumerate(values):
            bar_y = group_y + j * (bar_height + bar_gap)
            if value is None:
                body.append(f'<text x="{left + 4}" y="{bar_y + bar_height - 3}" fill="{MUTED}">n/a</text>')
                continue
            # At least 2 px wide, so a zero still shows as a sliver
            x_end = max(x_of(value), left + 2)
            body.append(
                f'<path d="M{left},{bar_y} H{x_end - 3:.1f} q3,0 3,3 V{bar_y + bar_height - 3} q0,3 -3,3 H{left} Z" fill="{SERIES[j]}">'
                f"<title>{escape(label)}, {escape(series[j])}: {fmt(value)}</title></path>"
                f'<text x="{x_end + 6:.1f}" y="{bar_y + bar_height - 3}" fill="{TEXT}">{fmt(value)}</text>'
            )
        group_y += group_height + group_gap
    return _svg(width, height, "".join(body), title)


def _rate_or_none(block: dict, key: str) -> float | None:
    """The rate stored under `key`, or None where the method has no such metric."""
    return block[key]["rate"] if key in block else None


def _top1_and_topk(block: dict, k: int) -> list[float | None]:
    return [_rate_or_none(block, "top1"), _rate_or_none(block, f"top{k}")]


def hit_rate_chart(metrics: dict) -> str:
    """Top-1 and top-k exact-reply rates of every method."""
    k = metrics["top_k"]
    baselines = metrics["baselines"]
    rows = [
        ("Classifier", _top1_and_topk(metrics["classifier"], k)),
        ("Semantic search", _top1_and_topk(metrics["semantic"], k)),
        # The app returns one reply per message, so the rule has no top-k
        ("Agreement rule (app)", [_rate_or_none(metrics["combined"], "top1"), None]),
        ("TF-IDF reply match", _top1_and_topk(baselines["tfidf_response"], k)),
        ("TF-IDF nearest question", _top1_and_topk(baselines["tfidf_question"], k)),
    ]
    experiments = metrics.get("experiments", {})
    if "semantic_question" in experiments:
        rows.insert(3, ("Nearest question (meaning)", _top1_and_topk(experiments["semantic_question"], k)))
    return bar_chart(rows, ["Top-1", f"Top-{k}"], "Exact reply found, held-out test messages", "Share of test messages")


def agreement_k_chart(metrics: dict) -> str:
    """Exact-reply rate of the agreement rule for each number of semantic matches it checks."""
    sweep = metrics.get("experiments", {}).get("agreement_k", {})
    rows = []
    for k, result in sweep.items():
        label = f"Top {k}"
        if int(k) == metrics["top_k"]:
            label += " (in use)"
        rows.append((label, [result["rate"]]))
    # Fit the axis to the largest rate with room for its label; the 5% floor avoids a zero-width axis
    largest_rate = max([result["rate"] for result in sweep.values()] + [0.05])
    return bar_chart(
        rows,
        ["Exact reply"],
        "Semantic matches the rule checks",
        "Share of test messages",
        max_value=min(1.0, largest_rate * 1.25),
    )


def token_f1_chart(metrics: dict) -> str:
    """Mean token F1 of every method's first reply."""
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
