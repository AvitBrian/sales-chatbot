from __future__ import annotations

from collections.abc import Sequence
from html import escape

# The page sets these variables for light and dark; the fallbacks are used in the README images.
SERIES = ("var(--chart-1, #6b4a8a)", "var(--chart-2, #c2621f)")
TEXT = "var(--ink, #2a1f31)"
MUTED = "var(--muted, #6c5f6e)"
GRID = "var(--border, #ddd4de)"
SURFACE = "var(--chart-surface, #ffffff)"
FONT = "Manrope, system-ui, sans-serif"


def _svg(width: int, height: int, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{escape(title)}" style="max-width:100%;height:auto;font-family:{FONT};font-size:12px">'
        f'<title>{escape(title)}</title><rect width="{width}" height="{height}" style="fill:{SURFACE}"/>{body}</svg>'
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
    for i in range(5):
        tick = max_value * i / 4
        body.append(
            f'<line x1="{x_of(tick):.1f}" y1="{top - 4}" x2="{x_of(tick):.1f}" y2="{top + plot_height + 4}" style="stroke:{GRID}" stroke-width="1"/>'
            f'<text x="{x_of(tick):.1f}" y="{top + plot_height + 20}" style="fill:{MUTED}" text-anchor="middle">{fmt(tick)}</text>'
        )
    body.append(
        f'<text x="{left + plot_width / 2:.1f}" y="{height - 6}" style="fill:{MUTED}" text-anchor="middle">{escape(axis_label)}</text>'
    )

    if len(series) > 1:
        # Legend above the plot; the next entry starts after an estimated 7 px per character
        legend_x = left
        for name, color in zip(series, SERIES):
            body.append(
                f'<rect x="{legend_x}" y="14" width="10" height="10" rx="2" style="fill:{color}"/>'
                f'<text x="{legend_x + 15}" y="23" style="fill:{TEXT}">{escape(name)}</text>'
            )
            legend_x += 15 + 7 * len(name) + 24

    group_y = top
    for label, values in rows:
        body.append(
            f'<text x="{left - 10}" y="{group_y + group_height / 2 + 4:.1f}" style="fill:{TEXT}" text-anchor="end">{escape(label)}</text>'
        )
        for j, value in enumerate(values):
            bar_y = group_y + j * (bar_height + bar_gap)
            if value is None:
                body.append(f'<text x="{left + 4}" y="{bar_y + bar_height - 3}" style="fill:{MUTED}">n/a</text>')
                continue
            # At least 2 px wide, so a zero still shows as a sliver
            x_end = max(x_of(value), left + 2)
            body.append(
                f'<path d="M{left},{bar_y} H{x_end - 3:.1f} q3,0 3,3 V{bar_y + bar_height - 3} q0,3 -3,3 H{left} Z" style="fill:{SERIES[j]}">'
                f"<title>{escape(label)}, {escape(series[j])}: {fmt(value)}</title></path>"
                f'<text x="{x_end + 6:.1f}" y="{bar_y + bar_height - 3}" style="fill:{TEXT}">{fmt(value)}</text>'
            )
        group_y += group_height + group_gap
    return _svg(width, height, "".join(body), title)


def _rate_or_none(block: dict, key: str) -> float | None:
    return block[key]["rate"] if key in block else None


def _top1_and_topk(block: dict, k: int) -> list[float | None]:
    return [_rate_or_none(block, "top1"), _rate_or_none(block, f"top{k}")]


def _methods(metrics: dict) -> list[tuple[str, dict]]:
    return [
        ("App (matcher + BERT re-ranker)", metrics["app"]),
        ("Matcher alone", metrics["matcher"]),
        ("TF-IDF reply match", metrics["baselines"]["tfidf_response"]),
        ("TF-IDF nearest question", metrics["baselines"]["tfidf_question"]),
    ]


def hit_rate_chart(metrics: dict) -> str:
    k = metrics["top_k"]
    rows = [(label, _top1_and_topk(block, k)) for label, block in _methods(metrics)]
    return bar_chart(rows, ["Top-1", f"Top-{k}"], "Exact reply found, held-out test messages", "Share of test messages")


def rule_chart(metrics: dict) -> str:
    rules = metrics["rules"]
    rows = []
    for label, result in rules["options"].items():
        name = f"{label} (in use)" if label == rules["in_use"] else label
        rows.append((name, [result["test_top1"]["rate"]]))
    # Fit the axis to the largest rate with room for its label; the 5% floor avoids a zero-width axis
    largest_rate = max([row[1][0] for row in rows] + [0.05])
    return bar_chart(
        rows,
        ["Exact reply"],
        "Ways of combining the matcher and BERT",
        "Share of test messages",
        max_value=min(1.0, largest_rate * 1.25),
    )


def token_f1_chart(metrics: dict) -> str:
    rows = [(label, [block["token_f1"]]) for label, block in _methods(metrics)]
    return bar_chart(
        rows,
        ["Token F1"],
        "Word overlap with the true reply",
        "Mean token F1 (0 = no shared words, 1 = same words)",
        percent=False,
    )
