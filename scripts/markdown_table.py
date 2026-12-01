"""Format numeric reports as Markdown tables."""


def show(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "○" if value else "×"
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def grid(header: list, rows: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(show(v) for v in row) + " |" for row in rows] + [""]
