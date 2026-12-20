"""Re-align the right edges of ASCII box diagrams in Markdown code blocks.

Notes often contain diagrams drawn with box-drawing characters::

    ┌──────────────┐
    │ §3.1 数据     │   <- one column too wide
    └──────────────┘

They were aligned by eye in an editor where a CJK character is about 1.7
columns wide, so under any fixed rule some rows stick out. This script fixes
the text to one rule: East Asian Wide/Fullwidth characters take two columns,
everything else one. For every box, the corners and ``┬`` of its top border
fix the target columns; each row inside the box gets its border characters
moved onto those columns by adding or removing spaces just before them.
Only spaces change; text is never touched.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("fix_ascii_boxes")

FENCE_RE = re.compile(
    r"^(?P<open>(?P<f>`{3,}|~{3,})[^\n]*\n)(?P<body>.*?)(?=^(?P=f)[`~]*[ \t]*$)",
    re.MULTILINE | re.DOTALL,
)
TOP_RE = re.compile(r"┌[─┬]*┐")
BORDER = frozenset("│├┤└┘┌┐┬┴┼")
ARROWHEADS = frozenset("▶►>→")  # 指向边框的箭头：箭杆可以伸缩
HLINE_LEFT = frozenset("─┌├┬┼└┴")  # 右边接着横线的字符
HLINE_RIGHT = frozenset("─┐┤┬┼┘┴")  # 左边接着横线的字符
TOLERANCE = 5  # 一行里最多差几列还算「这条边」；更远的认为是别的线
MAX_ROUNDS = 8  # 加宽之后要再对齐一遍；嵌套的框可能要多轮


def char_width(ch: str) -> int:
    """Return the display width of ``ch``: 2 for East Asian Wide/Fullwidth, else 1."""
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def columns(line: str) -> list[int]:
    """Return the starting display column of every character in ``line``."""
    out, col = [], 0
    for ch in line:
        out.append(col)
        col += char_width(ch)
    return out


@dataclass
class Box:
    """A box tracked down the block: its target border columns and its rows."""

    cols: list[int]
    start: int  # 上边框所在行号
    end: int | None = None  # 最后一行（下边框）行号


@dataclass
class Miss:
    """A border that could not be put on its target column."""

    box: Box
    row: int
    target: int
    need: int | None  # 这一列要往右挪几列才放得下这一行；None 表示找不到这条边


@dataclass
class Report:
    """What a run changed and what it could not fix."""

    lines_changed: int = 0
    failures: list[str] = field(default_factory=list)


def _nearest(
    line: str, target: int, start: int, lo: int = -TOLERANCE, hi: int = TOLERANCE
) -> int | None:
    """Index of the border char at or after ``start`` closest to ``target``, within [lo, hi]."""
    cols = columns(line)
    near = [
        k for k in range(start, len(line)) if line[k] in BORDER and lo <= cols[k] - target <= hi
    ]
    return min(near, key=lambda k: abs(cols[k] - target), default=None)


def _run(line: str, k: int, floor: int) -> tuple[int, int, str]:
    """The stretchable run right before index ``k``: spaces, or a ``─`` line.

    One arrowhead pointing at the border (``──▶│``) is skipped, so arrows can
    stretch too.

    Returns:
        ``(start, end, fill)``: the run is ``line[start:end]``, made of ``fill``.
    """
    end = k
    if end > floor and line[end - 1] in ARROWHEADS:
        end -= 1
    fill = "─" if end > floor and line[end - 1] == "─" else " "
    j = end
    while j > floor and line[j - 1] == fill:
        j -= 1
    return j, end, fill


def _room(line: str, k: int, floor: int) -> int:
    """How many columns the border at index ``k`` can move left.

    A ``─`` run keeps at least one ``─``; a space run keeps one space after text.
    """
    j, end, fill = _run(line, k, floor)
    if fill == "─":
        keep = 1
    else:
        keep = 0 if j == floor or line[j - 1] in BORDER or line[j - 1] == "─" else 1
    return max(end - j - keep, 0)


def _shift(line: str, k: int, target: int, floor: int) -> str | None:
    """Move the char at index ``k`` onto column ``target`` by stretching the run before it.

    Returns None when the run is too short to move it that far left.
    """
    delta = target - columns(line)[k]
    _, end, fill = _run(line, k, floor)
    if delta >= 0:
        return line[:end] + fill * delta + line[end:]
    if _room(line, k, floor) < -delta:
        return None
    return line[: end + delta] + line[end:]


def _match(cols: list[int], targets: list[int]) -> list[int | None]:
    """Match targets to border chars in order, following the row's drift.

    When one box in a row is too wide, every border to its right is off by the
    same amount. So the cost of a match is the *change* in drift (char column
    minus target) from the previous match, not the distance itself; a target
    that cannot be matched within ``TOLERANCE`` of that drift costs
    ``TOLERANCE + 1``. Matching in order also stops a box's right edge from
    taking the left edge of a neighbour one space away.

    Args:
        cols: Display columns of the border chars of a row, left to right.
        targets: Sorted target columns.

    Returns:
        For each target, the index into ``cols`` it is matched to, or None.
    """
    n, m, skip = len(targets), len(cols), TOLERANCE + 1
    # best[(i, j)]：第 i 个目标配第 j 个字符时，前 i 个目标的最小代价
    best: dict[tuple[int, int], tuple[int, tuple[int, int] | None]] = {}
    for i in range(n):
        for j in range(m):
            drift = cols[j] - targets[i]
            options: list[tuple[int, tuple[int, int] | None]] = []
            if abs(drift) <= TOLERANCE:  # 作为这一行第一个配上的目标
                options.append((i * skip + abs(drift), None))
            for (pi, pj), (c, _) in best.items():
                change = abs(drift - (cols[pj] - targets[pi]))
                if pi < i and pj < j and change <= TOLERANCE:
                    options.append((c + (i - pi - 1) * skip + change, (pi, pj)))
            if options:
                best[i, j] = min(options, key=lambda o: o[0])
    out: list[int | None] = [None] * n
    ends = [(c + (n - 1 - i) * skip, (i, j)) for (i, j), (c, _) in best.items()]
    if not ends or min(ends)[0] >= n * skip:
        return out
    node: tuple[int, int] | None = min(ends)[1]
    while node is not None:
        out[node[0]] = node[1]
        node = best[node][1]
    return out


def _far_border(line: str, idx: list[int], after: int, target: int) -> int | None:
    """The next unused border char (``idx[after]``) if it is within reach of ``target``."""
    cols = columns(line)
    if after >= len(idx) or abs(cols[idx[after]] - target) > 4 * TOLERANCE:
        return None
    return idx[after]


def fix_line(line: str, targets: list[int]) -> tuple[str, list[tuple[int, int | None]]]:
    """Put the border chars of ``line`` onto ``targets`` (sorted columns), left to right.

    Returns:
        The fixed line and, for each target that failed, how many columns it
        would have to move right for this row to fit (None if no border found).
    """
    idx = [k for k, ch in enumerate(line) if ch in BORDER]
    cols = columns(line)
    match = _match([cols[k] for k in idx], targets)
    failed: list[tuple[int, int | None]] = []
    offset, floor, nxt = 0, 0, 0  # nxt：idx 里下一个还没用过的位置
    for target, q in zip(targets, match, strict=True):
        if q is None or q < nxt:  # 边框离目标太远（或已被用掉）：这一行可能比框宽很多
            k_far = _far_border(line, [k + offset for k in idx], nxt, target)
            if k_far is None:
                failed.append((target, None))
                continue
            k, q = k_far, idx.index(k_far - offset)
        else:
            k = idx[q] + offset
        new = _shift(line, k, target, floor)
        if new is None:
            # 空格不够删：框加宽之后下一轮再对齐；它右边的边框这一轮都不可信，先不动
            failed.append((target, columns(line)[k] - _room(line, k, floor) - target))
            break
        d = len(new) - len(line)
        line, offset, floor, nxt = new, offset + d, k + d + 1, q + 1
    return line, failed


def _open_boxes(line: str, row: int) -> list[Box]:
    """Boxes whose top border is on ``line``."""
    cols = columns(line)
    boxes = []
    for m in TOP_RE.finditer(line):
        corners = [cols[k] for k in range(m.start(), m.end()) if line[k] in "┌┬┐"]
        boxes.append(Box(corners, row))
    return boxes


def _pass(lines: list[str]) -> list[Miss]:
    """One alignment pass over a block (edits ``lines`` in place)."""
    active: list[Box] = []
    misses: list[Miss] = []
    for i, line in enumerate(lines):
        if active:
            targets = sorted({c for b in active for c in b.cols})
            line, failed = fix_line(line, targets)
            lines[i] = line
            for t, need in failed:
                box = next(b for b in active if t in b.cols)
                misses.append(Miss(box, i, t, need))
            cols = dict(zip(columns(line), line, strict=True))
            still = []
            for b in active:  # 左边框这一列是 └ 或者不再是边框字符：这个框结束
                ch = cols.get(b.cols[0], " ")
                if ch in BORDER - {"└"}:
                    still.append(b)
                else:
                    b.end = i if ch == "└" else i - 1
            active = still
        active += _open_boxes(line, i)
    return misses


def _insert_strip(line: str, col: int, n: int) -> str:
    """Insert an ``n``-column vertical strip into ``line`` at display column ``col``.

    The strip is ``─`` where a horizontal line passes through and spaces
    elsewhere. It never splits a word: inside text it moves to the next space.
    Lines that end before ``col`` are left as they are.
    """
    cols = columns(line)
    k = next((i for i, c in enumerate(cols) if c >= col), None)
    if k is None or not line[k:].strip():  # 这一列右边没东西：不留尾随空格
        return line
    left = line[k - 1] if k > 0 else " "
    if left in HLINE_LEFT and line[k] in HLINE_RIGHT:
        return line[:k] + "─" * n + line[k:]
    if left != " " and line[k] != " " and left not in BORDER and line[k] not in BORDER:
        # 在一段文字中间：挪到下一个空格；先碰到边框就插在边框后面，
        # 这样「太宽的那一行」自己的右边框不会跟着被推走
        while k < len(line) and line[k] != " " and line[k] not in BORDER:
            k += 1
        if k < len(line) and line[k] in BORDER:
            k += 1
        if not line[k:].strip():  # 这段文字就是行尾：右边没东西要挪
            return line
    return line[:k] + " " * n + line[k:]


def _insert_after_border(line: str, col: int, n: int) -> str:
    """Insert ``n`` spaces right after the first border char at or right of ``col``.

    Nothing is inserted when only whitespace follows that border.
    """
    cols = columns(line)
    k = next((i for i, c in enumerate(cols) if c >= col and line[i] in BORDER), None)
    if k is None or not line[k + 1 :].strip():  # 右边没东西：不留尾随空格
        return line
    fill = "─" if line[k + 1] == "─" else " "  # 边框后面紧跟箭头：把箭杆接长
    return line[: k + 1] + fill * n + line[k + 1 :]


def _widen(lines: list[str], misses: list[Miss]) -> bool:
    """Widen boxes whose rows did not fit; True if anything changed.

    Widening one box moves everything to its right (neighbour boxes, the
    connectors under them), so every line of the block gets an ``n``-column
    strip at that column. Rows *inside* the box get it right after their own
    right border instead, so a too-wide row does not push its border along;
    the next pass then moves those borders onto the new column.
    """
    grow: dict[int, tuple[int, set[int]]] = {}  # 列 -> (插几列, 框内部的行)
    for m in misses:
        # 框只能往右加宽：左边框对不上（多半是框左边的文字）不在这里处理
        if not m.need or m.need <= 0 or m.target == m.box.cols[0]:
            continue
        last = m.box.end if m.box.end is not None else len(lines) - 1
        n, rows = grow.get(m.target, (0, set()))
        grow[m.target] = (max(n, m.need), rows | set(range(m.box.start + 1, last)))
    for col, (n, rows) in sorted(grow.items(), reverse=True):
        lines[:] = [
            _insert_after_border(line, col, n) if i in rows else _insert_strip(line, col, n)
            for i, line in enumerate(lines)
        ]
    return bool(grow)


def fix_block(body: str, where: str, report: Report) -> str:
    """Fix every box in one code block body, widening boxes whose rows do not fit."""
    lines = body.split("\n")
    original = list(lines)
    misses: list[Miss] = []
    for _ in range(MAX_ROUNDS):
        misses = _pass(lines)
        if not _widen(lines, misses):
            break
    report.lines_changed += sum(a != b for a, b in zip(original, lines, strict=True))
    for m in misses:
        report.failures.append(
            f"{where} 第 {m.row + 1} 行，第 {m.target} 列: {lines[m.row].strip()[:50]}"
        )
    return "\n".join(lines)


def fix_text(text: str, where: str, report: Report) -> str:
    """Fix all fenced code blocks of a Markdown document."""

    def repl(m: re.Match[str]) -> str:
        line_no = text.count("\n", 0, m.start()) + 1
        return m.group("open") + fix_block(m.group("body"), f"{where}:{line_no}", report)

    return FENCE_RE.sub(repl, text)


def main(argv: list[str] | None = None) -> int:
    """CLI: fix files in place (or only report with ``--check``)."""
    p = argparse.ArgumentParser(description="Re-align ASCII box diagrams in Markdown.")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--check", action="store_true", help="只报告，不写回文件")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    total = Report()
    for path in args.files:
        report = Report()
        old = path.read_text(encoding="utf-8")
        new = fix_text(old, path.name, report)
        if new != old and not args.check:
            path.write_text(new, encoding="utf-8")
        logger.info("%s: %d 行调整，%d 处没法修", path, report.lines_changed, len(report.failures))
        for f in report.failures:
            logger.warning("  %s", f)
        total.lines_changed += report.lines_changed
        total.failures += report.failures
    logger.info("合计 %d 行调整，%d 处没法修", total.lines_changed, len(total.failures))
    return 1 if args.check and total.lines_changed else 0


if __name__ == "__main__":
    sys.exit(main())
