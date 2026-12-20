"""Tests for scripts/fix_ascii_boxes.py."""

from __future__ import annotations

import re
from pathlib import Path

import fix_ascii_boxes as fab
import pytest


def fix(body: str) -> tuple[str, fab.Report]:
    """Run the fixer on one code block body."""
    report = fab.Report()
    return fab.fix_block(body, "t", report), report


def right_edges(body: str) -> set[int]:
    """Display column of the last border char of every non-empty line."""
    edges = set()
    for line in body.split("\n"):
        cols = fab.columns(line)
        idx = [k for k, ch in enumerate(line) if ch in fab.BORDER]
        if idx:
            edges.add(cols[idx[-1]])
    return edges


def test_char_width() -> None:
    assert fab.char_width("数") == 2
    assert fab.char_width("（") == 2
    assert fab.char_width("a") == 1
    assert fab.char_width("→") == 1  # 歧义宽度按一列
    assert fab.char_width("①") == 1


def test_row_too_wide_loses_spaces() -> None:
    body = "┌──────────────┐\n│ §3.1 数据     │\n└──────────────┘"
    out, report = fix(body)
    assert out.split("\n")[1] == "│ §3.1 数据    │"
    assert right_edges(out) == {15}
    assert report.lines_changed == 1 and not report.failures


def test_row_too_narrow_gains_spaces() -> None:
    body = "┌──────────┐\n│ 数据数 │\n└──────────┘"
    out, _ = fix(body)
    assert out.split("\n")[1] == "│ 数据数   │"
    assert right_edges(out) == {11}


def test_aligned_box_is_unchanged() -> None:
    body = "┌────────┐\n│ 数据   │\n└────────┘"
    out, report = fix(body)
    assert out == body
    assert report.lines_changed == 0


# fmt: off
def test_side_by_side_boxes_and_arrow() -> None:
    body = (
        "┌────────┐   ┌────────┐\n"
        "│ 数据    │──▶│ 训练    │\n"
        "└────────┘   └────────┘"
    )
    # fmt: on
    out, _ = fix(body)
    assert out.split("\n")[1] == "│ 数据   │──▶│ 训练   │"


def test_inner_divider_columns() -> None:
    body = "┌──────┬─────┐\n│ 数据  │ ab  │\n└──────┴─────┘"
    out, _ = fix(body)
    assert out.split("\n")[1] == "│ 数据 │ ab  │"


# fmt: off
def test_nested_box() -> None:
    body = (
        "┌──────────────┐\n"
        "│ ┌────────┐   │\n"
        "│ │ 数据    │   │\n"
        "│ └────────┘   │\n"
        "└──────────────┘"
    )
    # fmt: on
    out, _ = fix(body)
    assert out.split("\n")[2] == "│ │ 数据   │   │"
    assert right_edges(out) == {15}


def test_too_wide_row_widens_box() -> None:
    body = "┌──────┐\n│ 数据数据数据 │\n└──────┘"
    out, report = fix(body)
    assert out.replace(" ", "").replace("─", "") == body.replace(" ", "").replace("─", "")
    assert out.split("\n")[1] == "│ 数据数据数据 │"
    assert right_edges(out) == {15}
    assert not report.failures


def test_widening_pushes_neighbour_box() -> None:
    body = "┌──────┐  ┌────┐\n│ 数据数据 │  │ ab │\n└──────┘  └────┘"
    out, _ = fix(body)
    assert out.split("\n") == [
        "┌──────────┐  ┌────┐",
        "│ 数据数据 │  │ ab │",
        "└──────────┘  └────┘",
    ]


def test_row_without_right_border_is_reported() -> None:
    body = "┌────┐\n│ ab\n└────┘"
    out, report = fix(body)
    assert out == body
    assert len(report.failures) == 1


def test_lines_outside_boxes_untouched() -> None:
    body = "    │\n  中文 │\n┌──┐\n└──┘\n  中文    │"
    out, _ = fix(body)
    assert out == body


def test_fix_text_only_touches_code_blocks() -> None:
    md = "正文 │ 数据 │\n\n```\n┌──────┐\n│ 数据   │\n└──────┘\n```\n\n结尾\n"
    report = fab.Report()
    out = fab.fix_text(md, "x.md", report)
    assert out.startswith("正文 │ 数据 │\n")
    assert "│ 数据 │\n" in out
    assert out.endswith("```\n\n结尾\n")


def test_main_check_mode_does_not_write(tmp_path: Path) -> None:
    f = tmp_path / "n.md"
    f.write_text("```\n┌──────┐\n│ 数据   │\n└──────┘\n```\n", encoding="utf-8")
    before = f.read_text(encoding="utf-8")
    assert fab.main([str(f), "--check"]) == 1
    assert f.read_text(encoding="utf-8") == before
    assert fab.main([str(f)]) == 0
    assert fab.main([str(f), "--check"]) == 0


@pytest.mark.parametrize("fence", ["```", "~~~~"])
def test_fence_kinds(fence: str) -> None:
    md = f"{fence}text\n┌──────┐\n│ 数据   │\n└──────┘\n{fence}\n"
    out = fab.fix_text(md, "x.md", fab.Report())
    assert "│ 数据 │" in out


def misaligned_rows(body: str) -> list[str]:
    """Rows inside a box with no border char at one of the box's corner columns."""
    lines = body.split("\n")
    bad = []
    for i, line in enumerate(lines):
        for box in fab._open_boxes(line, i):
            for row in lines[i + 1 :]:
                at = dict(zip(fab.columns(row), row, strict=True))
                if any(at.get(c, " ") not in fab.BORDER for c in box.cols):
                    bad.append(row)
                if at.get(box.cols[0]) == "└":
                    break
    return bad


# fmt: off
REWARD = (  # MechVQA 笔记里的原图：三个框只隔一个空格，第一个框要加宽
    "┌────────────┐ ┌────────────────┐ ┌──────────────────────┐\n"
    "│ 格式奖励     │ │ 准确率奖励       │ │ 质量奖励              │\n"
    "│ 恰好一个     │ │ LLM 裁判判断     │ │ LLM 裁判按 rubric 打分 │\n"
    "│ <think>和一个│ │ \"语义是否等价\"   │ │ 逻辑 + 专业 + 简洁     │\n"
    "│ <answer>?   │ │ 给 0~1 分        │ │ 三项取平均, 0~1        │\n"
    "│ 是1 / 否0   │ │                 │ │                       │\n"
    "└─────┬──────┘ └───────┬────────┘ └──────────┬───────────┘"
)
# fmt: on


def test_boxes_one_space_apart_with_widening() -> None:
    assert misaligned_rows(REWARD)  # 原图确实没对齐
    out, report = fix(REWARD)
    assert misaligned_rows(out) == []
    assert not report.failures
    assert out.replace(" ", "").replace("─", "") == REWARD.replace(" ", "").replace("─", "")


def test_widening_moves_connectors_below_too() -> None:
    body = REWARD + "\n      │ ×0.10          │ ×0.60               │ ×0.30"
    out, _ = fix(body)
    bottom, below = out.split("\n")[-2:]
    tees = [c for c, ch in zip(fab.columns(bottom), bottom, strict=True) if ch == "┬"]
    at = dict(zip(fab.columns(below), below, strict=True))
    assert len(tees) == 3
    assert all(at.get(c) == "│" for c in tees)
    assert "×0.10" in below and "×0.60" in below  # 文字没被插空格拆开


def test_insert_strip() -> None:
    assert fab._insert_strip("┌────┐", 5, 2) == "┌──────┐"
    assert fab._insert_strip("│ ab │", 5, 2) == "│ ab   │"
    assert fab._insert_strip("abcdef ghi", 3, 1) == "abcdef  ghi"  # 不拆词
    assert fab._insert_strip("ab", 5, 2) == "ab"  # 行太短：不动
    assert fab._insert_strip("  [CLS] [对应 patch]", 18, 2) == "  [CLS] [对应 patch]"  # 行尾的词


def test_arrow_into_box_stretches() -> None:
    body = "┌──────────┐   ┌──────┐\n│ 数据数    │───▶│ ab   │\n└──────────┘   └──────┘"
    out, report = fix(body)
    assert out.split("\n")[1] == "│ 数据数   │──▶│ ab   │"
    assert not report.failures


def test_border_line_with_tees_realigns() -> None:
    body = "┌────┐ ┌────┐\n│ 数 │ │ ab │\n└─┬────┘ └────┘"
    out, _ = fix(body)
    assert out.split("\n")[2] == "└─┬──┘ └────┘"


def test_widening_converges_when_overflow_is_large() -> None:
    body = "┌──────────┐\n│ ab       │\n│ 数据数据数据数据数据 x │\n└──────────┘"
    out, report = fix(body)
    assert misaligned_rows(out) == []
    assert not report.failures


def test_box_far_left_of_target_moves_right() -> None:
    # 上边框里夹着中文，第二个框的上边框比它下面的行靠右很多
    body = "┌────┐  注释注释注释注释  ┌────┐\n│ ab │──────▶│ cd │\n└────┘       └────┘"
    out, report = fix(body)
    assert misaligned_rows(out) == []
    assert not report.failures
    assert re.search(r"│ ab │─+▶│ cd │", out)  # 箭杆变长，框没变宽
    assert out.endswith("└────┘")


def test_arrow_after_widened_box_stays_connected() -> None:
    body = "┌──────┐   ┌────┐\n│ 数据数据 │──▶│ ab │\n└──────┘   └────┘"
    out, report = fix(body)
    assert misaligned_rows(out) == []
    assert re.search(r"│──+▶│ ab │", out)
    assert not report.failures
