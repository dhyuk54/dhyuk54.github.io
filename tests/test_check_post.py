"""Tests for scripts/check_post.py."""

from __future__ import annotations

from pathlib import Path

import check_post as cp
import pytest

TOPICS = {"LLM", "多模态", "视觉任务"}

GOOD_FM = """---
title: "示例：一篇概念笔记"
date: 2026-12-20T10:00:00+09:00
draft: false
categories: [概念笔记]
topics: ["LLM"]
tags: ["示例"]
summary: "这是一段长度合适的摘要，用来在首页卡片上告诉读者这篇讲了什么。"
---
"""


def make_post(root: Path, slug: str, fm: str = GOOD_FM, body: str = "## 小节\n\n正文。\n") -> Path:
    """Write ``root/slug/index.md`` and return the bundle directory."""
    bundle = root / slug
    bundle.mkdir(parents=True)
    (bundle / "index.md").write_text(fm + "\n" + body, encoding="utf-8")
    return bundle


def check(bundle: Path) -> cp.Result:
    return cp.check_bundle(bundle, TOPICS)


def test_good_post_passes(tmp_path: Path) -> None:
    r = check(make_post(tmp_path, "good-post"))
    assert r.errors == [] and r.warnings == []


def test_known_topics_reads_both_levels() -> None:
    topics = cp.known_topics()
    assert {"LLM", "多模态", "神经网络", "视觉任务"} <= topics


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("categories: [概念笔记]", "categories: [笔记]", "categories"),
        ("categories: [概念笔记]", "categories: [概念笔记, 随笔]", "categories"),
        ('topics: ["LLM"]', 'topics: ["大模型"]', "topics「大模型」"),
        (
            'summary: "这是一段长度合适的摘要，用来在首页卡片上告诉读者这篇讲了什么。"\n',
            "",
            "summary",
        ),
    ],
)
def test_front_matter_errors(tmp_path: Path, old: str, new: str, message: str) -> None:
    r = check(make_post(tmp_path, "p", GOOD_FM.replace(old, new)))
    assert any(message in e for e in r.errors), r.errors


def test_paper_note_needs_paper_title_and_bare_arxiv(tmp_path: Path) -> None:
    fm = GOOD_FM.replace("[概念笔记]", "[论文笔记]")
    r = check(make_post(tmp_path, "a", fm))
    assert any("paper.title" in e for e in r.errors)
    fm2 = fm.replace("---\n\n", "", 1).rstrip("-\n") + (
        '\npaper:\n  title: "X"\n  arxiv: "https://arxiv.org/abs/2304.07193"\n---\n'
    )
    r2 = check(make_post(tmp_path, "b", fm2))
    assert any("paper.arxiv" in e for e in r2.errors)


def test_series_needs_weight(tmp_path: Path) -> None:
    fm = GOOD_FM.replace("tags:", 'series: ["Demo"]\ntags:')
    r = check(make_post(tmp_path, "s", fm))
    assert any("weight" in e for e in r.errors)


def test_bad_slug(tmp_path: Path) -> None:
    r = check(make_post(tmp_path, "Bad_Slug"))
    assert any("目录名" in e for e in r.errors)


def test_body_rules(tmp_path: Path) -> None:
    body = "# 一级标题\n\n![[fig.png]] 见 [[别的笔记]]\n\n![图](figures/missing.png)\n"
    r = check(make_post(tmp_path, "b", body=body))
    text = " ".join(r.errors)
    assert "一级标题" in text
    assert "![[fig.png]]" in text and "[[别的笔记]]" in text
    assert "figures/missing.png" in text


def test_code_blocks_are_ignored(tmp_path: Path) -> None:
    body = "## 例子\n\n```md\n# 这是代码里的标题\n![[fig.png]]\n```\n\n`[[inline]]`\n"
    r = check(make_post(tmp_path, "c", body=body))
    assert r.errors == []


def test_existing_image_and_cover_pass(tmp_path: Path) -> None:
    fm = GOOD_FM.replace("---\n", "", 1).replace(
        "\n---\n", '\ncover:\n  image: "figures/a.png"\n---\n'
    )
    bundle = make_post(tmp_path, "img", "---\n" + fm, body="![图](figures/a.png)\n\n*说明*\n")
    (bundle / "figures").mkdir()
    (bundle / "figures/a.png").write_bytes(b"png")
    r = check(bundle)
    assert r.errors == []


def test_misaligned_ascii_box_warns(tmp_path: Path) -> None:
    body = "## 图\n\n```\n┌──────┐\n│ 数据   │\n└──────┘\n```\n"
    r = check(make_post(tmp_path, "a", body=body))
    assert any("fix_ascii_boxes" in w for w in r.warnings)


def test_series_needs_exactly_one_entry(tmp_path: Path) -> None:
    def fm(weight: int, hidden: bool) -> str:
        extra = f'series: ["Demo"]\nweight: {weight}\n' + (
            "hiddenInHomeList: true\n" if hidden else ""
        )
        return GOOD_FM.replace("tags:", extra + "tags:")

    a = make_post(tmp_path, "demo-01", fm(1, hidden=True))
    b = make_post(tmp_path, "demo-02", fm(2, hidden=True))
    results = {a: cp.Result(), b: cp.Result()}
    cp.check_series(tmp_path, results)
    assert any("入口" in e for e in results[a].errors)

    (a / "index.md").write_text(fm(1, hidden=False) + "\n正文\n", encoding="utf-8")
    results = {a: cp.Result(), b: cp.Result()}
    cp.check_series(tmp_path, results)
    assert results[a].errors == [] and results[b].errors == []


def test_all_published_posts_have_no_errors() -> None:
    topics = cp.known_topics()
    bundles = sorted((cp.BLOG / "content/posts").glob("*/"))
    results = {b: cp.check_bundle(b, topics) for b in bundles}
    cp.check_series(cp.BLOG / "content/posts", results)
    assert {b.name: r.errors for b, r in results.items() if r.errors} == {}


def test_internal_post_links(tmp_path: Path) -> None:
    make_post(tmp_path, "other-post")
    body = (
        "## 链接\n\n见 [另一篇](/posts/other-post/) 和 [第 2 节](/posts/other-post/#2-方法)，"
        "以及 [写错的](/posts/no-such-post/)。\n"
    )
    r = check(make_post(tmp_path, "linker", body=body))
    assert r.errors == ["站内链接指向不存在的文章：/posts/no-such-post/"]
