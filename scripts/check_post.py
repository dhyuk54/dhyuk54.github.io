"""Check that blog posts follow the blog's format before publishing.

Usage::

    uv run python scripts/check_post.py content/posts/<slug>          # 一篇
    uv run python scripts/check_post.py content/posts/*/              # 全部

Errors block publishing (exit code 1); warnings are worth a look but do not.
The rules mirror .claude/skills/blog-post/references/frontmatter.md and
writing-style.md: keep the three in step when a rule changes.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fix_ascii_boxes
import yaml

logger = logging.getLogger("check_post")

BLOG = Path(__file__).resolve().parent.parent
CATEGORIES = ("论文笔记", "概念笔记", "代码解读", "随笔")
REQUIRED = ("title", "date", "draft", "categories", "tags", "summary")
ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}$")
FM_RE = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)")
OBSIDIAN_RE = re.compile(r"!?\[\[[^\]]+\]\]")
H1_RE = re.compile(r"^# ", re.MULTILINE)
POST_LINK_RE = re.compile(r"\]\(/posts/([^/)#\s]+)/?[^)]*\)")
SUMMARY_MIN, SUMMARY_MAX = 20, 150


@dataclass
class Result:
    """Problems found in one post."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def known_topics(blog: Path = BLOG) -> set[str]:
    """All topic names (both levels) in data/topics.yaml."""
    tree = yaml.safe_load((blog / "data/topics.yaml").read_text(encoding="utf-8")) or []
    names = set()
    for node in tree:
        names.add(node["name"])
        names.update(node.get("children") or [])
    return names


def split_post(text: str) -> tuple[dict[str, Any] | None, str]:
    """Split ``index.md`` into (front matter dict, body); front matter is None if missing."""
    m = FM_RE.match(text)
    if m is None:
        return None, text
    data = yaml.safe_load(m.group(1))
    return (data if isinstance(data, dict) else None), text[m.end() :]


def strip_code(body: str) -> str:
    """Body with fenced code blocks and inline code removed (rules don't apply inside)."""
    body = re.sub(r"^(`{3,}|~{3,}).*?^\1[`~]*[ \t]*$", "", body, flags=re.MULTILINE | re.DOTALL)
    return re.sub(r"`[^`\n]+`", "", body)


def check_front_matter(fm: dict[str, Any], bundle: Path, topics: set[str], r: Result) -> None:
    """Rules for the front matter fields."""
    for key in REQUIRED:
        if key not in fm or fm[key] in (None, "", []):
            r.errors.append(f"front matter 缺少 {key}")
    cats = fm.get("categories") or []
    if len(cats) != 1 or cats[0] not in CATEGORIES:
        r.errors.append(f"categories 必须是 {list(CATEGORIES)} 里的一个，现在是 {cats}")
    for t in fm.get("topics") or []:
        if t not in topics:
            r.errors.append(f"topics「{t}」不在 data/topics.yaml 里（新分类要先加进去）")
    if not fm.get("topics"):
        r.warnings.append("没有 topics：文章不会出现在任何研究领域分类页")
    summary = str(fm.get("summary") or "")
    if summary and not SUMMARY_MIN <= len(summary) <= SUMMARY_MAX:
        r.warnings.append(f"summary {len(summary)} 字，建议 {SUMMARY_MIN}–{SUMMARY_MAX} 字")
    cover = (fm.get("cover") or {}).get("image")
    if cover and not cover.startswith("http") and not (bundle / cover).is_file():
        r.errors.append(f"封面图不存在：{cover}")
    check_paper(fm, cats, r)
    if fm.get("series") and not isinstance(fm.get("weight"), int):
        r.errors.append("有 series 就要有整数 weight（系列内顺序）")


def check_paper(fm: dict[str, Any], cats: list[str], r: Result) -> None:
    """Rules for the ``paper`` block of paper notes."""
    paper = fm.get("paper") or {}
    if "论文笔记" in cats and not paper.get("title"):
        r.errors.append("论文笔记要填 paper.title（以及能找到的 venue / arxiv / code）")
    arxiv = str(paper.get("arxiv") or "")
    if arxiv and not ARXIV_RE.match(arxiv):
        r.errors.append(f"paper.arxiv 只写编号（如 2304.07193），现在是 {arxiv!r}")


def check_body(body: str, bundle: Path, r: Result) -> None:
    """Rules for the Markdown body."""
    prose = strip_code(body)
    if H1_RE.search(prose):
        r.errors.append("正文里有一级标题 #：标题由 front matter 的 title 生成，正文从 ## 开始")
    for m in OBSIDIAN_RE.finditer(prose):
        r.errors.append(f"残留 Obsidian 语法 {m.group(0)}：改成标准 Markdown 链接/图片")
    for m in IMG_RE.finditer(prose):
        src = m.group(1)
        if src.startswith(("http://", "https://")):
            r.warnings.append(f"外链图片 {src}：最好下载到 figures/，防止原图失效")
        elif not (bundle / src).is_file():
            r.errors.append(f"图片不存在：{src}（要放在 {bundle.name}/ 里，用相对路径）")
    for m in POST_LINK_RE.finditer(prose):
        if not (bundle.parent / m.group(1) / "index.md").is_file():
            r.errors.append(f"站内链接指向不存在的文章：/posts/{m.group(1)}/")
    report = fix_ascii_boxes.Report()
    fix_ascii_boxes.fix_text(body, bundle.name, report)
    if report.lines_changed:
        r.warnings.append(
            f"有 {report.lines_changed} 行 ASCII 框图没对齐："
            f"uv run python scripts/fix_ascii_boxes.py {bundle / 'index.md'}"
        )


def check_series(posts: Path, r_by_bundle: dict[Path, Result]) -> None:
    """Each series needs exactly one entry post (not hiddenInHomeList) for the home shelf."""
    entries: dict[str, list[Path]] = {}
    for index in posts.glob("*/index.md"):
        fm, _ = split_post(index.read_text(encoding="utf-8"))
        for s in (fm or {}).get("series") or []:
            entries.setdefault(s, [])
            if not (fm or {}).get("hiddenInHomeList"):
                entries[s].append(index.parent)
    for bundle, r in r_by_bundle.items():
        fm, _ = split_post((bundle / "index.md").read_text(encoding="utf-8"))
        for s in (fm or {}).get("series") or []:
            if len(entries.get(s, [])) != 1:
                names = [p.name for p in entries.get(s, [])]
                r.errors.append(
                    f"系列「{s}」应当正好有一篇入口（不带 hiddenInHomeList），现在是 {names}"
                )


def check_bundle(bundle: Path, topics: set[str]) -> Result:
    """Check one post bundle directory."""
    r = Result()
    index = bundle / "index.md"
    if not index.is_file():
        r.errors.append("不是 page bundle：要用 content/posts/<slug>/index.md 的结构")
        return r
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", bundle.name):
        r.errors.append(f"目录名 {bundle.name!r} 要用小写字母、数字和连字符（它就是网址）")
    fm, body = split_post(index.read_text(encoding="utf-8"))
    if fm is None:
        r.errors.append("没有 front matter（文件开头的 --- 块）")
        return r
    check_front_matter(fm, bundle, topics, r)
    check_body(body, bundle, r)
    return r


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="检查博客文章格式")
    p.add_argument("bundles", nargs="+", type=Path, help="content/posts/<slug> 目录")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    topics = known_topics()
    results = {b.resolve(): check_bundle(b, topics) for b in args.bundles}
    check_series(BLOG / "content/posts", results)
    errors = 0
    for bundle, r in results.items():
        if not r.errors and not r.warnings:
            continue
        logger.info("%s", bundle.name)
        for e in r.errors:
            logger.info("  错误  %s", e)
        for w in r.warnings:
            logger.info("  提醒  %s", w)
        errors += len(r.errors)
    warnings = sum(len(r.warnings) for r in results.values())
    logger.info("检查 %d 篇：%d 个错误，%d 个提醒", len(results), errors, warnings)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
