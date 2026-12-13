"""Tests for scripts/obsidian_publish.py."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import obsidian_publish as op
import pytest

INDEX = (
    "# Foo 学习笔记 · 目录\n\n> 引用块\n\n这是目录的第一段。\n\n"
    "[一](01_a.md)\n| [02_b.md](02_b.md) | [02_b](02_b.md) |\n"
)
NOTE1 = """# 01 · 概览 **A**

**一句话**：这是 $x^2$ 的 [链接](https://e.com) 说明。

跳转 [细节](02_b.md#3.%20模型与预训练) 与 [[02_b]] 与 [[02_b|别名]] 与 [[02_b#Hello World]]。
外部 [[Papers/Other/00_目录|其他笔记]] 与 [[nope]]。
![[a.png]] ![[gone.png]]
![图](figures/a.png)
*说明*
[原文](Foo_2304.07193.pdf) [另一篇](Other_1111.11111.pdf)
> [!tip] Insight
> keep $$E=mc^2$$

```md
[[02_b]] [x](02_b.md) ![[a.png]] ![i](figures/zzz.png)
```
行内 `[[02_b]]` 和 `[x](02_b.md)` 不变。
"""
NOTE2 = "# 02 · 第二篇\n\n" + "长" * 200 + "\n\n![teaser](figures/foo_fig1.png)\n"


@pytest.fixture
def paper(tmp_path: Path) -> Path:
    """Build a small fake paper folder."""
    folder = tmp_path / "Papers" / "Foo"
    (folder / "figures").mkdir(parents=True)
    (folder / "00_目录.md").write_text(INDEX, encoding="utf-8")
    (folder / "01_a.md").write_text(NOTE1, encoding="utf-8")
    (folder / "02_b.md").write_text(NOTE2, encoding="utf-8")
    (folder / "figures" / "a.png").write_bytes(b"png")
    (folder / "figures" / "unused.png").write_bytes(b"png")
    (folder / "figures" / "foo_fig1.png").write_bytes(b"png")
    return folder


def run(paper: Path, blog: Path, *extra: str) -> int:
    """Invoke the CLI."""
    blog.mkdir(exist_ok=True)
    return op.main([str(paper), "--slug", "foo", "--blog", str(blog), *extra])


def read(blog: Path, name: str) -> str:
    """Read a published index.md."""
    return (blog / "content" / "posts" / name / "index.md").read_text(encoding="utf-8")


def body_of(text: str) -> str:
    """Return the text after the front matter."""
    return text.split("---\n", 2)[2]


def test_heading_anchor() -> None:
    assert op.heading_anchor("3. 模型与预训练（§3.2）") == "3-模型与预训练32"
    assert op.heading_anchor("Hello World_x-y!") == "hello-world_x-y"
    assert op.heading_anchor("a%20B") == "a-b"


def test_title_and_h1_stripped(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    assert run(paper, blog) == 0
    one = read(blog, "foo-01")
    assert 'title: "概览 **A**"' in one
    assert "# 01" not in one
    assert read(blog, "foo-00").count("学习笔记 · 目录") == 1
    assert 'title: "Foo 学习笔记 · 目录"' in read(blog, "foo-00")


def test_front_matter(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    run(paper, blog, "--tags", "A", "自监督", "--arxiv", "2304.07193", "--venue", "TMLR 2024")
    one = read(blog, "foo-01")
    head = one.split("---\n")[1]
    assert re.search(r"^date: \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+09:00$", head, re.M)
    assert "draft: true" in head
    assert "categories: [论文笔记]" in head
    assert 'series: ["Foo"]' in head
    assert "weight: 1" in head
    assert 'tags: ["A", "自监督"]' in head
    assert "hiddenInHomeList: true" in head
    assert 'paper:\n  arxiv: "2304.07193"\n  venue: "TMLR 2024"' in head
    assert "title:" not in head.split("paper:")[1]
    idx = read(blog, "foo-00")
    assert "hiddenInHomeList" not in idx and "weight: 0" in idx


def test_no_tags_no_paper_and_publish(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    run(paper, blog, "--publish")
    head = read(blog, "foo-01").split("---\n")[1]
    assert "tags:" not in head and "paper:" not in head and "draft: false" in head


def test_date_not_in_future(paper: Path, tmp_path: Path) -> None:
    from datetime import datetime

    blog = tmp_path / "blog"
    run(paper, blog)
    m = re.search(r"^date: (\S+)$", read(blog, "foo-01"), re.M)
    assert m and datetime.fromisoformat(m.group(1)) <= datetime.now().astimezone()


def test_summary(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    run(paper, blog)
    assert 'summary: "一句话：这是 x^2 的 链接 说明。"' in read(blog, "foo-01")
    # 目录篇用第 01 篇的摘要，首页卡片上显示的是论文介绍而不是“阅读顺序”
    assert 'summary: "一句话：这是 x^2 的 链接 说明。"' in read(blog, "foo-00")
    long = re.search(r'^summary: "(.*)"$', read(blog, "foo-02"), re.M)
    assert long and len(long.group(1)) == 120 and long.group(1).endswith("…")


def test_sibling_links(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    run(paper, blog)
    body = body_of(read(blog, "foo-01"))
    assert "[细节](/posts/foo-02/#3-模型与预训练)" in body
    assert "[第二篇](/posts/foo-02/)" in body
    assert "[别名](/posts/foo-02/)" in body
    assert "[第二篇](/posts/foo-02/#hello-world)" in body
    index = body_of(read(blog, "foo-00"))
    assert "[一](/posts/foo-01/)" in index
    # 链接文字只是文件名时，换成笔记标题
    assert "| [第二篇](/posts/foo-02/) | [第二篇](/posts/foo-02/) |" in index


def test_foreign_wikilinks_plain_with_warning(
    paper: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    run(paper, tmp_path / "blog")
    body = body_of(read(tmp_path / "blog", "foo-01"))
    assert "其他笔记 与 nope" in body
    assert "[[Papers" not in body and "[[nope" not in body
    assert sum("wikilink to unpublished note outside" in r.message for r in caplog.records) == 2


def test_embeds_and_figures(paper: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    blog = tmp_path / "blog"
    run(paper, blog)
    body = body_of(read(blog, "foo-01"))
    assert "![](figures/a.png) \n![图](figures/a.png)" in body
    assert "gone.png" not in body.split("```")[0]
    bundle = blog / "content" / "posts" / "foo-01" / "figures"
    assert [p.name for p in bundle.iterdir()] == ["a.png"]
    # 目录篇只多出封面这一张图
    overview = blog / "content" / "posts" / "foo-00" / "figures"
    assert [p.name for p in overview.iterdir()] == ["foo_fig1.png"]
    assert any("missing image figures/gone.png" in r.message for r in caplog.records)


def test_missing_markdown_image_warns(
    paper: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (paper / "02_b.md").write_text("# 02 · B\n\n![x](figures/none.png)\n", encoding="utf-8")
    caplog.set_level(logging.WARNING)
    run(paper, tmp_path / "blog")
    assert any("none.png" in r.message for r in caplog.records)


def test_pdf_links(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    run(paper, blog, "--arxiv", "2304.07193")
    body = body_of(read(blog, "foo-01"))
    assert "[原文](https://arxiv.org/abs/2304.07193)" in body
    assert ".pdf" not in body.split("```")[0]
    assert "另一篇 " in body or "另一篇\n" in body


def test_pdf_links_without_arxiv(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    run(paper, blog)
    assert "\n原文 另一篇\n" in body_of(read(blog, "foo-01"))


def test_code_immunity_and_passthrough(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    run(paper, blog)
    body = body_of(read(blog, "foo-01"))
    assert "```md\n[[02_b]] [x](02_b.md) ![[a.png]] ![i](figures/zzz.png)\n```" in body
    assert "`[[02_b]]` 和 `[x](02_b.md)` 不变" in body
    assert "> [!tip] Insight\n> keep $$E=mc^2$$" in body
    assert "$x^2$" in body and "*说明*" in body


def test_code_only_figures_not_copied(paper: Path, tmp_path: Path) -> None:
    (paper / "02_b.md").write_text("# 02 · B\n\n`![](figures/unused.png)`\n", encoding="utf-8")
    blog = tmp_path / "blog"
    run(paper, blog)
    assert not (blog / "content" / "posts" / "foo-02" / "figures").exists()


def test_existing_bundle_aborts_without_force(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    existing = blog / "content" / "posts" / "foo-02"
    existing.mkdir(parents=True)
    (existing / "index.md").write_text("web edit", encoding="utf-8")
    assert run(paper, blog) == 1
    assert (existing / "index.md").read_text(encoding="utf-8") == "web edit"
    assert not (blog / "content" / "posts" / "foo-00").exists()
    assert run(paper, blog, "--force") == 0
    assert "web edit" not in read(blog, "foo-02")


def test_dry_run_writes_nothing(
    paper: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    blog = tmp_path / "blog"
    assert run(paper, blog, "--dry-run") == 0
    assert not (blog / "content").exists()
    assert sum("plan:" in r.message for r in caplog.records) == 3


def test_invalid_slug_and_folder(paper: Path, tmp_path: Path) -> None:
    assert op.main([str(paper), "--slug", "Bad_Slug"]) == 2
    assert op.main([str(tmp_path / "nope"), "--slug", "ok"]) == 2


def test_source_untouched(paper: Path, tmp_path: Path) -> None:
    before = {p: p.read_bytes() for p in paper.rglob("*") if p.is_file()}
    run(paper, tmp_path / "blog")
    assert before == {p: p.read_bytes() for p in paper.rglob("*") if p.is_file()}


def test_overview_cover_prefers_figure1(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    assert run(paper, blog) == 0
    head = read(blog, "foo-00").split("---\n")[1]
    # a.png 出现得更早，但 Figure 1 更能代表论文
    assert 'cover:\n  image: "figures/foo_fig1.png"\n' in head
    assert "  hiddenInSingle: true" in head
    assert (blog / "content/posts/foo-00/figures/foo_fig1.png").is_file()
    assert "cover:" not in read(blog, "foo-01")


def test_overview_cover_and_summary_overrides(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    assert run(paper, blog, "--cover", "a.png", "--summary", "论文一句话") == 0
    head = read(blog, "foo-00").split("---\n")[1]
    assert 'image: "figures/a.png"' in head
    assert 'summary: "论文一句话"' in head
    assert 'summary: "论文一句话"' not in read(blog, "foo-01")


def test_missing_cover_override_fails(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    assert run(paper, blog, "--cover", "nope.png") == 1
    assert not (blog / "content/posts/foo-00").exists()


def test_skeleton_warns_when_overview_lacks_fixed_sections(
    paper: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    assert run(paper, tmp_path / "blog") == 0  # 只提醒，不阻止发布
    warnings = [r.message for r in caplog.records if "骨架" in r.message]
    assert any("TL;DR" in w for w in warnings)
    assert any("我的看法" in w for w in warnings)


def test_skeleton_quiet_when_overview_complete(
    paper: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    index = paper / "00_目录.md"
    index.write_text(index.read_text() + "\n## TL;DR\n\n要点\n\n## 我的看法\n\n看法\n")
    caplog.set_level(logging.WARNING)
    assert run(paper, tmp_path / "blog") == 0
    assert not [r for r in caplog.records if "骨架" in r.message]


def test_topics_written_to_every_note(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    assert run(paper, blog, "--topics", "视觉任务") == 0
    for name in ("foo-00", "foo-01", "foo-02"):
        assert 'topics: ["视觉任务"]' in read(blog, name).split("---\n")[1]


def test_topics_omitted_when_not_given(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    assert run(paper, blog) == 0
    assert "topics:" not in read(blog, "foo-01").split("---\n")[1]


def test_cross_series_links_resolve_to_published_posts(paper: Path, tmp_path: Path) -> None:
    blog = tmp_path / "blog"
    published = blog / "content" / "posts" / "bar-01"
    published.mkdir(parents=True)
    (published / "index.md").write_text(
        '---\ntitle: "x"\nseries: ["Bar"]\nweight: 1\n---\n', encoding="utf-8"
    )
    note = paper / "01_a.md"
    note.write_text(
        note.read_text(encoding="utf-8")
        + "\n见 [[Papers/Bar/01_bar概览|Bar 概览]] 与 [[Papers/Bar/01_bar概览#Hello World]]"
        + " 与 [相对路径](../Bar/01_bar概览.md) 与 [[Papers/Baz/01_未发布]]。\n",
        encoding="utf-8",
    )
    assert run(paper, blog) == 0
    body = body_of(read(blog, "foo-01"))
    assert "[Bar 概览](/posts/bar-01/)" in body
    assert "](/posts/bar-01/#hello-world)" in body
    assert "[相对路径](/posts/bar-01/)" in body
    assert "Papers/Baz/01_未发布" in body and "[[" not in body.split("```")[0]
