"""Publish one Obsidian paper-notes folder into a Hugo blog as a series of draft posts.

Each numbered note ``NN_xxx.md`` becomes a leaf bundle
``content/posts/<slug>-<NN>/index.md`` with Hugo front matter, rewritten
internal links and the figures it actually references.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote
from zoneinfo import ZoneInfo

logger = logging.getLogger("obsidian_publish")

SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
NOTE_FILE_RE = re.compile(r"^(\d{2})_.*\.md$")
H1_RE = re.compile(r"\A\s*#[ \t]+(.+?)[ \t]*(?:\n|\Z)")
TITLE_PREFIX_RE = re.compile(r"^\d+\s*·\s*")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
FENCE_RE = re.compile(
    r"^(?P<f>`{3,}|~{3,})[^\n]*\n.*?(?:^(?P=f)[`~]*[ \t]*$|\Z)", re.MULTILINE | re.DOTALL
)
INLINE_CODE_RE = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)")
PLACEHOLDER_RE = re.compile(r"\x00(\d+)\x00")
EMBED_RE = re.compile(r"!\[\[([^\]|]+?)(?:\|[^\]]*)?\]\]")
MD_LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]*)(?:\s+\"[^\"]*\")?\)")
WIKILINK_RE = re.compile(r"\[\[([^\]|#\\]*)(?:#([^\]|]*?))?(?:\\?\|([^\]]*))?\]\]")
SKIP_BLOCK_RE = re.compile(r"^(#|>|\||!|<|---|\*\*\*|\$\$|([-*+]|\d+\.)\s|\*[^*].*\*$)")
SUMMARY_MAX = 120


@dataclass(frozen=True)
class PaperMeta:
    """Optional paper metadata emitted under the ``paper`` front matter key."""

    title: str | None = None
    arxiv: str | None = None
    code: str | None = None
    venue: str | None = None


@dataclass(frozen=True)
class Note:
    """One numbered note of the source folder, with its H1 already removed."""

    num: int
    stem: str
    title: str
    body: str


@dataclass
class Bundle:
    """A fully rendered Hugo page bundle, ready to be written."""

    name: str
    source: str
    markdown: str
    figures: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Options:
    """Run-wide publishing options."""

    slug: str
    tags: list[str]
    meta: PaperMeta
    publish: bool
    summary: str | None = None  # 目录篇（00）的摘要；默认取第 01 篇的摘要
    cover: str | None = None  # 目录篇的封面图文件名；默认自动挑选
    topics: tuple[str, ...] = ()  # 研究领域（最细一级），见博客的 data/topics.yaml


@dataclass
class Rendered:
    """A note after link rewriting, before front matter is attached."""

    note: Note
    body: str
    figures: list[str]


FIG1_RE = re.compile(r"fig0*1(?!\d)", re.IGNORECASE)

# 论文解读统一骨架里必须有的小节（见 archetypes/paper/index.md）；缺了只提醒，不阻止发布
REQUIRED_SECTIONS = ("TL;DR", "我的看法")


def missing_sections(notes: list[Note]) -> list[str]:
    """List fixed skeleton sections absent from the series overview.

    The overview is note 00 (the home-page entry of the series), or the
    lowest-numbered note when there is no 00.

    Args:
        notes: Notes from :func:`load_notes`, sorted by number.

    Returns:
        Names from :data:`REQUIRED_SECTIONS` with no matching heading.
    """
    if not notes:
        return []
    body = notes[0].body
    return [
        name
        for name in REQUIRED_SECTIONS
        if not re.search(rf"^#{{1,6}}\s*{re.escape(name)}", body, re.MULTILINE)
    ]


def pick_cover(folder: Path, figures: list[str], opts: Options) -> str | None:
    """Choose the series cover: ``--cover`` if given, else the paper's Figure 1.

    Args:
        folder: Paper folder (source of figures).
        figures: Referenced figures (``figures/x.png``) in note order.
        opts: Run-wide options.

    Returns:
        A ``figures/...`` path, or None when the series references no figure.

    Raises:
        ValueError: If ``--cover`` names a file missing from ``figures/``.
    """
    if opts.cover:
        rel = f"figures/{opts.cover.removeprefix('figures/')}"
        if not (folder / rel).is_file():
            raise ValueError(f"--cover not found: {folder / rel}")
        return rel
    own = opts.slug.replace("-", "").lower()
    fig1 = [f for f in figures if FIG1_RE.search(PurePosixPath(f).stem)]
    # 优先本论文自己的 Figure 1（文件名带 slug），其次任意 Figure 1，最后第一张图
    preferred = [f for f in fig1 if own in PurePosixPath(f).stem.lower()]
    return next(iter(preferred + fig1 + figures), None)


def heading_anchor(text: str) -> str:
    """Return Hugo's default ("github" style) heading ID for ``text``.

    Args:
        text: Heading text, optionally URL-encoded.

    Returns:
        Lowercased text with spaces as ``-`` and punctuation (except ``-``/``_``) dropped.
    """
    out: list[str] = []
    for ch in unquote(text).strip().lower():
        if ch.isspace():
            out.append("-")
        elif ch.isalnum() or ch in "-_" or unicodedata.category(ch).startswith("M"):
            out.append(ch)
    return "".join(out)


def mask_code(text: str) -> tuple[str, list[str]]:
    """Replace fenced code blocks and inline code spans with numeric placeholders.

    Args:
        text: Markdown source.

    Returns:
        The masked text and the list of original code snippets (index = placeholder id).
    """
    store: list[str] = []

    def stash(m: re.Match[str]) -> str:
        store.append(m.group(0))
        return f"\x00{len(store) - 1}\x00"

    return INLINE_CODE_RE.sub(stash, FENCE_RE.sub(stash, text)), store


def unmask_code(text: str, store: list[str]) -> str:
    """Restore the snippets removed by :func:`mask_code`.

    Args:
        text: Masked text.
        store: Snippets returned by :func:`mask_code`.

    Returns:
        The text with all code restored byte-for-byte.
    """
    return PLACEHOLDER_RE.sub(lambda m: store[int(m.group(1))], text)


@dataclass
class LinkRewriter:
    """Rewrites links, embeds and figure references of one note."""

    folder: Path
    slug: str
    arxiv: str | None
    notes: dict[str, Note]
    current: Note
    figures: dict[str, None] = field(default_factory=dict)
    # 博客里已发布的其他系列：(系列名, 篇号) → URL，用来解析跨系列链接
    published: dict[tuple[str, int], str] = field(default_factory=dict)

    def rewrite(self, body: str) -> str:
        """Apply transforms 1-5 to ``body`` while leaving code untouched.

        Args:
            body: Note body without its H1.

        Returns:
            The transformed body.
        """
        masked, store = mask_code(body)
        masked = EMBED_RE.sub(self._embed, masked)
        masked = MD_LINK_RE.sub(self._md_link, masked)
        masked = WIKILINK_RE.sub(self._wikilink, masked)
        return unmask_code(masked, store)

    def _warn(self, msg: str) -> None:
        logger.warning("%s: %s", self.current.stem, msg)

    def _lookup(self, target: str) -> Note | None:
        """Find a sibling note by file name or stem (no directory part allowed)."""
        path = PurePosixPath(unquote(target).strip())
        if str(path.parent) != ".":
            return None
        stem = path.name[:-3] if path.name.endswith(".md") else path.name
        return self.notes.get(stem)

    def _external(self, target: str, fragment: str | None) -> str | None:
        """Resolve ``<...>/<Series>/<NN>_<stem>`` to an already published post URL."""
        parts = PurePosixPath(unquote(target).strip()).parts
        m = NOTE_FILE_RE.match(parts[-1] if parts[-1].endswith(".md") else f"{parts[-1]}.md")
        if len(parts) < 2 or not m:
            return None
        url = self.published.get((parts[-2], int(m.group(1))))
        return f"{url}#{heading_anchor(fragment)}" if url and fragment else url

    def _url(self, note: Note, fragment: str | None) -> str:
        url = f"/posts/{self.slug}-{note.num:02d}/"
        return f"{url}#{heading_anchor(fragment)}" if fragment else url

    def _use_figure(self, rel: str) -> bool:
        """Record a referenced figure; warn and return False when it is missing."""
        root = (self.folder / "figures").resolve()
        source = (self.folder / rel).resolve()
        if not source.is_relative_to(root) or not source.is_file():
            self._warn(f"missing image {rel}")
            return False
        self.figures[rel] = None
        return True

    def _embed(self, m: re.Match[str]) -> str:
        name = m.group(1).strip().removeprefix("figures/")
        if not self._use_figure(f"figures/{name}"):
            return ""
        return f"![](figures/{quote(name)})"

    def _md_link(self, m: re.Match[str]) -> str:
        bang, text, target = m.groups()
        if SCHEME_RE.match(target) or target.startswith("#"):
            return m.group(0)
        if bang:
            rel = unquote(target)
            if rel.startswith("figures/"):
                self._use_figure(rel)
            return m.group(0)
        path, _, fragment = target.partition("#")
        if path.lower().endswith(".pdf"):
            return self._pdf_link(text, path)
        if not path.lower().endswith(".md"):
            return m.group(0)
        note = self._lookup(path)
        if note is None:
            if url := self._external(path, fragment):
                return f"[{text}]({url})"
            self._warn(f"link to note outside this folder: {target}")
            return text
        # 目录表里的链接文字常常只是文件名（01_xxx.md），发布时换成笔记标题
        is_filename = text.strip() in {unquote(path), note.stem}
        label = note.title if not text or is_filename else text
        return f"[{label}]({self._url(note, fragment)})"

    def _pdf_link(self, text: str, path: str) -> str:
        if self.arxiv and self.arxiv in unquote(path):
            return f"[{text}](https://arxiv.org/abs/{self.arxiv})"
        return text

    def _wikilink(self, m: re.Match[str]) -> str:
        target, fragment, alias = (g.strip() if g else g for g in m.groups())
        if not target:
            return f"[{alias or fragment}](#{heading_anchor(fragment or '')})"
        note = self._lookup(target)
        if note is None:
            if url := self._external(target, fragment):
                return f"[{alias or PurePosixPath(target).name}]({url})"
            self._warn(f"wikilink to unpublished note outside this folder: [[{target}]]")
            return alias or target
        return f"[{alias or note.title}]({self._url(note, fragment)})"


def plain_text(block: str) -> str:
    """Strip light markdown/LaTeX markup from a paragraph.

    Args:
        block: Paragraph source.

    Returns:
        Single-line plain text.
    """
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", block)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"[`*$\\]|~~", "", text)
    return re.sub(r"\s+", " ", text).strip()


def make_summary(body: str) -> str:
    """Return the first plain-text paragraph of ``body``, at most 120 characters.

    Headings, blockquotes, tables, lists, images and italic captions are skipped.

    Args:
        body: Transformed note body.

    Returns:
        The summary, or an empty string when no paragraph exists.
    """
    for block in re.split(r"\n\s*\n", FENCE_RE.sub("", body)):
        block = block.strip()
        if not block or SKIP_BLOCK_RE.match(block):
            continue
        text = plain_text(block)
        if text:
            return text if len(text) <= SUMMARY_MAX else text[: SUMMARY_MAX - 1] + "…"
    return ""


def split_h1(text: str, fallback: str) -> tuple[str, str]:
    """Split a note into title and body, removing the H1 and its ``NN · `` prefix.

    Args:
        text: Raw note text.
        fallback: Title to use when the note has no H1.

    Returns:
        ``(title, body)``.
    """
    m = H1_RE.match(text)
    if m is None:
        return fallback, text
    return TITLE_PREFIX_RE.sub("", m.group(1)), text[m.end() :].lstrip("\n")


def load_notes(folder: Path) -> list[Note]:
    """Read all numbered notes (including ``00_目录.md``) of a paper folder.

    Args:
        folder: Paper folder.

    Returns:
        Notes sorted by number.

    Raises:
        ValueError: If no notes exist or two notes share a number.
    """
    notes: list[Note] = []
    for path in sorted(folder.iterdir()):
        m = NOTE_FILE_RE.match(path.name)
        if m is None:
            continue
        num = int(m.group(1))
        fallback = f"{folder.name} 学习笔记 · 目录" if num == 0 else path.stem
        title, body = split_h1(path.read_text(encoding="utf-8"), fallback)
        notes.append(Note(num, path.stem, title, body))
    if not notes:
        raise ValueError(f"no NN_*.md notes found in {folder}")
    nums = [n.num for n in notes]
    if len(set(nums)) != len(nums):
        raise ValueError(f"duplicate note numbers in {folder}")
    return notes


def _q(value: str) -> str:
    """Quote a string as a YAML double-quoted scalar."""
    return json.dumps(value, ensure_ascii=False)


def front_matter(
    note: Note, summary: str, series: str, now: str, opts: Options, cover: str | None = None
) -> str:
    """Render the YAML front matter block.

    Args:
        note: The note being published.
        summary: Plain-text summary.
        series: Series name (the source folder name).
        now: ISO 8601 timestamp.
        opts: Run-wide options.
        cover: Cover image (``figures/...``) for the card; only for the overview.

    Returns:
        Front matter including the ``---`` delimiters.
    """
    lines = [
        "---",
        f"title: {_q(note.title)}",
        f"date: {now}",
        f"draft: {'false' if opts.publish else 'true'}",
        "categories: [论文笔记]",
        f"series: [{_q(series)}]",
        f"weight: {note.num}",
    ]
    if opts.topics:
        lines.append(f"topics: [{', '.join(_q(t) for t in opts.topics)}]")
    if opts.tags:
        lines.append(f"tags: [{', '.join(_q(t) for t in opts.tags)}]")
    lines.append(f"summary: {_q(summary or note.title)}")
    if note.num != 0:
        lines.append("hiddenInHomeList: true")
    if cover:
        # 只用作首页卡片封面，文章页本身不再重复显示这张图
        lines += [
            "cover:",
            f"  image: {_q(cover)}",
            f"  alt: {_q(series)}",
            "  hiddenInSingle: true",
        ]
    paper = {k: v for k, v in vars(opts.meta).items() if v}
    if paper:
        lines.append("paper:")
        lines.extend(f"  {k}: {_q(v)}" for k, v in paper.items())
    lines.append("---")
    return "\n".join(lines)


SERIES_FM_RE = re.compile(r'^series: \["(.+?)"\]', re.MULTILINE)
WEIGHT_FM_RE = re.compile(r"^weight: (\d+)", re.MULTILINE)


def published_series(posts_dir: Path) -> dict[tuple[str, int], str]:
    """Map (series, weight) of already published posts to their URLs.

    Args:
        posts_dir: ``content/posts`` directory of the blog.

    Returns:
        ``{("DINOv2", 1): "/posts/dinov2-01/", ...}`` read from front matter.
    """
    found: dict[tuple[str, int], str] = {}
    for index in sorted(posts_dir.glob("*/index.md")):
        parts = index.read_text(encoding="utf-8").split("---\n", 2)
        series = SERIES_FM_RE.search(parts[1]) if len(parts) == 3 else None
        weight = WEIGHT_FM_RE.search(parts[1]) if len(parts) == 3 else None
        if series and weight:
            found[(series.group(1), int(weight.group(1)))] = f"/posts/{index.parent.name}/"
    return found


def render_bundles(
    folder: Path,
    notes: list[Note],
    opts: Options,
    now: str,
    published: dict[tuple[str, int], str] | None = None,
) -> list[Bundle]:
    """Render every note into a :class:`Bundle`.

    Args:
        folder: Paper folder (source of figures).
        notes: Notes from :func:`load_notes`.
        opts: Run-wide options.
        now: ISO 8601 timestamp shared by all posts.
        published: Already published series, for cross-series links.

    Returns:
        One bundle per note.
    """
    by_stem = {n.stem: n for n in notes}
    rendered: list[Rendered] = []
    for note in notes:
        rewriter = LinkRewriter(
            folder, opts.slug, opts.meta.arxiv, by_stem, note, published=published or {}
        )
        rendered.append(Rendered(note, rewriter.rewrite(note.body), list(rewriter.figures)))
    # 先处理完所有笔记，才能从整个系列用到的图里挑封面
    cover = pick_cover(folder, [f for r in rendered for f in r.figures], opts)
    summaries = {r.note.num: make_summary(r.body) for r in rendered}
    bundles: list[Bundle] = []
    for r in rendered:
        summary, figures, card = summaries[r.note.num], r.figures, None
        if r.note.num == 0:
            # 目录篇是首页上唯一的卡片：摘要用论文介绍（第 01 篇），并配封面
            summary = opts.summary or summaries.get(1) or summary
            card = cover
            figures = figures + [cover] if cover and cover not in figures else figures
        head = front_matter(r.note, summary, folder.name, now, opts, card)
        markdown = f"{head}\n\n{r.body.strip()}\n"
        bundles.append(Bundle(f"{opts.slug}-{r.note.num:02d}", r.note.stem, markdown, figures))
    return bundles


def write_bundle(bundle: Bundle, folder: Path, posts_dir: Path) -> None:
    """Write one bundle (index.md plus referenced figures) under ``posts_dir``.

    Args:
        bundle: Rendered bundle.
        folder: Paper folder (source of figures).
        posts_dir: ``content/posts`` directory of the blog.
    """
    target = posts_dir / bundle.name
    target.mkdir(parents=True, exist_ok=True)
    (target / "index.md").write_text(bundle.markdown, encoding="utf-8")
    for rel in bundle.figures:
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(folder / rel, dest)


def publish(folder: Path, blog: Path, opts: Options, force: bool, dry_run: bool) -> int:
    """Render and (unless dry-running) write all bundles.

    Args:
        folder: Paper folder.
        blog: Hugo blog root.
        opts: Run-wide options.
        force: Overwrite existing bundles.
        dry_run: Only log the plan.

    Returns:
        Process exit code.
    """
    now = datetime.now(ZoneInfo("Asia/Tokyo")).replace(microsecond=0).isoformat()
    notes = load_notes(folder)
    for name in missing_sections(notes):
        logger.warning("骨架：目录篇缺少「## %s」小节（只提醒，照常发布）", name)
    posts_dir = blog / "content" / "posts"
    bundles = render_bundles(folder, notes, opts, now, published_series(posts_dir))
    existing = [b.name for b in bundles if (posts_dir / b.name).exists()]
    for b in bundles:
        mark = " [EXISTS]" if b.name in existing else ""
        logger.info(
            "plan: %s <- %s (%d figures)%s", posts_dir / b.name, b.source, len(b.figures), mark
        )
    if dry_run:
        return 0
    if existing and not force:
        logger.error(
            "refusing to overwrite existing bundles (use --force): %s", ", ".join(existing)
        )
        return 1
    for b in bundles:
        write_bundle(b, folder, posts_dir)
    logger.info("wrote %d bundles (draft=%s)", len(bundles), str(not opts.publish).lower())
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or None for ``sys.argv``.

    Returns:
        Parsed namespace.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paper_folder", type=Path)
    p.add_argument("--slug", required=True)
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--topics", nargs="*", default=[], help="研究领域（最细一级），如 视觉任务")
    p.add_argument("--paper-title")
    p.add_argument("--arxiv")
    p.add_argument("--code")
    p.add_argument("--venue")
    p.add_argument("--summary", help="目录篇（首页卡片）的摘要，默认取第 01 篇的摘要")
    p.add_argument("--cover", help="目录篇封面图（figures/ 下的文件名），默认自动选 Figure 1")
    p.add_argument("--blog", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--publish", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list, or None for ``sys.argv``.

    Returns:
        Process exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    if not SLUG_RE.match(args.slug):
        logger.error("invalid --slug %r (expected lowercase-words-with-hyphens)", args.slug)
        return 2
    if not args.paper_folder.is_dir():
        logger.error("not a directory: %s", args.paper_folder)
        return 2
    meta = PaperMeta(args.paper_title, args.arxiv, args.code, args.venue)
    opts = Options(
        args.slug, args.tags, meta, args.publish, args.summary, args.cover, tuple(args.topics)
    )
    try:
        return publish(args.paper_folder, args.blog, opts, args.force, args.dry_run)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
