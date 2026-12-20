---
name: blog-post
description: 在 dhyuk54.github.io 这个 Hugo 博客里写、转换、发布技术文章，并让格式和已有文章保持一致（front matter、正文结构、图注、公式、callout、ASCII 框图、去 AI 味的中文写法）。只要用户想写技术博客、发论文笔记/概念笔记、把 Obsidian 笔记（单篇或 NN_*.md 系列文件夹）发到博客、给已有文章补内容或改格式，或者说「发博客」「写一篇博客」「把这篇论文发到博客」「博客格式统一一下」，就用这个 skill——即使用户没提「格式」两个字。
---

# 写一篇技术博客

这个仓库是 Hugo + PaperMod 的个人技术博客，主要内容是中文的论文精读和概念讲解。读者是做 ML/CV 的工程师和学生，作者自己也会反复回来看。所以每篇文章要做到两件事：**格式和全站一致**（首页卡片、分类、系列导航、图注才能正常工作），**读起来像人写的**（作者明确不要 AI 味）。

格式规则分两份参考文件，动笔前读对应的那份：

- `references/frontmatter.md`：front matter 每个字段怎么填、三种文章类型的完整示例。**写 front matter 前必读。**
- `references/writing-style.md`：去 AI 味的具体做法、可以参考的结构和讲法、图/公式/callout/框图的写法。**写或改正文前必读。**

能机械检查的规则已经写进 `scripts/check_post.py`，不用逐条记；但检查不了的（写法、引用是否准确）只在参考文件里。

## 哪些必须遵守，哪些只是参考

作者每次写的内容不一样，题材、长短、结构都会变。所以分两类：

- **必须遵守**（不遵守网站会显示不对，或者质量出问题）：front matter 的格式和取值、page bundle 和图片路径、ASCII 框图对齐、不残留 Obsidian 语法、去 AI 味、事实和数字有出处、推断和论文原意分开、不擅自改写用户的笔记、推送前先问。
- **只是参考**：分成哪几节、要不要 TL;DR、讲方法时用不用「直觉 → 类比 → 数字例子 → 公式」、写多长。按内容来，合适就用，不要为了凑格式改用户的内容或把文章拉长。

## 流程

```
 来源是什么？
   ├─ Obsidian 论文文件夹（00_目录.md + 01_xxx.md …）→ A. 用脚本批量转成系列
   ├─ 一篇现成的 Markdown（Obsidian 单篇 / 用户给的文件）→ B. 手动建 bundle
   └─ 从零开始写 → C. 按内容组织
            │
            ▼
   对齐 ASCII 框图 → check_post.py 0 错误 → 本地构建并验证 → 给用户看摘要 → 用户同意后推送 → 确认线上
```

### 0. 先问清楚两件事

- **正式发布还是先草稿**（`draft: true` 不会出现在网站上）。
- 用户有没有指定分类、标签、标题。没指定就按参考文件自己拟，在交付时列出来让用户确认。

已经从上下文知道的就别再问。

### A. Obsidian 系列文件夹 → `scripts/obsidian_publish.py`

文件夹里是 `00_目录.md`、`01_xxx.md`… 和 `figures/` 时用脚本，它会处理 H1、wikilink、图片、系列字段和封面：

```bash
uv run python scripts/obsidian_publish.py <vault>/Papers/<论文名> \
  --slug <slug> --tags <标签…> --topics <最细一级分类> \
  --paper-title "<论文全名>" --arxiv <编号> --code <仓库URL> --venue "<会议 年份>" \
  --summary "<目录篇摘要>" [--publish] [--dry-run]
```

先 `--dry-run` 看计划。脚本会提醒缺「TL;DR」「我的看法」小节，只是提醒，不用为此改用户的笔记。

**已经发布过的系列不要用 `--force` 重跑**：它会把所有篇的 `date` 刷成现在，整个系列在首页和归档里跳到最前面。要更新内容时，先在临时目录生成一份（`--blog <临时目录>`），和线上逐篇 diff，只把真正变了的文件改过去。

### B. 单篇 Markdown → 手动建 bundle

1. 建 `content/posts/<slug>/index.md`，slug 用小写字母、数字、连字符（它就是网址）。图片复制到同目录的 `figures/`。
2. 删掉正文开头的 `# 标题`，标题放进 front matter。
3. 转换 Obsidian 语法：`![[x.png]]` → `![说明](figures/x.png)`；`![[论文.pdf]]` → arXiv 链接；`[[笔记名]]` → 已发布文章的 `/posts/<slug>/` 链接，没发布的改成纯文字。
4. 按 `references/frontmatter.md` 写 front matter。
5. 正文内容**不要改写**（用户的笔记就是要原样发布）。只做格式转换；觉得有地方该改，列出来问用户。

### C. 从零开始写

直接建 `content/posts/<slug>/index.md`，front matter 照 `references/frontmatter.md` 里的示例写（不要用 `hugo new` 的默认模板：缺 categories、标题是英文）。正文按内容组织，`references/writing-style.md` 里有可以参考的结构；精读一篇论文时，`archetypes/paper/index.md` 的骨架（`hugo new content posts/<slug> --kind paper`）可以当起点，用不上的小节删掉。写完对照那份文件的「发布前自查」过一遍。

### 1. 对齐 ASCII 框图

框图统一按「中文占 2 列、其他字符占 1 列」画，博客的代码块字体也是按这个规则渲染的。凭眼睛画几乎一定对不齐，所以写完跑一次：

```bash
uv run python scripts/fix_ascii_boxes.py content/posts/<slug>/index.md
```

它只增删空格和 `─`，不改文字。**如果这篇来自 Obsidian 笔记，对原稿也跑一次**，两边的框图才一致（Obsidian 里需要开启 `ascii-diagram-align` CSS 片段才显示对齐）。

### 2. 格式检查

```bash
uv run python scripts/check_post.py content/posts/<slug>
```

必须 0 个错误。提醒逐条看一下，合理的可以留着（比如摘要稍短）。系列文章要把整个系列的目录一起传进去，它会检查「每个系列正好一篇入口」。

### 3. 本地构建并验证

```bash
OUT="$(mktemp -d)/public"                   # 每次用新的空目录，不会看到上一次的旧文件
hugo build --gc --minify -d "$OUT"
P="$OUT/posts/<slug>/index.html"
grep -o '<img' "$P" | wc -l                 # 应等于正文里引用的图片数
grep -oE 'class="?katex' "$P" | wc -l       # 有公式时不为 0
grep -c '\$\$' "$P"                          # 应为 0：没有没渲染的公式
```

然后在生成的 HTML 里确认，而不是只看「构建成功」：

- `<img` 的数量等于正文里引用的图片数；
- 有公式的话 katex 不为 0，且没有残留的 `$$`；
- 首页 `$OUT/index.html` 里能找到 `/posts/<slug>/`（系列分篇不会单独出现，这是正常的）。

构建只有一堆 `found no layout file` 警告、页面是空的，说明主题子模块没拉：`git submodule update --init --recursive`。

改了模板或样式、或者文章里有复杂的图表时，用 `hugo server` 在浏览器里看一眼桌面和手机宽度。

### 4. 交付给用户，等同意再推送

推送就是公开发布，**每次都先问**。给用户看：标题、分类/研究领域/标签、摘要、地址、做了哪些格式转换、有哪些拿不准的地方。用户同意后：

```bash
git add content/posts/<slug> [其他改动]
git commit -m "Publish <主题> note"       # 英文祈使句；末尾的 Co-Authored-By 署名行照当前会话的要求加
git push origin main
gh run watch $(gh run list --limit 1 --json databaseId -q '.[0].databaseId') --exit-status
curl -s -o /dev/null -w '%{http_code}\n' https://dhyuk54.github.io/posts/<slug>/
```

部署成功、线上地址返回 200，才算发布完成。告诉用户地址；如果看到旧页面，Cmd+Shift+R 强制刷新。

## 改已有文章

- 不改已发布文章的 `date`。
- 改格式时只动格式，内容变化要先问。
- 改完同样跑 `check_post.py` 和构建验证；改动面大时用 `check_post.py content/posts/*/` 查全站。
- 这篇如果来自 Obsidian 原稿，问用户要不要同步改原稿。
