---
title: Hello World：博客上线了
date: 2026-12-13T10:00:00+09:00
draft: false
tags: [博客, Hugo]
summary: 用 Hugo + PaperMod 搭建，push 到 GitHub 后由 Actions 自动部署到 GitHub Pages。
---

这是第一篇文章。这个博客由以下几部分组成：

- **Hugo**：把 Markdown 转换成静态网页
- **PaperMod**：主题
- **GitHub Actions**：每次 `git push` 后自动构建并部署
- **GitHub Pages**：免费托管

## 写新文章

```bash
hugo new content posts/my-new-post.md   # 生成草稿（draft: true）
hugo server -D                          # 本地预览，-D 表示同时显示草稿
# 写完后把 draft 改成 false，然后：
git add . && git commit -m "新文章" && git push
```
