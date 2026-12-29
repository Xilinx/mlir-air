# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""MkDocs hook that publishes programming_guide/ as site pages.

The guide lives at the repository root, next to its designs and tests, and is
linked into the site as docs/programming_guide (a symlink the docs workflow
creates). Its markdown is written for reading on GitHub, so at build time this
hook rewrites the links of its pages:

* a link to another guide page, or to a guide directory with a README.md,
  becomes a link to that page;
* a link to a file under docs/ becomes a link to the site page built from it;
* any other link into the repository (a design, a kernel, a Makefile, an
  example directory, or a docs/ file the site excludes) becomes a GitHub URL.

A relative link whose target does not exist is reported as a warning, which
fails a strict build.

It also drops the Prev/Top/Next line that ends each guide page, since the
theme's footer provides the same navigation on the site.
"""

import logging
import os
import re
import urllib.parse

log = logging.getLogger("mkdocs.hooks.programming_guide")

GITHUB = "https://github.com/Xilinx/mlir-air"
REF = os.environ.get("DOCS_GITHUB_REF", "main")

# [label](target) or [label](target "title"); labels may nest one level.
_LINK = re.compile(
    r"(?P<label>\[(?:[^\[\]]|\[[^\[\]]*\])*\])"
    r"\((?P<target>[^\s()]+)(?P<title>\s+\"[^\"]*\")?\)"
)
# The last line of a guide page: navigation links joined by "&middot;", or a
# single "→" link, after a "-----" rule.
_FOOTER = re.compile(r"\n-{5,}\n(?=[^\n]*(?:&middot;|→))[^\n]*\n*\Z")


def _github(path, is_dir):
    rel = "/".join(urllib.parse.quote(p) for p in path.split(os.sep))
    return f"{GITHUB}/{'tree' if is_dir else 'blob'}/{REF}/{rel}"


def _rewrite(target, page_src, page_dir, docs_dir, repo, published):
    if re.match(r"^[a-z][a-z0-9+.-]*:|^#|^/", target):
        return None
    path, sep, anchor = target.partition("#")
    suffix = sep + anchor
    real = os.path.realpath(
        os.path.join(os.path.dirname(page_src), urllib.parse.unquote(path))
    )
    if os.path.commonpath([real, repo]) != repo:
        return None
    if not os.path.exists(real):
        log.warning("%s: link target '%s' does not exist", page_src, target)
        return None
    guide = os.path.join(repo, "programming_guide")
    docs = os.path.realpath(docs_dir)
    readme = os.path.join(real, "README.md")
    if os.path.isdir(real) and os.path.commonpath([real, guide]) == guide:
        if os.path.isfile(readme):
            real = readme
    if real.endswith(".md"):
        if os.path.commonpath([real, guide]) == guide:
            site = os.path.join(
                docs_dir, "programming_guide", os.path.relpath(real, guide)
            )
        elif os.path.commonpath([real, docs]) == docs:
            rel = os.path.relpath(real, docs)
            site = os.path.join(docs_dir, rel) if published(rel) else None
        else:
            site = None
        if site is not None:
            return os.path.relpath(site, page_dir).replace(os.sep, "/") + suffix
    return _github(os.path.relpath(real, repo), os.path.isdir(real)) + suffix


def on_page_markdown(markdown, page, config, files):
    src = page.file.abs_src_path
    docs_dir = os.path.abspath(config["docs_dir"])
    repo = os.path.dirname(os.path.realpath(docs_dir))
    guide = os.path.join(repo, "programming_guide")
    page_src = os.path.realpath(src)
    if os.path.commonpath([page_src, guide]) != guide:
        return markdown
    page_dir = os.path.dirname(os.path.abspath(src))

    def published(rel):
        f = files.get_file_from_path(rel.replace(os.sep, "/"))
        return f is not None and f.inclusion.is_included()

    def sub(m):
        new = _rewrite(m.group("target"), page_src, page_dir, docs_dir, repo, published)
        if new is None:
            return m.group(0)
        return f"{m.group('label')}({new}{m.group('title') or ''})"

    markdown = _FOOTER.sub("\n", markdown)
    return _LINK.sub(sub, markdown)
