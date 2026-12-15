"""MkDocs hook: point links that leave docs/ at the files on GitHub.

Pages such as docs/iris-methodology.md link to ../gds/README.md or ../software/... so
they read correctly on GitHub. On the docs site those files don't exist, so this hook
rewrites any relative link that resolves outside docs/ to the file's GitHub page
(or its raw URL for images). The Markdown files themselves are left unchanged.
"""

import posixpath
import re

REPO = "https://github.com/crossbar-inc/daric-iris"
BRANCH = "main"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")


def on_page_markdown(markdown, page, config, files):
    page_dir = posixpath.dirname(page.file.src_uri)

    def rewrite(m):
        bang, text, target = m.groups()
        if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith(("#", "/")):
            return m.group(0)
        path, sep, anchor = target.partition("#")
        resolved = posixpath.normpath(posixpath.join("docs", page_dir, path))
        if resolved.startswith("docs/") or resolved == "docs":
            return m.group(0)
        if resolved.startswith(".."):
            return m.group(0)
        if bang or resolved.lower().endswith(IMAGE_EXT):
            url = f"https://raw.githubusercontent.com/crossbar-inc/daric-iris/{BRANCH}/{resolved}"
        else:
            kind = "blob" if posixpath.splitext(resolved)[1] else "tree"
            url = f"{REPO}/{kind}/{BRANCH}/{resolved}"
        return f"{bang}[{text}]({url}{sep}{anchor})"

    return LINK.sub(rewrite, markdown)
