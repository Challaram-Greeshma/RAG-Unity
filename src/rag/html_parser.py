import re
from pathlib import Path

from bs4 import BeautifulSoup


_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def _has_words(text: str) -> bool:
    return any(char.isalnum() for char in text)


def _clean_inline(text: str) -> str:
    text = _INVISIBLE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_html_article(html_file: str | Path):
    """Load a Unity docs HTML file and return the cleaned article node plus title."""
    html_file = Path(html_file)
    with html_file.open("r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "lxml")

    h1 = soup.find("h1")
    article = h1.find_parent("div", class_="section") if h1 else None
    if article is None:
        article = (
            soup.select_one("#content-wrap div.section")
            or soup.select_one("div.content div.section")
            or soup.find("div", class_="section")
            or soup.find("body")
            or soup
        )

    for noise in article.select(
        "div.breadcrumbs, div.nextprev, script, style, span.tooltiptext, "
        "div.suggest, div.footer-wrapper, div.footer"
    ):
        noise.decompose()

    if h1 is not None:
        title = _clean_inline(h1.get_text(" ", strip=True))
    else:
        heading = article.find(["h2", "h3", "h4"])
        title = _clean_inline(heading.get_text(" ", strip=True)) if heading is not None else ""
    if not _has_words(title):
        title = html_file.stem
    return article, title


_CONTENT_TAGS = ["h1", "h2", "h3", "h4", "p", "li", "pre", "table", "figcaption"]
_OWN_TEXT_SKIP = {"ul", "ol", "pre", "table"}


def _inside(element, names: set[str]) -> bool:
    parent = element.parent
    while parent is not None:
        if getattr(parent, "name", None) in names:
            return True
        parent = getattr(parent, "parent", None)
    return False


def _own_text(element) -> str:
    """Text of this node, leaving nested lists, code, and tables to their own blocks."""
    parts: list[str] = []
    for child in element.children:
        name = getattr(child, "name", None)
        if name in _OWN_TEXT_SKIP:
            continue
        if name is None:
            parts.append(str(child))
            continue
        if child.find(_OWN_TEXT_SKIP) is not None:
            parts.append(_own_text(child))
        else:
            parts.append(child.get_text(" ", strip=True))
    text = " ".join(part.strip() for part in parts if part and part.strip())
    return _clean_inline(text)


def _list_depth(element) -> int:
    depth = 0
    parent = element.parent
    while parent is not None:
        if getattr(parent, "name", None) == "li":
            depth += 1
        parent = getattr(parent, "parent", None)
    return depth


def _code_text(element) -> str:
    lines = _INVISIBLE.sub("", element.get_text("\n")).splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _signature_text(heading) -> str | None:
    container = heading.find_parent("div", class_="signature")
    if container is None:
        return None
    fragment = BeautifulSoup(str(container), "lxml")
    for tag in fragment.find_all(["h1", "h2", "h3", "h4"]):
        tag.decompose()
    text = _clean_inline(fragment.get_text(""))
    return text if _has_words(text) else None


def _table_blocks(table) -> list[tuple[str, str]]:
    """Return (text, tag) rows. Header cells stay attached to each data row."""
    header: list[str] | None = None
    data_rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            cells = [
                cell for cell in tr.find_all(["th", "td"]) if cell.find_parent("tr") is tr
            ]
        values = [_clean_inline(cell.get_text(" ", strip=True)) for cell in cells]
        if not any(values):
            continue
        is_header = bool(cells) and all(cell.name == "th" for cell in cells)
        if is_header and header is None and not data_rows:
            header = values
            continue
        data_rows.append(values)

    rendered: list[tuple[str, str]] = []
    for row in data_rows:
        if header:
            parts = []
            for index, value in enumerate(row):
                if not value:
                    continue
                label = header[index] if index < len(header) else ""
                parts.append(f"{label}: {value}" if label else value)
            text = "\n".join(parts)
        else:
            text = " | ".join(value for value in row if value)
        if _has_words(text):
            rendered.append((text, "table"))
    return rendered


def extract_blocks(article, page_title: str | None = None) -> list[dict]:
    """Split an HTML article into ordered blocks with inherited heading context.

    Heading blocks carry ``heading_level``. Content blocks do not: they inherit
    ``section_path`` and ``page_title`` from the headings above them. ``h1`` is
    the page title, so it is not pushed onto ``section_path``.
    """
    if not page_title:
        h1 = article.find("h1") if article is not None else None
        page_title = h1.get_text(" ", strip=True) if h1 is not None else ""
    page_title = page_title or ""

    blocks: list[dict] = []
    # (level, text). Level 1 is reserved for the page title and is never stacked.
    stack: list[tuple[int, str]] = []

    def section_path() -> list[str]:
        return [text for _level, text in stack]

    def heading_block(tag: str, level: int, text: str) -> dict:
        return {
            "type": "heading",
            "tag": tag,
            "heading_level": level,
            "text": text,
            "section_path": section_path(),
            "page_title": page_title,
        }

    def content_block(type_: str, tag: str, text: str) -> dict:
        return {
            "type": type_,
            "tag": tag,
            "text": text,
            "section_path": section_path(),
            "page_title": page_title,
        }

    for element in article.find_all(_CONTENT_TAGS):
        if element.name in {"h1", "h2", "h3", "h4"}:
            text = _clean_inline(element.get_text(" ", strip=True))
            if not _has_words(text):
                continue
            level = int(element.name[1])
            if level == 1:
                stack.clear()
                if not page_title:
                    page_title = text
                blocks.append(heading_block(element.name, level, text))
            else:
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
                blocks.append(heading_block(element.name, level, text))
            signature = _signature_text(element)
            if signature:
                blocks.append(content_block("code", "signature", signature))
            continue

        if element.name in {"p", "figcaption"} and _inside(element, {"li", "pre", "table"}):
            continue
        if element.name == "li" and _inside(element, {"pre", "table"}):
            continue
        if element.name == "pre" and _inside(element, {"table"}):
            continue

        if element.name in {"p", "figcaption"}:
            if element.find(["ul", "ol", "pre", "table"]) is not None:
                text = _own_text(element)
            else:
                text = _clean_inline(element.get_text(" ", strip=True))
            if not _has_words(text):
                continue
            blocks.append(content_block("paragraph", element.name, text))
        elif element.name == "li":
            text = _own_text(element)
            if not _has_words(text):
                continue
            indent = "  " * _list_depth(element)
            blocks.append(content_block("list_item", "li", f"{indent}- {text}"))
        elif element.name == "pre":
            text = _code_text(element)
            if not _has_words(text):
                continue
            blocks.append(content_block("code", "pre", text))
        elif element.name == "table":
            for text, tag in _table_blocks(element):
                blocks.append(content_block("table_row", tag, text))

    return blocks
