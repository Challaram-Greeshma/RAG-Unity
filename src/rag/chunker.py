import re
from pathlib import Path

from langchain_core.documents import Document

from rag.data_loader import docs_kind, relative_source
from rag.html_parser import extract_blocks, parse_html_article

# all-MiniLM-L12-v2 truncates at 256 tokens. The header shares that budget.
MAX_CHUNK_TOKENS = 240
SHORT_SECTION_TOKENS = 80
MIN_BODY_CHARS = 8


def estimate_tokens(text: str) -> int:
    """Approximate embedder tokens without loading the model. ~4 characters each."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def render_chunk_text(title: str, section: str, source_path: str, body: str) -> str:
    """Put the page title and section hierarchy in the embedded text."""
    header = [title.strip() or section.strip() or "Documentation"]
    if section.strip() and section.strip() != header[0]:
        header.append(f"Section: {section.strip()}")
    if source_path:
        header.append(f"Path: {source_path}")
    cleaned = re.sub(r"\n{3,}", "\n\n", body).strip()
    return "\n".join(header) + "\n\n" + cleaned


def _format_paths(paths: list[tuple[str, ...]]) -> str:
    paths = [path for path in paths if path]
    if not paths:
        return ""
    if len(paths) == 1:
        return " > ".join(paths[0])

    prefix = list(paths[0])
    for path in paths[1:]:
        shared = 0
        while shared < len(prefix) and shared < len(path) and prefix[shared] == path[shared]:
            shared += 1
        prefix = prefix[:shared]

    leaves: list[str] = []
    for path in paths:
        leaf = " > ".join(path[len(prefix):])
        if leaf and leaf not in leaves:
            leaves.append(leaf)
    if prefix and leaves:
        return " > ".join(prefix) + " > " + "; ".join(leaves)
    if prefix:
        return " > ".join(prefix)
    return "; ".join(leaves)


def _substantive(body: str, title: str, section: str) -> bool:
    text = " ".join(body.split())
    labels = {title.strip().lower(), section.strip().lower()}
    for piece in re.split(r"\s*(?:>|;)\s*", section):
        if piece.strip():
            labels.add(piece.strip().lower())
    if not text or text.lower().rstrip(".") in labels:
        return False
    return len(text) >= MIN_BODY_CHARS


def _section_label(section: dict, title: str) -> str:
    formatted = _format_paths([part["path"] for part in section["parts"]])
    return formatted or title or "Documentation"


def _render_units(units: list[dict]) -> str:
    lines: list[str] = []
    last_label = None
    for unit in units:
        label = unit.get("label") or ""
        if label and label != last_label:
            if lines:
                lines.append("")
            lines.append(label)
            last_label = label
        for block in unit["blocks"]:
            text = (block.get("text") or "").strip()
            if text:
                lines.append(text)
    return "\n".join(lines).strip()


def _group_blocks(blocks: list[dict]) -> list[list[dict]]:
    """Keep a code block with the explanation immediately before it."""
    groups: list[list[dict]] = []
    index = 0
    while index < len(blocks):
        block = blocks[index]
        if (
            index + 1 < len(blocks)
            and block.get("type") != "code"
            and blocks[index + 1].get("type") == "code"
        ):
            groups.append([block, blocks[index + 1]])
            index += 2
            continue
        groups.append([block])
        index += 1
    return groups


def _build_sections(blocks: list[dict]) -> list[dict]:
    """One section per heading path. Headings are boundaries, not body text."""
    sections: list[dict] = []
    current: dict | None = None

    def close() -> None:
        nonlocal current
        if current is None:
            return
        current["parts"] = [part for part in current["parts"] if part["blocks"]]
        if current["parts"]:
            sections.append(current)
        current = None

    for block in blocks:
        path = tuple(block.get("section_path") or ())
        if block.get("type") == "heading":
            if current is None or current["parts"][-1]["path"] != path:
                close()
                current = {
                    "parts": [{
                        "label": path[-1] if path else "",
                        "path": path,
                        "tag": block.get("tag") or "section",
                        "blocks": [],
                    }],
                }
            continue

        if current is None or current["parts"][-1]["path"] != path:
            close()
            current = {
                "parts": [{
                    "label": path[-1] if path else "",
                    "path": path,
                    "tag": "section",
                    "blocks": [],
                }],
            }
        text = (block.get("text") or "").strip()
        if text:
            current["parts"][-1]["blocks"].append(block)

    close()
    return sections


def _units_for(section: dict) -> list[dict]:
    show_labels = len(section["parts"]) > 1
    units: list[dict] = []
    for part in section["parts"]:
        for group in _group_blocks(part["blocks"]):
            units.append({
                "label": part["label"] if show_labels else "",
                "blocks": group,
            })
    return units


def _body(section: dict) -> str:
    return _render_units(_units_for(section))


def _chunk_tokens(section: dict, title: str, source_path: str) -> int:
    label = _section_label(section, title)
    return estimate_tokens(render_chunk_text(title, label, source_path, _body(section)))


def _is_short(section: dict) -> bool:
    return estimate_tokens(_body(section)) <= SHORT_SECTION_TOKENS


def _last_part(section: dict) -> dict:
    return section["parts"][-1]


def _level(section: dict) -> int | None:
    path = _last_part(section)["path"]
    return len(path) + 1 if path else None


def _parent(section: dict) -> tuple[str, ...]:
    return _last_part(section)["path"][:-1]


def _combine(left: dict, right: dict) -> dict:
    return {"parts": left["parts"] + right["parts"]}


def _can_attach(prev: dict, nxt: dict, title: str, source_path: str) -> bool:
    """Merge short siblings, or a short lead-in into the child section that follows."""
    combined = _combine(prev, nxt)
    if _chunk_tokens(combined, title, source_path) > MAX_CHUNK_TOKENS:
        return False
    same_level = _level(prev) is not None and _level(prev) == _level(nxt) and _parent(prev) == _parent(nxt)
    if same_level and (_is_short(prev) or _is_short(nxt)):
        return True
    return _is_short(prev) and _parent(nxt) == _last_part(prev)["path"]


def _merge_short_sections(sections: list[dict], title: str, source_path: str) -> list[dict]:
    if not sections:
        return []
    merged = [sections[0]]
    for section in sections[1:]:
        if _can_attach(merged[-1], section, title, source_path):
            merged[-1] = _combine(merged[-1], section)
        else:
            merged.append(section)
    return merged


def _pack_section(section: dict, title: str, source_path: str) -> list[str]:
    """Split a long section between paragraph, list, code, and table-row units."""
    label = _section_label(section, title)
    units = _units_for(section)
    packs: list[list[dict]] = []
    current: list[dict] = []
    for unit in units:
        trial = current + [unit]
        text = render_chunk_text(title, label, source_path, _render_units(trial))
        if current and estimate_tokens(text) > MAX_CHUNK_TOKENS:
            packs.append(current)
            current = [unit]
        else:
            current = trial
    if current:
        packs.append(current)
    return [_render_units(pack) for pack in packs if _render_units(pack)]


def iter_section_bodies(blocks: list[dict], title: str, source_path: str = ""):
    """Yield ``(section_label, tag, body)`` after heading cuts, short merges, and splits."""
    sections = _merge_short_sections(_build_sections(blocks), title, source_path)
    for section in sections:
        label = _section_label(section, title)
        tag = section["parts"][0].get("tag") or "section"
        for body in _pack_section(section, title, source_path):
            if body:
                yield label, tag, body


def chunk_html_file(
    html_file: str | Path,
    data_directory: str | Path | None = None,
) -> list[Document]:
    """Parse one HTML page once and return section-sized chunks."""
    html_file = Path(html_file)
    article, title = parse_html_article(html_file)
    blocks = extract_blocks(article, page_title=title)
    if not blocks:
        text = article.get_text("\n", strip=True)
        if not text.strip():
            return []
        blocks = [{
            "type": "article",
            "tag": "article",
            "text": text,
            "section_path": [],
            "page_title": title,
        }]

    source_path = relative_source(html_file, data_directory)
    kind = docs_kind(html_file)
    chunks = []
    for index, (section, tag, body) in enumerate(iter_section_bodies(blocks, title, source_path)):
        if not _substantive(body, title, section):
            continue
        chunks.append(
            Document(
                page_content=render_chunk_text(title, section, source_path, body),
                metadata={
                    "source": str(html_file.resolve()),
                    "source_file": html_file.name,
                    "source_path": source_path,
                    "docs_kind": kind,
                    "file_type": "html",
                    "title": title,
                    "block_type": "section",
                    "tag": tag,
                    "section": section,
                    "section_path": section,
                    "block_index": index,
                    "body_chars": len(body),
                },
            )
        )
    return chunks


def split_documents(
    documents: list[Document],
    data_directory: str | Path | None = None,
) -> list[Document]:
    """Chunk loaded HTML documents using structured article blocks."""
    all_chunks = []
    verbose = len(documents) < 50

    print(f"Splitting {len(documents)} documents into semantic chunks")

    for doc in documents:
        html_file = Path(doc.metadata["source"])
        if verbose:
            print(f"\nChunking: {html_file.name}")
        try:
            chunks = chunk_html_file(html_file, data_directory)
            all_chunks.extend(chunks)
            if verbose:
                print(f"  [ok] Split into {len(chunks)} chunks")
        except Exception as e:
            print(f"  [error] {html_file}: {e}")

    print(f"\nTotal chunks: {len(all_chunks)}")
    return all_chunks
