from rag.chunker import chunk_html_file, split_documents
from rag.data_loader import load_html_file, process_all_data
from rag.html_parser import extract_blocks, parse_html_article

EXPECTED_SAMPLE_FILES = {
    "2d-game-creation-wokflow.html",
    "2DAnd3DModeSettings.html",
    "2d-renderer-sorting.html",
}


def test_load_html_file_extracts_title_and_text(sample_data_dir):
    html_file = sample_data_dir / "2DAnd3DModeSettings.html"
    document = load_html_file(html_file)

    assert document.metadata["source_file"] == "2DAnd3DModeSettings.html"
    assert document.metadata["file_type"] == "html"
    assert "2D and 3D mode settings" in document.metadata["title"]
    assert "switch" in document.page_content.lower()
    assert "2D" in document.page_content


def test_parse_html_article_uses_section_div(sample_data_dir):
    article, title = parse_html_article(
        sample_data_dir / "2d-game-creation-wokflow.html"
    )
    assert "workflow" in title.lower() or "2D" in title
    assert article.name in {"div", "body", "[document]"} or "section" in article.get(
        "class", []
    )


def test_extract_blocks_includes_scripting_section(sample_data_dir):
    article, _title = parse_html_article(
        sample_data_dir / "2d-game-creation-wokflow.html"
    )
    blocks = extract_blocks(article)
    texts = [block["text"].lower() for block in blocks]

    assert blocks
    assert any(block["type"] == "heading" for block in blocks)
    assert any("script" in text for text in texts)


def test_process_all_data_loads_sample_files(sample_data_dir):
    documents = process_all_data(sample_data_dir)
    names = {doc.metadata["source_file"] for doc in documents}

    assert names == EXPECTED_SAMPLE_FILES


def test_chunks_keep_steps_and_drop_heading_only_snippets(sample_data_dir):
    chunks = chunk_html_file(sample_data_dir / "2DAnd3DModeSettings.html", sample_data_dir)
    joined = "\n".join(chunk.page_content for chunk in chunks)

    assert chunks
    assert "Default Behavior Mode" in joined
    assert "Edit > Project Settings" in joined
    assert all(chunk.metadata["block_type"] == "section" for chunk in chunks)
    assert all(chunk.metadata["source_path"].endswith("2DAnd3DModeSettings.html") for chunk in chunks)
    for chunk in chunks:
        assert "Path:" in chunk.page_content
        body = chunk.page_content.split("\n\n", 1)[1]
        assert len(body.strip()) >= 20
        assert body.strip() != chunk.metadata["section"]


def test_workflow_chunks_keep_script_facts(sample_data_dir):
    chunks = chunk_html_file(
        sample_data_dir / "2d-game-creation-wokflow.html",
        sample_data_dir,
    )
    joined = "\n".join(chunk.page_content for chunk in chunks)

    assert "MonoBehaviour" in joined
    assert "GameObjects" in joined
    assert all(chunk.metadata["block_type"] != "heading" for chunk in chunks)


def _write_article(directory, name: str, body: str):
    path = directory / name
    path.write_text(
        f"<html><body><div class=\"section\">{body}</div></body></html>",
        encoding="utf-8",
    )
    return path


def test_extract_blocks_keeps_parent_in_section_path(tmp_path):
    html_file = _write_article(
        tmp_path,
        "Rigidbody2D.html",
        """
        <h1>Rigidbody2D</h1>
        <h2>Methods</h2>
        <h3>AddForceX</h3>
        <p>Adds force to the X component of the velocity.</p>
        <h2>Properties</h2>
        <p>Linear velocity of the body.</p>
        """,
    )
    article, title = parse_html_article(html_file)
    blocks = extract_blocks(article, page_title=title)

    add_force = next(
        block for block in blocks
        if block["type"] == "paragraph" and "X component" in block["text"]
    )
    assert add_force["section_path"] == ["Methods", "AddForceX"]
    assert add_force["page_title"] == "Rigidbody2D"
    assert "heading_level" not in add_force

    heading = next(block for block in blocks if block["text"] == "AddForceX")
    assert heading["type"] == "heading"
    assert heading["heading_level"] == 3
    assert heading["section_path"] == ["Methods", "AddForceX"]

    properties = next(block for block in blocks if "Linear velocity" in block["text"])
    assert properties["section_path"] == ["Properties"]


def test_extract_blocks_keeps_signature_code_and_nested_lists(sample_data_dir, tmp_path):
    html_file = _write_article(
        tmp_path,
        "AddForceX.html",
        """
        <h1>Rigidbody2D.AddForceX</h1>
        <div class="signature"><div class="signature-CS">
          <h2>Declaration</h2>public void AddForceX(float force);
        </div></div>
        <pre><code>void Example()
{
    return;
}</code></pre>
        """,
    )
    article, title = parse_html_article(html_file)
    blocks = extract_blocks(article, page_title=title)
    signature = next(block for block in blocks if block["tag"] == "signature")
    code = next(block for block in blocks if block["tag"] == "pre")

    assert signature["type"] == "code"
    assert signature["section_path"] == ["Declaration"]
    assert "public void AddForceX(float force);" in signature["text"]
    assert "    return;" in code["text"]

    article, title = parse_html_article(sample_data_dir / "2DAnd3DModeSettings.html")
    blocks = extract_blocks(article, page_title=title)
    lighting = [
        block for block in blocks
        if block["type"] == "list_item" and "Lighting Window" in block["text"]
    ]
    skybox = [
        block for block in blocks
        if block["type"] == "list_item"
        and "Skybox" in block["text"]
        and block["section_path"] == ["2D vs 3D mode settings", "In 2D Project mode:"]
    ]
    assert lighting
    assert skybox
    assert "Skybox" not in lighting[0]["text"]
    assert skybox[0]["text"].startswith("  - ")


def test_extract_blocks_reads_pages_without_h1(tmp_path):
    html_file = tmp_path / "camera.html"
    html_file.write_text(
        """
        <html><body>
        <h2>Unity Manual</h2>
        <div class="section">
          <h2>Camera</h2>
          <p>A camera captures the scene.</p>
        </div>
        </body></html>
        """,
        encoding="utf-8",
    )
    article, title = parse_html_article(html_file)
    blocks = extract_blocks(article, page_title=title)
    texts = [block["text"] for block in blocks]

    assert title == "Camera"
    assert any("captures the scene" in text for text in texts)
    assert "Unity Manual" not in texts
    paragraph = next(block for block in blocks if block["type"] == "paragraph")
    assert paragraph["section_path"] == ["Camera"]
    assert paragraph["page_title"] == "Camera"


def test_chunker_keeps_api_signature_with_parameters(tmp_path):
    html_file = _write_article(
        tmp_path,
        "AddForceX.html",
        """
        <h1>Rigidbody2D.AddForceX</h1>
        <div class="signature"><div class="signature-CS">
          <h2>Declaration</h2>public void AddForceX(float force);
        </div></div>
        <h3>Parameters</h3>
        <table>
          <tr><th>Parameter</th><th>Description</th></tr>
          <tr><td>force</td><td>The force along X.</td></tr>
        </table>
        <h3>Description</h3>
        <p>Adds force to the X component only.</p>
        """,
    )
    chunks = chunk_html_file(html_file, tmp_path)
    assert len(chunks) == 1
    text = chunks[0].page_content
    section = chunks[0].metadata["section"]

    assert "Rigidbody2D.AddForceX" in text
    assert "public void AddForceX(float force);" in text
    assert "The force along X." in text
    assert "Adds force to the X component only." in text
    assert "Parameters" in section and "Description" in section
    assert "Declaration" in section


def test_chunker_does_not_absorb_a_later_heading(tmp_path):
    filler = "alpha " * 400
    html_file = _write_article(
        tmp_path,
        "split.html",
        f"""
        <h1>Page</h1>
        <h2>Alpha</h2>
        <p>ALPHA_FACT {filler}</p>
        <h2>Beta</h2>
        <p>BETA_FACT is specific.</p>
        """,
    )
    chunks = chunk_html_file(html_file, tmp_path)
    beta = [chunk for chunk in chunks if "BETA_FACT" in chunk.page_content]
    alpha = [chunk for chunk in chunks if "ALPHA_FACT" in chunk.page_content]

    assert beta
    assert alpha
    assert all("BETA_FACT" not in chunk.page_content for chunk in alpha)
    assert all("Beta" in chunk.metadata["section"] for chunk in beta)
    assert all("Alpha" in chunk.metadata["section"] for chunk in alpha)
    assert all("Page" in chunk.page_content for chunk in beta)


def test_chunker_merges_short_sibling_headings(tmp_path):
    html_file = _write_article(
        tmp_path,
        "overlays.html",
        """
        <h1>Overlays</h1>
        <h2>Scene View</h2>
        <p>Sets the overlay background color.</p>
        <h2>Game View</h2>
        <p>Sets the game overlay color.</p>
        """,
    )
    chunks = chunk_html_file(html_file, tmp_path)
    assert len(chunks) == 1
    text = chunks[0].page_content
    section = chunks[0].metadata["section"]

    assert "Sets the overlay background color." in text
    assert "Sets the game overlay color." in text
    assert "Scene View" in section and "Game View" in section
    assert "Scene View" in text and "Game View" in text


def test_chunker_splits_long_sections_on_paragraphs_and_keeps_code(tmp_path):
    paragraphs = "\n".join(
        f"<p>PARAGRAPH_{index:02d} " + ("word " * 90) + "</p>"
        for index in range(6)
    )
    html_file = _write_article(
        tmp_path,
        "locale.html",
        f"""
        <h1>Localization</h1>
        <h2>Select a Locale</h2>
        <p>INTRO_SENTENCE about LocalizationSettings.</p>
        <pre><code>void SelectLocale() {{ return; }}</code></pre>
        {paragraphs}
        """,
    )
    chunks = chunk_html_file(html_file, tmp_path)
    assert len(chunks) > 1

    code_chunks = [chunk for chunk in chunks if "void SelectLocale" in chunk.page_content]
    assert len(code_chunks) == 1
    assert "INTRO_SENTENCE" in code_chunks[0].page_content
    assert all("Select a Locale" in chunk.metadata["section"] for chunk in chunks)
    assert all("Localization" in chunk.page_content for chunk in chunks)

    markers = [f"PARAGRAPH_{index:02d}" for index in range(6)]
    for marker in markers:
        owners = [chunk for chunk in chunks if marker in chunk.page_content]
        assert len(owners) == 1
        assert marker in owners[0].page_content


def test_split_documents_preserves_source_and_block_index(sample_data_dir):
    documents = process_all_data(sample_data_dir)
    chunks = split_documents(documents)

    assert len(chunks) > len(documents)
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert {chunk.metadata["source_file"] for chunk in chunks} == EXPECTED_SAMPLE_FILES
    assert all("block_index" in chunk.metadata for chunk in chunks)
    assert all("section" in chunk.metadata for chunk in chunks)
