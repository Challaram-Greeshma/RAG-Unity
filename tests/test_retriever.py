from rag.retriever import (
    EXPLICIT_KIND_BONUS,
    KIND_BONUS,
    RAGRetriever,
    assemble_results,
    definition_bonus,
    docs_kind_preference,
    explicit_corpus_request,
    is_low_quality_chunk,
    lexical_bonus,
    salient_terms,
    title_coverage_bonus,
    title_query_tokens,
    top_page_keys,
)


def _top_sources(docs) -> list[str]:
    return [doc["metadata"].get("source_file", "") for doc in docs]


def test_title_names_cover_unity_intro_and_howto_pages():
    from rag.retriever import title_names

    game_object = title_names("GameObject")
    assert "Introduction to GameObjects" in game_object
    assert "The GameObject class" in game_object
    assert "Creating scripts" in title_names("script")
    assert "Create prefabs" in title_names("Prefab")


def test_salient_terms_keep_unity_identifiers():
    assert salient_terms("What is a GameObject?") == ["GameObject"]
    assert "2D" in salient_terms("How do I switch between 2D and 3D mode?")
    assert "3D" in salient_terms("How do I switch between 2D and 3D mode?")


def test_docs_kind_preference_follows_the_question():
    assert docs_kind_preference("What is a Camera in the Unity Scripting API?") == "ScriptReference"
    assert docs_kind_preference("What does the GameObject class represent in the Manual?") == "Manual"
    assert docs_kind_preference("How do I add a component to a GameObject in script?") == "ScriptReference"
    assert docs_kind_preference("How do I create a C# script in Unity?") is None


def test_low_quality_chunk_rejects_headings_and_keeps_sentences():
    assert is_low_quality_chunk(
        "Prefabs",
        {"block_type": "heading", "title": "Prefabs", "section": "Prefabs"},
    )
    assert is_low_quality_chunk("Prefabs", {"title": "Prefabs", "section": "Prefabs"})
    assert not is_low_quality_chunk(
        "A prefab is a reusable asset.",
        {"title": "Prefabs", "section": "Description", "block_type": "section"},
    )


def test_assemble_returns_page_body_instead_of_a_heading():
    heading = {
        "id": "Manual/Prefabs.html::0",
        "content": "Prefabs",
        "metadata": {
            "title": "Prefabs",
            "section": "Prefabs",
            "source_path": "Manual/Prefabs.html",
            "source_file": "Prefabs.html",
            "block_type": "heading",
        },
        "similarity_score": 0.81,
    }
    body = {
        "id": "Manual/Prefabs.html::1",
        "content": "A prefab is a reusable asset that acts as a template for instances in the scene.",
        "metadata": {
            "title": "Prefabs",
            "section": "Prefabs",
            "source_path": "Manual/Prefabs.html",
            "source_file": "Prefabs.html",
            "block_type": "paragraph",
        },
        "similarity_score": 0.44,
    }
    noise = {
        "id": "Manual/Other.html::0",
        "content": "Joints describe how two rigid bodies attach. This note mentions prefabs only in passing.",
        "metadata": {
            "title": "Joints",
            "section": "Joints",
            "source_path": "Manual/Other.html",
            "source_file": "Other.html",
            "block_type": "paragraph",
        },
        "similarity_score": 0.52,
    }

    docs = assemble_results(
        [heading, noise],
        {
            "Manual/Prefabs.html": [heading, body],
            "Manual/Other.html": [noise],
        },
        ["Prefab"],
        top_k=3,
        score_threshold=0.2,
        kind_preference=None,
    )

    ids = [doc["id"] for doc in docs]
    assert ids[0] == "Manual/Prefabs.html::1"
    assert "Manual/Prefabs.html::0" not in ids
    assert "Manual/Other.html::0" not in ids


def _page(path: str, title: str, kind: str, score: float) -> dict:
    return {
        "id": f"{path}::0",
        "content": f"{title} describes the behavior in enough detail to answer a question.",
        "metadata": {
            "title": title,
            "section": title,
            "source_path": path,
            "source_file": path.rsplit("/", 1)[-1],
            "docs_kind": kind,
            "block_type": "section",
        },
        "similarity_score": score,
    }


def test_manual_preference_drops_script_reference_pages():
    pages = top_page_keys(
        [
            _page("ScriptReference/GameObject.html", "GameObject", "ScriptReference", 0.84),
            _page("Manual/class-GameObject.html", "The GameObject class", "Manual", 0.61),
        ],
        ["GameObject"],
        "Manual",
        0.2,
    )
    assert pages == ["Manual/class-GameObject.html"]


def test_unscoped_question_keeps_manual_and_script_pages():
    pages = top_page_keys(
        [
            _page("ScriptReference/GameObject.html", "GameObject", "ScriptReference", 0.84),
            _page("Manual/GameObjects.html", "Introduction to GameObjects", "Manual", 0.58),
        ],
        ["GameObject"],
        None,
        0.2,
    )
    assert "ScriptReference/GameObject.html" in pages
    assert "Manual/GameObjects.html" in pages


def test_page_limit_keeps_six_close_pages():
    docs = [
        _page(f"Manual/page-{index}.html", f"Topic {index}", "Manual", 0.80 - index * 0.02)
        for index in range(7)
    ]
    pages = top_page_keys(docs, ["Topic"], None, 0.2)
    assert len(pages) == 6


def test_explicit_corpus_request_is_stronger_than_a_script_mention():
    assert explicit_corpus_request("What is a Camera in the Unity Scripting API?")
    assert explicit_corpus_request("What does the GameObject class represent in the Manual?")
    assert not explicit_corpus_request("How do I add a component to a GameObject in script?")

    meta = {
        "title": "Camera",
        "section": "Description",
        "source_path": "Manual/class-Camera.html",
        "docs_kind": "Manual",
    }
    weak = lexical_bonus(["Camera"], meta, "Manual", KIND_BONUS)
    strong = lexical_bonus(["Camera"], meta, "Manual", EXPLICIT_KIND_BONUS)
    assert abs((strong - weak) - (EXPLICIT_KIND_BONUS - KIND_BONUS)) < 1e-9


def _primary_and_others(other_similarity: float):
    primary = []
    for index in range(6):
        primary.append({
            "id": f"Manual/Camera.html::{index}",
            "content": f"Camera fact {index}. The component stores a setting used in the scene.",
            "metadata": {
                "title": "Camera",
                "section": "Properties",
                "source_path": "Manual/Camera.html",
                "docs_kind": "Manual",
                "block_type": "section",
            },
            "similarity_score": 0.9 - index * 0.01,
        })
    candidates = [primary[0]]
    page_chunks = {"Manual/Camera.html": primary}
    for index in range(5):
        path = f"Manual/other-{index}.html"
        other = _page(path, f"Topic {index}", "Manual", other_similarity)
        candidates.append(other)
        page_chunks[path] = [other]
    return candidates, page_chunks


def _primary_count(docs) -> int:
    return sum(1 for doc in docs if doc["metadata"]["source_path"] == "Manual/Camera.html")


def test_weak_other_pages_do_not_reserve_slots_from_the_best_page():
    candidates, page_chunks = _primary_and_others(0.5)
    docs = assemble_results(
        candidates, page_chunks, [], top_k=7, score_threshold=0.2, kind_preference=None
    )
    assert _primary_count(docs) == 6


def test_close_other_pages_each_get_a_slot_and_best_page_keeps_two():
    candidates, page_chunks = _primary_and_others(0.85)
    docs = assemble_results(
        candidates, page_chunks, [], top_k=7, score_threshold=0.2, kind_preference=None
    )
    assert len(docs) == 7
    assert _primary_count(docs) == 2
    assert len({doc["metadata"]["source_path"] for doc in docs}) == 6


def test_description_outranks_a_longer_parameter_list():
    description = {
        "id": "ScriptReference/Camera.html::0",
        "content": (
            "Camera\nSection: Description\nPath: ScriptReference/Camera.html\n\n"
            "A camera is a device through which the player views the world."
        ),
        "metadata": {
            "title": "Camera",
            "section": "Description",
            "source_path": "ScriptReference/Camera.html",
            "block_type": "section",
        },
        "similarity_score": 0.55,
    }
    parameters = {
        "id": "ScriptReference/Camera.html::1",
        "content": (
            "Camera\nSection: Parameters\nPath: ScriptReference/Camera.html\n\n"
            + " ".join(["Camera parameter field"] * 80)
        ),
        "metadata": {
            "title": "Camera",
            "section": "Parameters",
            "source_path": "ScriptReference/Camera.html",
            "block_type": "section",
        },
        "similarity_score": 0.56,
    }
    docs = assemble_results(
        [parameters, description],
        {"ScriptReference/Camera.html": [parameters, description]},
        ["Camera"],
        top_k=2,
        score_threshold=0.2,
        kind_preference=None,
    )
    assert docs[0]["id"] == "ScriptReference/Camera.html::0"


def test_title_coverage_rewards_pages_that_name_several_question_words():
    tokens = title_query_tokens("How do I add a component to a GameObject in script?")
    assert tokens == ["add", "component", "gameobject", "script"]
    add_component = {
        "title": "GameObject.AddComponent",
        "source_path": "ScriptReference/GameObject.AddComponent.html",
    }
    game_object = {"title": "GameObject", "source_path": "ScriptReference/GameObject.html"}
    assert title_coverage_bonus(tokens, add_component) > 0.15
    assert title_coverage_bonus(tokens, game_object) == 0.0
    prefabs = {"title": "Create prefabs", "source_path": "Manual/CreatingPrefabs.html"}
    assert title_coverage_bonus(title_query_tokens("How do I create a Prefab asset?"), prefabs) > 0.0


def test_page_intro_bonus_needs_a_substantive_body():
    lead_in = {"title": "Create prefabs", "section": "Create prefabs", "body_chars": 138}
    intro = {"title": "Scenes", "section": "Scenes", "body_chars": 600}
    description = {"title": "Camera", "section": "Description", "body_chars": 90}
    assert definition_bonus(lead_in) == 0.0
    assert definition_bonus(intro) > 0.0
    assert definition_bonus(description) > 0.0


def _chunk(path: str, index: int, section: str, similarity: float, known: bool) -> dict:
    return {
        "id": f"{path}::{index}",
        "content": f"Camera {section} text number {index} describes one setting in detail.",
        "metadata": {
            "title": "Camera",
            "section": section,
            "source_path": path,
            "docs_kind": "ScriptReference",
            "block_type": "section",
        },
        "similarity_score": similarity,
        "similarity_known": known,
    }


def test_chunk_with_real_similarity_outranks_unscored_siblings():
    path = "ScriptReference/Camera.html"
    scored_best = _chunk(path, 0, "Properties", 0.60, True)
    description = _chunk(path, 1, "Description", 0.55, True)
    siblings = [_chunk(path, index, "Public Methods", 0.0, False) for index in range(2, 8)]
    docs = assemble_results(
        [scored_best],
        {path: [scored_best, description, *siblings]},
        [],
        top_k=3,
        score_threshold=0.2,
        kind_preference=None,
    )
    assert "ScriptReference/Camera.html::1" in [doc["id"] for doc in docs]


def test_page_with_strongest_chunk_gets_the_first_other_slot():
    primary = [
        _chunk("Manual/Prefabs.html", index, "Prefabs", 0.70, True) for index in range(2)
    ]
    weak = _chunk("ScriptReference/Util.html", 0, "Description", 0.64, True)
    strong = _chunk("Manual/CreatingPrefabs.html", 0, "Create a prefab asset", 0.82, True)
    candidates = [primary[0], weak, strong]
    page_chunks = {
        "Manual/Prefabs.html": primary,
        "ScriptReference/Util.html": [weak],
        "Manual/CreatingPrefabs.html": [strong],
    }
    docs = assemble_results(
        candidates,
        page_chunks,
        [],
        top_k=3,
        score_threshold=0.2,
        kind_preference=None,
    )
    assert "Manual/CreatingPrefabs.html::0" in [doc["id"] for doc in docs]


def test_assemble_respects_score_threshold():
    doc = {
        "id": "Manual/Other.html::0",
        "content": "A long paragraph about rendering that is unrelated to rainforest canopies and photosynthesis.",
        "metadata": {
            "title": "Rendering",
            "section": "Rendering",
            "source_path": "Manual/Other.html",
            "block_type": "paragraph",
        },
        "similarity_score": 0.31,
    }
    assert assemble_results(
        [doc],
        {},
        ["photosynthesis", "rainforest"],
        top_k=3,
        score_threshold=0.85,
        kind_preference=None,
    ) == []


def test_ingest_stores_chunks_with_deterministic_ids(ingested):
    vector_store, _embedding_manager = ingested
    count = vector_store.collection.count()
    assert count > 0

    sample = vector_store.collection.get(limit=min(5, count), include=["metadatas"])
    assert sample["ids"]
    assert all("::" in doc_id for doc_id in sample["ids"])


def test_retrieve_scripts_from_workflow_page(ingested):
    vector_store, embedding_manager = ingested
    retriever = RAGRetriever(vector_store, embedding_manager)

    docs = retriever.retrieve("What is a script", top_k=5, score_threshold=0.2)

    assert docs
    assert all(doc["similarity_score"] >= 0.2 for doc in docs)
    joined = " ".join(doc["content"].lower() for doc in docs)
    assert "script" in joined
    assert "2d-game-creation-wokflow.html" in _top_sources(docs)


def test_retrieve_2d_3d_mode_switch(ingested):
    vector_store, embedding_manager = ingested
    retriever = RAGRetriever(vector_store, embedding_manager)

    docs = retriever.retrieve(
        "How do I switch between 2D and 3D mode",
        top_k=5,
        score_threshold=0.2,
    )

    assert docs
    sources = _top_sources(docs)
    assert "2DAnd3DModeSettings.html" in sources or "2Dor3D.html" in sources
    joined = " ".join(doc["content"].lower() for doc in docs)
    assert "2d" in joined and "3d" in joined


def test_retrieve_sorting_layer(ingested):
    vector_store, embedding_manager = ingested
    retriever = RAGRetriever(vector_store, embedding_manager)

    docs = retriever.retrieve(
        "Where is the new sorting layer",
        top_k=5,
        score_threshold=0.2,
    )

    assert docs
    assert "2d-renderer-sorting.html" in _top_sources(docs)
    joined = " ".join(doc["content"].lower() for doc in docs)
    assert "layer" in joined


def test_high_score_cutoff_filters_unrelated_query(ingested):
    vector_store, embedding_manager = ingested
    retriever = RAGRetriever(vector_store, embedding_manager)

    docs = retriever.retrieve(
        "photosynthesis in rainforest canopies",
        top_k=5,
        score_threshold=0.85,
    )

    assert docs == []
