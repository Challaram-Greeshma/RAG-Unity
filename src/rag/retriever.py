import re
from pathlib import Path
from typing import Any

import numpy as np

from rag.embeddings import EmbeddingManager
from rag.vector_store import VectorStore

SEMANTIC_K = 30
KEYWORD_K = 8
TITLE_K = 6
PAGE_SCORE_MARGIN = 0.30
MIN_PRIMARY_SLOTS = 2
OTHER_PAGE_SIM_GAP = 0.15
KIND_BONUS = 0.12
EXPLICIT_KIND_BONUS = 0.30
DEFINITION_BONUS = 0.08
INTRO_MIN_BODY_CHARS = 250

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
STOPWORDS = frozenset({
    "what", "whats", "how", "does", "do", "did", "is", "are", "was", "were",
    "the", "a", "an", "in", "on", "of", "to", "for", "and", "or", "i", "my",
    "with", "between", "from", "that", "this", "it", "be", "can", "you", "your",
    "into", "about", "by", "as", "at", "if", "not", "no", "so", "than", "then",
    "them", "they", "their", "there", "have", "has", "had", "will", "just",
    "more", "also", "other", "such", "only", "own", "same", "very", "should",
    "would", "could", "may", "might", "must", "need", "make", "like", "using",
    "use", "used", "when", "where", "which", "who", "why", "new", "create",
    "creating", "add", "adding", "set", "always", "another", "value", "work",
    "works", "help", "helps", "unity", "please", "tell", "explain", "describe",
    "based", "component", "api", "one", "zero", "does", "can", "able",
    "customize", "customizing", "configure", "configuring",
})


def _is_camel(term: str) -> bool:
    return (
        term[:1].isupper()
        and any(char.islower() for char in term[1:])
        and any(char.isupper() for char in term[1:])
    )


def _term_ok(token: str) -> bool:
    if any(char.isdigit() for char in token):
        return True
    if token.isupper() and len(token) >= 2:
        return True
    return len(token) >= 4


def salient_terms(query: str) -> list[str]:
    """Content words worth matching against a Unity page title or path."""
    seen: set[str] = set()
    terms = []
    for token in TOKEN_RE.findall(query):
        key = token.lower()
        if key in seen or key in STOPWORDS or not _term_ok(token):
            continue
        seen.add(key)
        terms.append(token)
    terms.sort(
        key=lambda term: (
            _is_camel(term),
            any(char.isdigit() for char in term),
            term[:1].isupper(),
            len(term),
        ),
        reverse=True,
    )
    return terms[:5]


def docs_kind_preference(query: str) -> str | None:
    """Manual vs Scripting API when the question says which corpus it wants."""
    text = query.lower()
    if "scripting api" in text or "script reference" in text or "scripting reference" in text:
        return "ScriptReference"
    if "in the manual" in text or "unity manual" in text:
        return "Manual"
    if re.search(r"\bin (a |the )?scripts?\b", text):
        return "ScriptReference"
    return None


def explicit_corpus_request(query: str) -> bool:
    """True when the question names the Manual or the Scripting API, not just 'in script'."""
    text = query.lower()
    if "scripting api" in text or "script reference" in text or "scripting reference" in text:
        return True
    return "in the manual" in text or "unity manual" in text


def _tokens(value: str) -> set[str]:
    tokens: set[str] = set()
    for part in re.findall(r"[A-Za-z0-9]+", value or ""):
        tokens.add(part.lower())
        for piece in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", part):
            tokens.add(piece.lower())
    return tokens


def _term_hit(term: str, tokens: set[str]) -> bool:
    pieces = [piece.lower() for piece in re.findall(r"[A-Za-z0-9]+", term)]
    if not pieces:
        return False

    def one(piece: str) -> bool:
        if piece in tokens:
            return True
        return any(
            len(piece) >= 4
            and len(token) >= 4
            and (token.startswith(piece) or piece.startswith(token))
            for token in tokens
        )

    return all(one(piece) for piece in pieces)


FUNCTION_WORDS = frozenset({
    "what", "whats", "how", "does", "do", "did", "is", "are", "was", "were",
    "the", "a", "an", "in", "on", "of", "to", "for", "and", "or", "i", "my",
    "with", "from", "that", "this", "it", "be", "can", "you", "your", "about",
    "by", "as", "at", "if", "not", "no", "so", "unity", "please", "tell",
    "explain", "describe", "there", "their", "they", "them", "when", "where",
    "which", "who", "why", "should", "would", "could",
})
TITLE_COVERAGE_WEIGHT = 0.06
TITLE_COVERAGE_MIN_HITS = 2
TITLE_COVERAGE_MAX_HITS = 4


def _singular(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def title_query_tokens(query: str) -> list[str]:
    """Every content word of the question, including verbs such as add or create."""
    seen: list[str] = []
    for token in TOKEN_RE.findall(query):
        key = token.lower()
        if key in FUNCTION_WORDS or len(key) < 3 or key in seen:
            continue
        seen.append(key)
    return seen


def title_coverage_bonus(query_tokens: list[str] | None, metadata: dict | None) -> float:
    """Reward pages whose title names several words of the question, such as AddComponent."""
    if not query_tokens:
        return 0.0
    metadata = metadata or {}
    path = str(metadata.get("source_path") or metadata.get("source_file") or "")
    tokens = {
        _singular(token)
        for token in _tokens(str(metadata.get("title") or "")) | _tokens(Path(path).stem)
    }
    hits = sum(1 for token in query_tokens if _singular(token) in tokens)
    if hits < TITLE_COVERAGE_MIN_HITS:
        return 0.0
    return TITLE_COVERAGE_WEIGHT * min(hits, TITLE_COVERAGE_MAX_HITS)


def lexical_bonus(
    terms: list[str],
    metadata: dict | None,
    kind_preference: str | None = None,
    kind_weight: float = KIND_BONUS,
    query_tokens: list[str] | None = None,
) -> float:
    """Boost chunks whose page title or path actually names the query terms."""
    metadata = metadata or {}
    title_tokens = _tokens(str(metadata.get("title") or ""))
    path = str(metadata.get("source_path") or metadata.get("source_file") or "")
    stem_tokens = _tokens(Path(path).stem)
    section_tokens = _tokens(str(metadata.get("section") or ""))
    if not terms:
        bonus = 0.0
    else:
        title_hits = 0
        section_hits = 0
        for term in terms:
            if _term_hit(term, title_tokens) or _term_hit(term, stem_tokens):
                title_hits += 1
            elif _term_hit(term, section_tokens):
                section_hits += 1
        bonus = 0.1 * title_hits + 0.03 * min(section_hits, 2)
        if title_hits == len(terms):
            bonus += 0.15
        if title_tokens and title_hits:
            bonus += 0.15 * (title_hits / len(title_tokens))
        stem_fold = Path(path).stem.lower()
        title_norm = " ".join(str(metadata.get("title") or "").lower().split())
        for term in terms[:3]:
            names = _name_forms(term)
            if stem_fold in names or stem_fold.replace("-", "") in names:
                bonus += 0.25
                break
            if title_norm in names:
                bonus += 0.2
                break
    capped = min(bonus, 0.65) + title_coverage_bonus(query_tokens, metadata)
    if kind_preference and metadata.get("docs_kind") == kind_preference:
        capped += kind_weight
    return capped


def content_overlap_bonus(terms: list[str], content: str) -> float:
    """Small credit for query words in the body. Length is not a reason to rank higher."""
    text = (content or "").lower()
    bonus = 0.0
    for term in terms:
        if term.lower() in text:
            specific = len(term) >= 5 or any(char.isupper() or char.isdigit() for char in term)
            bonus += 0.02 if specific else 0.01
    return bonus


def _body_chars(metadata: dict) -> int:
    try:
        return int(metadata.get("body_chars") or 0)
    except (TypeError, ValueError):
        return 0


def definition_bonus(metadata: dict | None) -> float:
    """Prefer the page intro or a Description section over parameter tables and link lists."""
    metadata = metadata or {}
    section = " ".join(str(metadata.get("section") or "").split())
    title = " ".join(str(metadata.get("title") or "").split())
    if not section:
        return 0.0
    lowered = section.lower()
    if "parameter" in lowered or "additional resource" in lowered:
        return 0.0
    parts = [part.strip() for part in re.split(r"\s*(?:>|;)\s*", section) if part.strip()]
    if any(part.lower() == "description" for part in parts):
        return DEFINITION_BONUS
    if title and section == title and _body_chars(metadata) >= INTRO_MIN_BODY_CHARS:
        return DEFINITION_BONUS
    return 0.0


def chunk_body(content: str) -> str:
    text = content or ""
    head, separator, rest = text.partition("\n\n")
    if separator and "Path:" in head:
        return rest.strip()
    return text.strip()


def is_low_quality_chunk(content: str, metadata: dict | None) -> bool:
    """Drop heading-only and title-only snippets. Keep short sentences that state a fact."""
    metadata = metadata or {}
    if metadata.get("block_type") == "heading":
        return True
    body = chunk_body(content)
    if not body:
        return True
    norm = " ".join(body.split())
    title = " ".join(str(metadata.get("title") or "").split())
    section = " ".join(str(metadata.get("section") or "").split())
    if norm and norm in {title, section}:
        return True
    if len(norm) < 40 and not any(mark in norm for mark in ".:>"):
        return True
    return False


def page_key(metadata: dict | None) -> str:
    metadata = metadata or {}
    return str(metadata.get("source_path") or metadata.get("source_file") or "")


def _name_forms(term: str) -> set[str]:
    folded = term.lower()
    forms = {folded}
    if len(folded) > 4 and folded.endswith("s") and not folded.endswith("ss"):
        forms.add(folded[:-1])
    elif folded[-1:].isalpha():
        forms.add(folded + "s")
    return forms


def keyword_filters(terms: list[str], query: str) -> list[dict]:
    """Substring filters that pull the named Unity page into the candidate pool."""
    filters: list[dict] = []
    if not terms:
        return filters

    def variants(term: str) -> list[str]:
        options = [term]
        if not term.isupper():
            options.append(term[:1].upper() + term[1:])
            options.append(term.lower())
        return list(dict.fromkeys(options))[:2]

    primary = variants(terms[0])
    filters.append({"$contains": primary[0]})
    if len(terms) >= 2:
        filters.append({
            "$and": [
                {"$contains": primary[0]},
                {"$contains": variants(terms[1])[0]},
            ]
        })
    return filters


def _title_term(terms: list[str]) -> str:
    """Prefer a distinctive word over a short token like 2D."""
    for term in terms:
        if len(term) >= 5 and not term.isdigit():
            return term
    return terms[0]


def title_names(term: str) -> list[str]:
    """Titles Unity actually uses for a class, intro page, or how-to page."""
    plural = term if term.endswith("s") else f"{term}s"
    singular = term[:-1] if term.endswith("s") and not term.endswith("ss") and len(term) > 4 else term
    names = [
        term,
        plural,
        singular,
        f"Introduction to {plural}",
        f"Introduction to {singular}",
        f"The {singular} class",
        f"Creating {plural}",
        f"Creating {plural.lower()}",
        f"Create {plural.lower()}",
        f"Create {plural}",
    ]
    if term[:1].islower():
        titled = term[:1].upper() + term[1:]
        names.extend([
            titled,
            f"Introduction to {titled}",
            f"Creating {titled.lower()}" if titled.endswith("s") else f"Creating {titled.lower()}s",
        ])
    return list(dict.fromkeys(name for name in names if name))[:10]


def title_filters(terms: list[str]) -> list[dict]:
    """Exact title matches. Metadata $contains is not reliable in this index."""
    if not terms:
        return []
    filters = []
    for name in title_names(_title_term(terms))[:4]:
        filters.append({"title": name})
    return filters


def top_page_keys(
    candidates: list[dict],
    terms: list[str],
    kind_preference: str | None,
    score_threshold: float,
    limit: int = 6,
    kind_weight: float = KIND_BONUS,
    query_tokens: list[str] | None = None,
) -> list[str]:
    best_score: dict[str, float] = {}
    best_bonus: dict[str, float] = {}
    best_kind: dict[str, str] = {}
    for doc in candidates:
        similarity = float(doc.get("similarity_score") or 0.0)
        if similarity < score_threshold:
            continue
        metadata = doc.get("metadata") or {}
        key = page_key(metadata)
        if not key:
            continue
        bonus = lexical_bonus(terms, metadata, kind_preference, kind_weight, query_tokens)
        rank_score = similarity + bonus
        if key not in best_score or rank_score > best_score[key]:
            best_score[key] = rank_score
            best_bonus[key] = bonus
            best_kind[key] = str(metadata.get("docs_kind") or "")
    if not best_score:
        return []

    ordered = sorted(best_score, key=best_score.get, reverse=True)
    if kind_preference:
        preferred = [key for key in ordered if best_kind.get(key) == kind_preference]
        if preferred:
            ordered = preferred

    selected = [ordered[0]]
    seen_kinds = {best_kind.get(ordered[0])}
    for key in ordered[1:]:
        kind = best_kind.get(key)
        if kind in seen_kinds:
            continue
        if best_bonus.get(key, 0.0) < 0.1 and best_score[key] < best_score[ordered[0]] - 0.05:
            continue
        selected.append(key)
        seen_kinds.add(kind)
        if len(selected) >= limit:
            return selected

    cutoff = best_score[selected[0]] - PAGE_SCORE_MARGIN
    for key in ordered:
        if key in selected or best_score[key] < cutoff:
            continue
        selected.append(key)
        if len(selected) >= limit:
            break
    return selected


def assemble_results(
    candidates: list[dict],
    page_chunks: dict[str, list[dict]],
    terms: list[str],
    *,
    top_k: int,
    score_threshold: float,
    kind_preference: str | None,
    kind_weight: float = KIND_BONUS,
    query_tokens: list[str] | None = None,
) -> list[dict]:
    """Keep substantive chunks from the best-matching pages, in rank order."""
    pages = top_page_keys(
        candidates,
        terms,
        kind_preference,
        score_threshold,
        kind_weight=kind_weight,
        query_tokens=query_tokens,
    )
    if not pages:
        return []

    known_similarity: dict[Any, float] = {}
    page_similarity = {key: 0.0 for key in pages}
    for doc in candidates:
        similarity = float(doc.get("similarity_score") or 0.0)
        doc_id = doc.get("id")
        if doc_id is not None:
            known_similarity[doc_id] = max(similarity, known_similarity.get(doc_id, 0.0))
        key = page_key(doc.get("metadata"))
        if key in page_similarity and similarity >= score_threshold:
            page_similarity[key] = max(page_similarity[key], similarity)

    pooled: dict[str, list[dict]] = {key: [] for key in pages}
    seen: set[Any] = set()

    def add(key: str, doc: dict) -> None:
        if is_low_quality_chunk(doc.get("content") or "", doc.get("metadata")):
            return
        doc_id = doc.get("id")
        if doc_id in seen:
            return
        if doc_id in known_similarity:
            similarity = known_similarity[doc_id]
        elif doc.get("similarity_known"):
            similarity = float(doc.get("similarity_score") or 0.0)
        else:
            similarity = page_similarity.get(key, 0.0)
        if similarity < score_threshold and not doc.get("similarity_known"):
            similarity = page_similarity.get(key, similarity)
        if similarity < score_threshold:
            return
        bonus = lexical_bonus(
            terms, doc.get("metadata"), kind_preference, kind_weight, query_tokens
        )
        overlap = content_overlap_bonus(terms, doc.get("content") or "")
        scored = dict(doc)
        scored["similarity_score"] = similarity
        scored["rank_score"] = (
            similarity + bonus + overlap + definition_bonus(doc.get("metadata"))
        )
        pooled[key].append(scored)
        if doc_id is not None:
            seen.add(doc_id)

    for key in pages:
        loaded = page_chunks.get(key) or []
        source_docs = loaded or [
            doc for doc in candidates if page_key(doc.get("metadata")) == key
        ]
        for doc in source_docs:
            add(key, doc)

    for key in pages:
        pooled[key].sort(key=lambda doc: doc["rank_score"], reverse=True)

    selected: list[dict] = []
    selected_ids: set[Any] = set()
    primary_key = pages[0]
    best_similarity = {
        key: max(doc["similarity_score"] for doc in pooled[key])
        for key in pages
        if pooled[key]
    }
    reference = max(best_similarity.values(), default=0.0)
    # A page earns a slot through its best chunk, so a short page title cannot hide a strong chunk.
    others = [
        key
        for key in pages[1:]
        if pooled[key] and best_similarity[key] >= reference - OTHER_PAGE_SIM_GAP
    ]
    others.sort(key=lambda key: best_similarity[key], reverse=True)
    primary_kind = (pooled[primary_key][0]["metadata"] or {}).get("docs_kind") if pooled[primary_key] else None
    for index, key in enumerate(others):
        if (pooled[key][0]["metadata"] or {}).get("docs_kind") != primary_kind:
            others.insert(0, others.pop(index))
            break
    others = others[: max(0, top_k - MIN_PRIMARY_SLOTS)]
    primary_slots = max(1, top_k - len(others))
    for doc in pooled.get(primary_key, [])[:primary_slots]:
        selected.append(doc)
        selected_ids.add(doc.get("id"))
    for key in others:
        if len(selected) >= top_k:
            break
        best = max(pooled[key], key=lambda doc: (doc["similarity_score"], doc["rank_score"]))
        if best.get("id") in selected_ids:
            continue
        selected.append(best)
        selected_ids.add(best.get("id"))

    if len(selected) < top_k:
        remainder = [doc for key in pages for doc in pooled[key]]
        remainder.sort(key=lambda doc: doc["rank_score"], reverse=True)
        for doc in remainder:
            if doc.get("id") in selected_ids:
                continue
            selected.append(doc)
            selected_ids.add(doc.get("id"))
            if len(selected) >= top_k:
                break

    selected = selected[:top_k]
    for index, doc in enumerate(selected, start=1):
        doc["rank"] = index
    return selected


class RAGRetriever:
    """Handles query-based retrieval from the vector store."""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        abstain_below: float = 0.0,
    ) -> list[dict[str, Any]]:
        print(f"Retrieving documents for query: '{query}'")
        print(f"Top K: {top_k}, Score threshold: {score_threshold}")

        count = self.vector_store.collection.count()
        if count <= 0 or top_k <= 0:
            print("No documents found")
            return []

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        terms = salient_terms(query)
        kind = docs_kind_preference(query)
        kind_weight = EXPLICIT_KIND_BONUS if explicit_corpus_request(query) else KIND_BONUS
        candidates = self._collect_candidates(query_embedding, query, terms, kind, count)
        if not candidates:
            print("No documents found")
            return []
        best_candidate = max(float(doc.get("similarity_score") or 0.0) for doc in candidates)
        if best_candidate < abstain_below:
            print(
                f"No documents found (best similarity {best_candidate:.3f} "
                f"is below {abstain_below})"
            )
            return []

        query_tokens = title_query_tokens(query)
        pages = top_page_keys(
            candidates,
            terms,
            kind,
            score_threshold,
            kind_weight=kind_weight,
            query_tokens=query_tokens,
        )
        page_chunks = {key: self._load_page(key, query_embedding) for key in pages}
        retrieved = assemble_results(
            candidates,
            page_chunks,
            terms,
            top_k=top_k,
            score_threshold=score_threshold,
            kind_preference=kind,
            kind_weight=kind_weight,
            query_tokens=query_tokens,
        )
        if retrieved:
            print(
                f"Retrieved {len(retrieved)} documents from "
                + ", ".join(pages)
            )
        else:
            print("No documents found")
        return retrieved

    def _collect_candidates(self, query_embedding, query: str, terms, kind, count) -> list[dict]:
        found: list[dict] = []
        found.extend(self._query(query_embedding, min(SEMANTIC_K, count)))
        for doc_filter in keyword_filters(terms, query):
            found.extend(
                self._query(
                    query_embedding,
                    min(KEYWORD_K, count),
                    where_document=doc_filter,
                )
            )
        # Equality filters work for short titles such as "GameObject" or "Transform".
        for title_filter in title_filters(terms)[:2]:
            found.extend(
                self._query(
                    query_embedding,
                    min(TITLE_K, count),
                    where=title_filter,
                )
            )
        found.extend(self._lookup_titles(query_embedding, terms))
        return _dedupe(found)

    def _lookup_titles(self, query_embedding, terms: list[str]) -> list[dict]:
        """Fetch pages by the titles Unity gives intro and how-to articles.

        query(where=...) returns nothing for many of those titles, while get() finds them.
        """
        names: list[str] = []
        for term in terms[:2]:
            names.extend(title_names(term))
        rows: list[dict] = []
        seen_titles: set[str] = set()
        for name in list(dict.fromkeys(names))[:12]:
            if name in seen_titles:
                continue
            seen_titles.add(name)
            try:
                result = self.vector_store.collection.get(
                    where={"title": name},
                    limit=4,
                    include=["documents", "metadatas"],
                )
            except Exception as exc:
                print(f"Title lookup skipped for {name}: {exc}")
                continue
            rows.extend(_rows_from_get(result))
        if not rows:
            return []

        vectors = self.embedding_manager.generate_embeddings(
            [row["content"] for row in rows]
        )
        query_vector = np.asarray(query_embedding, dtype=float)
        query_norm = np.linalg.norm(query_vector) or 1.0
        query_vector = query_vector / query_norm
        for row, vector in zip(rows, vectors):
            document_vector = np.asarray(vector, dtype=float)
            document_norm = np.linalg.norm(document_vector) or 1.0
            row["similarity_score"] = float(np.dot(query_vector, document_vector / document_norm))
        return rows

    def _query(
        self,
        query_embedding,
        n_results: int,
        where: dict | None = None,
        where_document: dict | None = None,
    ) -> list[dict]:
        if n_results <= 0:
            return []
        kwargs = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            kwargs["where"] = where
        if where_document is not None:
            kwargs["where_document"] = where_document
        try:
            results = self.vector_store.collection.query(**kwargs)
        except Exception as exc:
            print(f"Retrieval query skipped: {exc}")
            return []
        return _rows_from_query(results)

    def _load_page(self, source_path: str, query_embedding=None) -> list[dict]:
        try:
            result = self.vector_store.collection.get(
                where={"source_path": source_path},
                include=["documents", "metadatas", "embeddings"],
            )
        except Exception as exc:
            print(f"Page load failed for {source_path}: {exc}")
            return []
        rows = _rows_from_get(result)
        embeddings = result.get("embeddings")
        if query_embedding is None or embeddings is None or len(embeddings) != len(rows):
            return rows
        query_vector = np.asarray(query_embedding, dtype=float)
        query_vector = query_vector / (np.linalg.norm(query_vector) or 1.0)
        for row, vector in zip(rows, embeddings):
            chunk_vector = np.asarray(vector, dtype=float)
            chunk_vector = chunk_vector / (np.linalg.norm(chunk_vector) or 1.0)
            row["similarity_score"] = float(np.dot(query_vector, chunk_vector))
            row["similarity_known"] = True
        return rows


def _dedupe(docs: list[dict]) -> list[dict]:
    best: dict[Any, dict] = {}
    for doc in docs:
        doc_id = doc.get("id")
        current = best.get(doc_id)
        if current is None or doc.get("similarity_score", 0) > current.get("similarity_score", 0):
            best[doc_id] = doc
    return list(best.values())


def _rows_from_query(results) -> list[dict]:
    if not results or not results.get("documents") or not results["documents"][0]:
        return []
    rows = []
    for doc_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        rows.append({
            "id": doc_id,
            "content": document,
            "metadata": metadata or {},
            "similarity_score": 1 - float(distance),
            "distance": float(distance),
        })
    return rows


def _rows_from_get(result) -> list[dict]:
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    return [
        {
            "id": doc_id,
            "content": document,
            "metadata": metadata or {},
            "similarity_score": 0.0,
            "distance": None,
        }
        for doc_id, document, metadata in zip(ids, documents, metadatas)
    ]
