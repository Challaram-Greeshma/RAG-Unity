import json
import time
from datetime import datetime, timezone
from pathlib import Path

from rag.config import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    GOLD_PATH,
    JUDGE_COMPLETENESS_MIN,
    JUDGE_FAITHFULNESS_MIN,
    LLM_MODEL,
    PROJECT_ROOT,
)
from rag.judge import RAGJudge
from rag.pipeline import RAGPipeline

NO_CONTEXT_ANSWER = "No relevant context found."
RESULTS_PATH = PROJECT_ROOT / "evals" / "RESULTS.md"

# Recorded run in evals/RESULTS.md before the retrieval and grounding changes.
BASELINE = {
    "label": "2026-10-21 18:47 UTC",
    "total": 40,
    "passed": 4,
    "retrieval_hits": 17,
    "rag_wins": 6,
    "direct_wins": 30,
    "ties": 4,
    "mean_faithfulness": 4.72,
    "mean_completeness": 1.18,
    "mean_citation_quality": 4.62,
}


def load_gold(path: str | Path | None = None) -> list[dict]:
    gold_path = Path(path) if path is not None else GOLD_PATH
    payload = json.loads(gold_path.read_text(encoding="utf-8"))
    cases = payload.get("cases", payload)
    if not isinstance(cases, list):
        raise ValueError(f"Gold file must contain a list of cases: {gold_path}")
    return cases


def retrieval_hit(result: dict, case: dict) -> bool:
    sources = result.get("sources") or []
    expected_paths = [path.replace("\\", "/") for path in case.get("expected_source_paths") or []]
    expected_files = case.get("expected_sources") or []
    retrieved_paths = {
        str(source.get("source_path") or "").replace("\\", "/") for source in sources
    }
    retrieved_files = {
        source.get("source_file") or source.get("source") for source in sources
    }
    if expected_paths:
        return bool(set(expected_paths) & retrieved_paths)
    if expected_files:
        return bool(set(expected_files) & retrieved_files)
    return False


def judge_item_pass(grade: dict) -> bool:
    return (
        grade.get("verdict") == "pass"
        and int(grade.get("faithfulness") or 0) >= JUDGE_FAITHFULNESS_MIN
        and int(grade.get("completeness") or 0) >= JUDGE_COMPLETENESS_MIN
    )


def _compact_sources(sources: list) -> list[dict]:
    compact = []
    for source in sources:
        compact.append({
            "id": source.get("id"),
            "source_file": source.get("source_file") or source.get("source"),
            "source_path": source.get("source_path"),
            "title": source.get("title"),
            "url": source.get("url"),
        })
    return compact


def run_eval(
    pipeline: RAGPipeline,
    cases: list[dict],
    judge: RAGJudge,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    pause_seconds: float = 0.0,
) -> dict:
    """RAG answer vs a direct LLM answer. The judge never retrieves."""
    items = []
    for index, case in enumerate(cases):
        if pause_seconds and index:
            time.sleep(pause_seconds)
        direct_answer = judge.answer_directly(case["question"])
        result = pipeline.query(
            case["question"],
            top_k=top_k,
            min_score=min_score,
            return_context=True,
        )
        context = result.get("context", "")
        sources = result.get("sources") or []
        abstain = bool(case.get("should_abstain"))
        hit = retrieval_hit(result, case)
        no_context = not context or result.get("answer") == NO_CONTEXT_ANSWER
        compact_sources = _compact_sources(sources)

        row = {
            "id": case.get("id"),
            "question": case["question"],
            "retrieval_hit": hit,
            "answer": result.get("answer", ""),
            "direct_answer": direct_answer,
            "sources": compact_sources,
            "grade": None,
            "pass": False,
        }

        if abstain:
            row["pass"] = no_context or not sources
            row["grade"] = {
                "verdict": "pass" if row["pass"] else "fail",
                "winner": "rag" if row["pass"] else "direct",
                "rationale": "Abstain case: RAG should return no Unity context; direct LLM is ungrounded.",
                "faithfulness": 5 if row["pass"] else 1,
                "completeness": 5 if row["pass"] else 1,
                "citation_quality": 5 if row["pass"] else 1,
                "missing_facts": [],
                "unsupported_claims": [],
                "invalid_citations": [],
                "direct_issues": [],
            }
            items.append(row)
            continue

        if no_context:
            row["pass"] = False
            row["grade"] = {
                "verdict": "fail",
                "winner": "direct",
                "rationale": "No retrieved context for a question that should be answerable.",
                "faithfulness": 0,
                "completeness": 0,
                "citation_quality": 0,
                "missing_facts": list(case.get("must_include") or []),
                "unsupported_claims": [],
                "invalid_citations": [],
                "direct_issues": [],
            }
            items.append(row)
            continue

        grade = judge.grade(
            question=case["question"],
            answer=result.get("answer", ""),
            direct_answer=direct_answer,
            context=context,
            sources=compact_sources,
            must_include=case.get("must_include") or [],
        )
        row["grade"] = grade
        row["pass"] = hit and judge_item_pass(grade)
        items.append(row)

    judged = [item["grade"] for item in items if item.get("grade")]
    scored = [g for g in judged if g.get("verdict") != "error"]
    winners = [g.get("winner") for g in scored]
    summary = {
        "total": len(items),
        "passed": sum(1 for item in items if item["pass"]),
        "retrieval_hits": sum(1 for item in items if item["retrieval_hit"]),
        "rag_wins": winners.count("rag"),
        "direct_wins": winners.count("direct"),
        "ties": winners.count("tie"),
        "items": items,
        "model": getattr(judge, "model_name", None) or LLM_MODEL,
    }
    if scored:
        summary["mean_faithfulness"] = sum(g["faithfulness"] for g in scored) / len(scored)
        summary["mean_completeness"] = sum(g["completeness"] for g in scored) / len(scored)
        summary["mean_citation_quality"] = sum(g["citation_quality"] for g in scored) / len(scored)
    else:
        summary["mean_faithfulness"] = 0.0
        summary["mean_completeness"] = 0.0
        summary["mean_citation_quality"] = 0.0
    summary["pass_rate"] = summary["passed"] / summary["total"] if summary["total"] else 0.0
    return summary


def print_report(summary: dict) -> None:
    print("=== RAG eval ===")
    print(
        f"Passed {summary['passed']}/{summary['total']} "
        f"({summary['pass_rate']:.0%}) | retrieval hits {summary['retrieval_hits']}"
    )
    print(
        f"Winner counts — RAG {summary.get('rag_wins', 0)}, "
        f"direct {summary.get('direct_wins', 0)}, "
        f"tie {summary.get('ties', 0)}"
    )
    print(
        f"Means — faithfulness {summary['mean_faithfulness']:.2f}, "
        f"completeness {summary['mean_completeness']:.2f}, "
        f"citations {summary['mean_citation_quality']:.2f}"
    )
    for item in summary["items"]:
        grade = item.get("grade") or {}
        status = "PASS" if item["pass"] else "FAIL"
        print(
            f"[{status}] {item['id']}: retrieval={'hit' if item['retrieval_hit'] else 'miss'} "
            f"winner={grade.get('winner', '-')} "
            f"F{grade.get('faithfulness', '-')} C{grade.get('completeness', '-')}"
        )
        if grade.get("rationale"):
            print(f"    {grade['rationale']}")


def _delta(current: float, baseline: float, digits: int = 0) -> str:
    diff = current - baseline
    if digits:
        text = f"{diff:.{digits}f}"
    elif diff == int(diff):
        text = str(int(diff))
    else:
        text = f"{diff:.2f}"
    if diff > 0:
        return f"+{text}"
    return text


def _baseline_lines(summary: dict) -> list[str]:
    total = summary["total"] or BASELINE["total"]
    rows = [
        ("RAG judge pass", f"{BASELINE['passed']}/{BASELINE['total']}", f"{summary['passed']}/{total}", _delta(summary["passed"], BASELINE["passed"])),
        ("Expected-file retrieval", f"{BASELINE['retrieval_hits']}/{BASELINE['total']}", f"{summary['retrieval_hits']}/{total}", _delta(summary["retrieval_hits"], BASELINE["retrieval_hits"])),
        ("Direct Gemini wins", str(BASELINE["direct_wins"]), str(summary.get("direct_wins", 0)), _delta(summary.get("direct_wins", 0), BASELINE["direct_wins"])),
        ("RAG wins", str(BASELINE["rag_wins"]), str(summary.get("rag_wins", 0)), _delta(summary.get("rag_wins", 0), BASELINE["rag_wins"])),
        ("Faithfulness", f"{BASELINE['mean_faithfulness']:.2f}", f"{summary['mean_faithfulness']:.2f}", _delta(summary["mean_faithfulness"], BASELINE["mean_faithfulness"], 2)),
        ("Completeness", f"{BASELINE['mean_completeness']:.2f}", f"{summary['mean_completeness']:.2f}", _delta(summary["mean_completeness"], BASELINE["mean_completeness"], 2)),
        ("Citations", f"{BASELINE['mean_citation_quality']:.2f}", f"{summary['mean_citation_quality']:.2f}", _delta(summary["mean_citation_quality"], BASELINE["mean_citation_quality"], 2)),
    ]
    lines = [
        f"## Comparison to baseline ({BASELINE['label']})",
        "",
        "Same 40 gold questions and the same pass rule: retrieval hit, judge verdict pass, faithfulness >= 4, completeness >= 4.",
        "",
        "| Metric | Baseline | Current | Change |",
        "| --- | --- | --- | --- |",
    ]
    for metric, baseline, current, change in rows:
        lines.append(f"| {metric} | {baseline} | {current} | {change} |")
    return lines


def _md_cell(text: str, limit: int = 280) -> str:
    value = " ".join((text or "").split())
    if len(value) > limit:
        value = value[: limit - 1] + "…"
    return value.replace("|", "\\|")


def write_results_markdown(
    summary: dict,
    path: str | Path | None = None,
    *,
    unit_test_output: str = "",
) -> Path:
    out = Path(path) if path is not None else RESULTS_PATH
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# LLM-as-judge eval: RAG vs direct Gemini",
        "",
        f"Generated: {generated}  ",
        f"Judge/direct model: `{summary.get('model', LLM_MODEL)}`",
        "",
        "## Method",
        "",
        "The judge **does not** use the RAG pipeline to answer. For each gold question:",
        "",
        "1. **Direct LLM** — `RAGJudge.answer_directly()` sends the question to Gemini with no documents and no retriever.",
        "2. **RAG pipeline** — `RAGPipeline.query(return_context=True)` retrieves Unity chunks and generates a grounded answer.",
        "3. **Judge** — a second direct Gemini call receives both answers plus the **exact** RAG context. It never retrieves.",
        "",
        "```mermaid",
        "flowchart LR",
        "  q[Gold question]",
        "  q --> direct[Direct Gemini API]",
        "  q --> rag[RAG pipeline]",
        "  direct --> judge[Judge Gemini API]",
        "  rag --> judge",
        "  judge --> report[Scores and winner]",
        "```",
        "",
        "## Unit tests",
        "",
        "Offline `tests/test_judge.py` (mocked LLM, no API):",
        "",
        "```",
        (unit_test_output or "(not recorded)").strip(),
        "```",
        "",
        "## Live comparison",
        "",
        f"- Gold cases: **{summary['total']}**",
        f"- RAG judge pass: **{summary['passed']}/{summary['total']}** ({summary['pass_rate']:.0%})",
        f"- Retrieval hits: **{summary['retrieval_hits']}**",
        f"- Judge winner: RAG **{summary.get('rag_wins', 0)}**, direct **{summary.get('direct_wins', 0)}**, tie **{summary.get('ties', 0)}**",
        f"- Mean RAG faithfulness / completeness / citations: "
        f"**{summary['mean_faithfulness']:.2f}** / "
        f"**{summary['mean_completeness']:.2f}** / "
        f"**{summary['mean_citation_quality']:.2f}**",
        "",
        *_baseline_lines(summary),
        "",
        "| ID | Retrieval | RAG pass | Winner | RAG answer | Direct LLM answer | Rationale |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in summary["items"]:
        grade = item.get("grade") or {}
        lines.append(
            "| {id} | {hit} | {passed} | {winner} | {rag} | {direct} | {why} |".format(
                id=item.get("id", ""),
                hit="hit" if item.get("retrieval_hit") else "miss",
                passed="yes" if item.get("pass") else "no",
                winner=grade.get("winner", "-"),
                rag=_md_cell(item.get("answer", "")),
                direct=_md_cell(item.get("direct_answer", "")),
                why=_md_cell(grade.get("rationale", ""), 180),
            )
        )
    lines.extend([
        "",
        "## How to reproduce",
        "",
        "```powershell",
        "uv run pytest tests/test_judge.py -q",
        "uv run rag eval",
        "```",
        "",
        "Gold questions live in [`gold.json`](gold.json). The vector store is local and gitignored; rebuild with `uv run rag ingest`.",
        "",
    ])
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
