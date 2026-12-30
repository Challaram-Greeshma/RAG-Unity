import json
from types import SimpleNamespace

from rag.eval import judge_item_pass, retrieval_hit, run_eval, write_results_markdown
from rag.judge import JUDGE_PROMPT, RAGJudge, as_text, parse_judge_json

PASS_JSON = {
    "faithfulness": 5,
    "completeness": 5,
    "citation_quality": 4,
    "verdict": "pass",
    "winner": "rag",
    "rationale": "RAG covers required facts from context.",
    "missing_facts": [],
    "unsupported_claims": [],
    "invalid_citations": [],
    "direct_issues": ["Direct answer omitted MonoBehaviour"],
}

FAIL_JSON = {
    "faithfulness": 5,
    "completeness": 2,
    "citation_quality": 4,
    "verdict": "fail",
    "winner": "direct",
    "rationale": "The RAG answer omits Default Behavior Mode.",
    "missing_facts": ["Default Behavior Mode"],
    "unsupported_claims": [],
    "invalid_citations": [],
    "direct_issues": [],
}


class FakeLLM:
    def __init__(self, payloads):
        if isinstance(payloads, str):
            payloads = [payloads]
        self.payloads = list(payloads)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        payload = self.payloads.pop(0) if self.payloads else ""
        return SimpleNamespace(content=payload)


class StubPipeline:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def query(self, question, top_k=5, min_score=0.2, return_context=False):
        self.calls.append({
            "question": question,
            "top_k": top_k,
            "min_score": min_score,
            "return_context": return_context,
        })
        output = dict(self.result)
        if not return_context:
            output.pop("context", None)
        return output


def test_as_text_joins_gemini_blocks():
    assert as_text([{"text": "Hello "}, {"text": "world"}]) == "Hello world"


def test_parse_judge_json_strips_fences():
    parsed = parse_judge_json("```json\n" + json.dumps(PASS_JSON) + "\n```")
    assert parsed["verdict"] == "pass"
    assert parsed["winner"] == "rag"


def test_answer_directly_does_not_mention_retrieval():
    llm = FakeLLM(["Scripts are C# components."])
    judge = RAGJudge(llm)
    answer = judge.answer_directly("What is a script?")
    prompt = llm.calls[0][0].content
    assert answer == "Scripts are C# components."
    assert "parametric knowledge" in prompt
    assert "RAGPipeline" not in prompt
    assert "vector store" not in prompt.lower()
    assert "chroma" not in prompt.lower()


def test_grade_returns_actionable_failure_fields():
    judge = RAGJudge(FakeLLM([json.dumps(FAIL_JSON)]))
    grade = judge.grade(
        question="How do I switch between 2D and 3D mode?",
        answer="Set the mode to 2D or 3D.",
        direct_answer="Use Project Settings.",
        context="[1] 2D and 3D mode settings\nSet Default Behavior Mode in Edit > Project Settings.",
        sources=[{"id": 1, "source_file": "2DAnd3DModeSettings.html"}],
        must_include=["Default Behavior Mode"],
    )
    assert grade["verdict"] == "fail"
    assert grade["winner"] == "direct"
    assert grade["missing_facts"] == ["Default Behavior Mode"]
    assert not judge_item_pass(grade)


def test_grade_error_on_non_json():
    judge = RAGJudge(FakeLLM(["not json"]))
    grade = judge.grade(
        question="q",
        answer="a",
        context="c",
        sources=[],
        must_include=[],
    )
    assert grade["verdict"] == "error"


def test_retrieval_hit_prefers_source_path_for_collisions():
    result = {
        "sources": [{
            "source_file": "MonoBehaviour.html",
            "source_path": "ScriptReference/MonoBehaviour.html",
        }]
    }
    assert retrieval_hit(result, {
        "expected_sources": ["MonoBehaviour.html"],
        "expected_source_paths": ["ScriptReference/MonoBehaviour.html"],
    })
    assert not retrieval_hit(result, {
        "expected_sources": ["MonoBehaviour.html"],
        "expected_source_paths": ["Manual/class-MonoBehaviour.html"],
    })


def test_run_eval_compares_direct_llm_to_rag_without_second_retrieval():
    llm = FakeLLM(["Direct: scripts are code.", json.dumps(PASS_JSON)])
    judge = RAGJudge(llm)
    context = "[1] Scripts attach to GameObjects and inherit from MonoBehaviour."
    pipeline = StubPipeline({
        "answer": "Scripts attach to GameObjects and inherit from MonoBehaviour [1].",
        "sources": [{
            "id": 1,
            "source_file": "2d-game-creation-wokflow.html",
            "source_path": "Manual/2d-game-creation-wokflow.html",
            "url": "https://docs.unity3d.com/example",
        }],
        "context": context,
    })
    cases = [{
        "id": "script-workflow",
        "question": "What is a script?",
        "expected_sources": ["2d-game-creation-wokflow.html"],
        "expected_source_paths": ["Manual/2d-game-creation-wokflow.html"],
        "must_include": ["GameObjects", "MonoBehaviour"],
        "should_abstain": False,
    }]

    summary = run_eval(pipeline, cases, judge)

    assert len(pipeline.calls) == 1
    assert pipeline.calls[0]["return_context"] is True
    assert summary["items"][0]["direct_answer"] == "Direct: scripts are code."
    direct_prompt = llm.calls[0][0].content
    judge_prompt = llm.calls[1][0].content
    assert "parametric knowledge" in direct_prompt
    assert "Answer A (RAG" in judge_prompt or "RAG pipeline" in judge_prompt
    assert "Direct: scripts are code." in judge_prompt
    assert context in judge_prompt
    assert summary["passed"] == 1
    assert summary["rag_wins"] == 1


def test_run_eval_abstain_still_calls_direct_llm_not_judge_json():
    llm = FakeLLM(["Chlorophyll absorbs sunlight."])
    judge = RAGJudge(llm)
    pipeline = StubPipeline({
        "answer": "No relevant context found.",
        "sources": [],
        "context": "",
    })
    cases = [{
        "id": "abstain-off-corpus",
        "question": "How does photosynthesis work in rainforest canopies?",
        "expected_sources": [],
        "expected_source_paths": [],
        "must_include": [],
        "should_abstain": True,
    }]

    summary = run_eval(pipeline, cases, judge)

    assert len(llm.calls) == 1
    assert "photosynthesis" in llm.calls[0][0].content.lower()
    assert summary["items"][0]["direct_answer"] == "Chlorophyll absorbs sunlight."
    assert summary["passed"] == 1


def test_results_markdown_compares_against_recorded_baseline(tmp_path):
    summary = {
        "total": 40,
        "passed": 10,
        "pass_rate": 0.25,
        "retrieval_hits": 25,
        "rag_wins": 8,
        "direct_wins": 20,
        "ties": 12,
        "mean_faithfulness": 4.8,
        "mean_completeness": 2.5,
        "mean_citation_quality": 4.5,
        "model": "gemini-3.5-flash-lite",
        "items": [],
    }

    path = write_results_markdown(summary, tmp_path / "RESULTS.md")
    text = path.read_text(encoding="utf-8")

    assert "Comparison to baseline" in text
    assert "4/40" in text
    assert "17/40" in text
    assert "10/40" in text
    assert "25/40" in text


def test_judge_prompt_asks_for_evidence_before_scores_and_has_no_preset_scores():
    template = JUDGE_PROMPT.template
    schema = template[template.index("JSON schema"):]
    assert schema.index('"missing_facts"') < schema.index('"completeness"')
    assert schema.index('"rationale"') < schema.index('"completeness"')
    assert '"completeness": 1' not in schema
    assert '"faithfulness": 1' not in schema
    assert "completeness: 5 when missing_facts is empty" in template
