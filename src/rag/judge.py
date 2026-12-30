import json
import re

from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate

from rag.llm_retry import invoke_llm

DIRECT_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""Answer the question using only your own parametric knowledge. Do not use tools, retrieval, or documents.

Question: {question}

Answer:""",
)

JUDGE_PROMPT = PromptTemplate(
    input_variables=[
        "question",
        "rag_answer",
        "direct_answer",
        "context",
        "sources",
        "must_include",
    ],
    template="""You are an independent evaluator. You do not retrieve documents. You only compare two already-generated answers.

Answer A (RAG) was produced by a retrieval pipeline. Answer B (direct) was produced by a plain LLM API call with no retrieved Unity docs.

Grade RAG against the supplied retrieved context only. Then compare RAG vs direct on the required facts.

Rules:
- Do not answer the user question yourself.
- Evaluate each required fact against the retrieved context and the RAG answer.
- If a required fact is in the context but missing from the RAG answer, lower completeness and list it in missing_facts.
- If the RAG answer states a fact the context does not support, lower faithfulness and list it in unsupported_claims.
- RAG citations must refer to the supplied sources ([n] ids, filenames, or URLs). List invented citations in invalid_citations.
- Set winner to "rag", "direct", or "tie" based on which answer better covers the required facts without inventing unsupported Unity details.
- Return ONLY JSON. No markdown fences, no extra text.

Required facts (concepts, not verbatim phrases):
{must_include}

Question:
{question}

Retrieved context used by RAG (exact generation context):
{context}

Supplied RAG sources:
{sources}

Answer A (RAG pipeline):
{rag_answer}

Answer B (direct LLM, no retrieval):
{direct_answer}

Work in this order. Fill the evidence fields first, then derive the scores from them.
1. missing_facts: required facts that Answer A does not state, in any wording. A fact counts as stated when Answer A expresses the concept, even with different words.
2. unsupported_claims and invalid_citations for Answer A.
3. rationale: one or two sentences that agree with the lists above.
4. Scores from the evidence:
   - completeness: 5 when missing_facts is empty. 4 when one required fact is only partly stated. 3 when one required fact is absent. 2 when most required facts are absent. 1 when Answer A gives no usable answer.
   - faithfulness: 5 when unsupported_claims is empty. Lower it by one point per unsupported claim.
   - citation_quality: 5 when every citation is valid and supports its sentence. Lower it for each invalid or unsupported citation.
5. verdict is "pass" when completeness >= 4 and faithfulness >= 4, otherwise "fail". winner is "rag", "direct", or "tie".

JSON schema (return keys in this order, scores are integers from 1 to 5):
{{
  "missing_facts": [],
  "unsupported_claims": [],
  "invalid_citations": [],
  "direct_issues": [],
  "rationale": "short reason",
  "completeness": "<1-5>",
  "faithfulness": "<1-5>",
  "citation_quality": "<1-5>",
  "verdict": "<pass or fail>",
  "winner": "<rag, direct or tie>"
}}
""",
)


def as_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(item["text"])
            elif hasattr(item, "text"):
                parts.append(item.text)
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def parse_judge_json(text: str) -> dict:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Judge response did not contain JSON")
    data = json.loads(raw[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("Judge JSON must be an object")
    return data


class RAGJudge:
    """Call the LLM directly (no retriever) and grade RAG vs that direct answer."""

    def __init__(self, llm, model_name: str | None = None):
        if llm is None:
            raise ValueError("RAGJudge requires an injected llm")
        self.llm = llm
        self.model_name = model_name

    def answer_directly(self, question: str) -> str:
        """Plain LLM completion. No vector store, no RAGPipeline."""
        prompt = DIRECT_PROMPT.format(question=question)
        try:
            response = invoke_llm(self.llm, [HumanMessage(content=prompt)])
            return as_text(getattr(response, "content", response)).strip()
        except Exception as exc:
            return f"Error generating direct answer: {exc}"

    def grade(
        self,
        *,
        question: str,
        answer: str,
        context: str,
        sources: list,
        must_include: list | None = None,
        direct_answer: str = "",
    ) -> dict:
        must_include = must_include or []
        prompt = JUDGE_PROMPT.format(
            question=question,
            rag_answer=answer,
            direct_answer=direct_answer or "(empty)",
            context=context or "(empty)",
            sources=json.dumps(sources, ensure_ascii=False, indent=2),
            must_include=json.dumps(must_include, ensure_ascii=False),
        )
        try:
            response = invoke_llm(self.llm, [HumanMessage(content=prompt)])
            parsed = parse_judge_json(as_text(getattr(response, "content", response)))
        except Exception as exc:
            return {
                "faithfulness": 0,
                "completeness": 0,
                "citation_quality": 0,
                "verdict": "error",
                "winner": "tie",
                "rationale": f"Judge parse/invoke failed: {exc}",
                "missing_facts": [],
                "unsupported_claims": [],
                "invalid_citations": [],
                "direct_issues": [],
            }

        winner = str(parsed.get("winner") or "tie").lower()
        if winner not in {"rag", "direct", "tie"}:
            winner = "tie"
        return {
            "faithfulness": int(parsed.get("faithfulness") or 0),
            "completeness": int(parsed.get("completeness") or 0),
            "citation_quality": int(parsed.get("citation_quality") or 0),
            "verdict": str(parsed.get("verdict") or "fail").lower(),
            "winner": winner,
            "rationale": str(parsed.get("rationale") or ""),
            "missing_facts": list(parsed.get("missing_facts") or []),
            "unsupported_claims": list(parsed.get("unsupported_claims") or []),
            "invalid_citations": list(parsed.get("invalid_citations") or []),
            "direct_issues": list(parsed.get("direct_issues") or []),
        }
