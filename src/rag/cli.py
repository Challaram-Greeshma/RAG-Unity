import argparse
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from rag.config import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    GOLD_PATH,
    LLM_MODEL,
    PROJECT_ROOT,
    default_ingest_dir,
)
from rag.eval import load_gold, print_report, run_eval, write_results_markdown
from rag.judge import RAGJudge
from rag.pipeline import build_pipeline, ingest


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    parser = argparse.ArgumentParser(description="Unity docs RAG pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Load HTML into the vector store")
    ingest_parser.add_argument(
        "--data",
        default=str(default_ingest_dir()),
        help="Directory of HTML files (defaults to Documentation/en when present)",
    )
    ingest_parser.add_argument(
        "--scope",
        choices=["all", "manual", "script"],
        default="all",
        help="Index Manual, Scripting API, or both",
    )

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the vector store")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ask_parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)

    eval_parser = subparsers.add_parser("eval", help="LLM-as-judge eval against gold.json")
    eval_parser.add_argument("--gold", default=str(GOLD_PATH), help="Path to gold JSON")
    eval_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    eval_parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    eval_parser.add_argument(
        "--pause",
        type=float,
        default=1.0,
        help="Seconds to wait between gold questions to reduce Gemini 429s",
    )

    args = parser.parse_args()

    if args.command == "ingest":
        ingest(args.data, scope=args.scope)
        return

    if args.command == "eval":
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise ValueError(
                "GOOGLE_API_KEY or GEMINI_API_KEY is not set. "
                "Add it to a .env file in the project root."
            )
        pipeline = build_pipeline()
        judge = RAGJudge(ChatGoogleGenerativeAI(model=LLM_MODEL), model_name=LLM_MODEL)
        summary = run_eval(
            pipeline,
            load_gold(args.gold),
            judge,
            top_k=args.top_k,
            min_score=args.min_score,
            pause_seconds=args.pause,
        )
        print_report(summary)
        results_path = write_results_markdown(summary)
        print(f"Wrote {results_path}")
        return

    pipeline = build_pipeline()
    pipeline.query(args.question, top_k=args.top_k, min_score=args.min_score)
