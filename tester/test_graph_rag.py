
"""
Interactive tester for JobScope AI GraphRAG.

Pipeline:
    User question
        -> GraphRAGRetriever
        -> GraphRAGContextBuilder
        -> Compact LLM-ready context

Run from the project root:
    poetry run python tester/test_graph_rag.py
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

# Ensure project imports work.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_QUESTIONS = [
    "Which software skills are associated with Chief Executives?",
    "Which software skills are used by Software Developers?",
    "What software is associated with Database Administrators?",
    "Which competencies are related to Adobe Acrobat?",
]


def print_separator() -> None:
    print("\n" + "=" * 88)


def print_raw_result(result: Any) -> None:
    """Display raw retrieval data as JSON."""

    if hasattr(result, "model_dump"):
        result = result.model_dump()
    elif hasattr(result, "__dict__") and not isinstance(result, dict):
        result = vars(result)

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        default=str,
    ))


def run_query(
    context_builder: Any,
    retriever: Any,
    question: str,
    top_k: int,
    show_raw: bool = False,
) -> None:
    """Run GraphRAG retrieval and build a compact LLM context."""

    print_separator()
    print(f"QUESTION: {question}")
    print(f"MAX CONTEXT CHUNKS: {top_k}")
    print_separator()

    # Step 1: Build the compact context.
    result = context_builder.build_context(
        query=question,
        top_k_chunks=top_k,
    )

    # Step 2: Display the final context for the LLM.
    print("\n=== CONTEXT FOR LLM ===\n")
    print(result["context"])

    print("\n" + "-" * 88)
    print(f"Selected chunks: {result['chunks_count']}")

    # Step 3: Optionally display extracted chunks.
    print("\n=== EXTRACTED CHUNKS ===\n")
    print_raw_result(result["chunks"])

    # Step 4: Optionally inspect the original retrieval.
    if show_raw:
        print("\n=== RAW GRAPHRAG RETRIEVAL ===\n")

        raw_result = retriever.retrieve(
            query=question,
            top_k=2,
        )

        print_raw_result({
            key: value
            for key, value in raw_result.items()
            if key != "context"
        })


def main() -> int:

    print("=" * 88)
    print("JOB SCOPE AI — GRAPHRAG CONTEXT TESTER")
    print("=" * 88)

    print(f"Project root: {PROJECT_ROOT}")

    # ---------------------------------------------------------
    # Check required data files.
    # ---------------------------------------------------------

    mapping_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "onet_software_skills_graph.json"
    )

    rdf_path = (
        PROJECT_ROOT
        / "data"
        / "corpus_B"
        / "graph_data_software_skill"
        / "Software_Skills_Competencies.json"
    )

    required_files = [mapping_path, rdf_path]

    for path in required_files:

        if not path.exists():
            print(f"\n[ERROR] Required file not found: {path}")
            return 1

    # ---------------------------------------------------------
    # Import components.
    # ---------------------------------------------------------

    try:
        from app.rag.graph_rag_retriever import GraphRAGRetriever

        from app.rag.context_builder import GraphRAGContextBuilder

    except Exception as exc:

        print("\n[ERROR] Could not import GraphRAG components.")
        print(f"Details: {exc}")

        traceback.print_exc()
        return 1

    # ---------------------------------------------------------
    # Initialize GraphRAG.
    # ---------------------------------------------------------

    try:
        retriever = GraphRAGRetriever()

        context_builder = GraphRAGContextBuilder(
            retriever=retriever,
            top_k_chunks=2,
            include_market_flags=False,
        )

    except Exception:

        print("\n[ERROR] GraphRAG initialization failed.")

        traceback.print_exc()
        return 1

    print("\n[OK] GraphRAG retriever initialized.")
    print("[OK] Context builder initialized.")
    print("[INFO] Default context size: 2 chunks.")

    # ---------------------------------------------------------
    # Interactive interface.
    # ---------------------------------------------------------

    print("\nAvailable example questions:")

    for index, question in enumerate(
        DEFAULT_QUESTIONS,
        start=1,
    ):
        print(f"  {index}. {question}")

    while True:

        print_separator()

        question = input(
            "\nEnter your question "
            "(or type 'examples', 'exit'): "
        ).strip()

        if question.lower() in {"exit", "quit", "q"}:

            print("\nGraphRAG context testing finished.")
            return 0

        if question.lower() == "examples":

            for index, example in enumerate(
                DEFAULT_QUESTIONS,
                start=1,
            ):
                print(f"  {index}. {example}")

            continue

        if not question:

            print("[WARNING] Please enter a non-empty question.")
            continue

        # Number of chunks to send to the LLM.
        top_k_raw = input(
            "Number of context chunks [default: 2]: "
        ).strip()

        try:

            top_k = int(top_k_raw) if top_k_raw else 2

            if top_k < 1:
                raise ValueError

        except ValueError:

            print("[WARNING] Invalid value. Using 2 chunks.")
            top_k = 2

        # Optional raw retrieval inspection.
        raw_choice = input(
            "Display raw GraphRAG results? (y/N): "
        ).strip().lower()

        show_raw = raw_choice == "y"

        try:

            run_query(
                context_builder=context_builder,
                retriever=retriever,
                question=question,
                top_k=top_k,
                show_raw=show_raw,
            )

        except Exception:

            print("\n[ERROR] Context generation failed.")
            traceback.print_exc()


if __name__ == "__main__":
    raise SystemExit(main())
