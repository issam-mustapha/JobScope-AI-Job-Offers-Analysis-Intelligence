
"""
Compact context builder for JobScope AI GraphRAG.

Transforms raw GraphRAG results into concise natural-language evidence
that can be passed directly to an LLM.
"""

from __future__ import annotations

import re
from typing import Any


class GraphRAGContextBuilder:

    def __init__(
        self,
        retriever: Any,
        top_k_chunks: int = 2,
        include_market_flags: bool = False,
    ):
        if top_k_chunks < 1:
            raise ValueError("top_k_chunks must be >= 1.")

        self.retriever = retriever
        self.top_k_chunks = top_k_chunks
        self.include_market_flags = include_market_flags

    # ---------------------------------------------------------
    # Text utilities
    # ---------------------------------------------------------

    @staticmethod
    def normalize(text: str) -> str:
        text = text.casefold()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def tokenize(cls, text: str) -> set[str]:
        return set(cls.normalize(text).split())

    @staticmethod
    def clean(value: Any) -> str:
        if value is None:
            return ""

        if isinstance(value, str):
            return value.strip()

        return str(value).strip()

    # ---------------------------------------------------------
    # Extract evidence chunks
    # ---------------------------------------------------------

    def extract_chunks(
        self,
        retrieval_result: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Extract one compact chunk per software skill.

        Keep only information useful for answering questions:
        software name, occupation, O*NET category and RDF parent.
        """

        chunks = []

        for occupation in retrieval_result.get("occupations", []):

            occupation_name = self.clean(
                occupation.get("occupation")
            )

            for skill in occupation.get("software_skills", []):

                software_name = self.clean(
                    skill.get("software_name")
                )

                if not software_name:
                    continue

                categories = [
                    self.clean(category)
                    for category in skill.get("element_names", [])
                    if self.clean(category)
                ]

                parent_competencies = []
                competency_labels = []

                for competency in skill.get("competencies", []):

                    label = self.clean(competency.get("label"))

                    if label and label not in competency_labels:
                        competency_labels.append(label)

                    for parent in competency.get("parents", []):

                        parent_label = self.clean(
                            parent.get("label")
                        )

                        if (
                            parent_label
                            and parent_label not in parent_competencies
                        ):
                            parent_competencies.append(parent_label)

                chunks.append({
                    "software": software_name,
                    "occupation": occupation_name,
                    "categories": categories,
                    "competencies": competency_labels,
                    "parents": parent_competencies,
                    "hot_technology": self.clean(
                        skill.get("hot_technology")
                    ),
                    "in_demand": self.clean(
                        skill.get("in_demand")
                    ),
                })

        # Direct RDF matches: useful for questions about a specific
        # software or competency rather than an occupation.
        for match in retrieval_result.get("direct_graph_matches", []):

            label = self.clean(match.get("label"))

            if not label:
                continue

            parents = []

            for parent in match.get("parents", []):
                parent_label = self.clean(parent.get("label"))

                if parent_label and parent_label not in parents:
                    parents.append(parent_label)

            chunks.append({
                "software": label,
                "occupation": "",
                "categories": [],
                "competencies": [label],
                "parents": parents,
                "hot_technology": "",
                "in_demand": "",
            })

        return chunks

    # ---------------------------------------------------------
    # Relevance ranking
    # ---------------------------------------------------------

    def calculate_relevance(
        self,
        query: str,
        chunk: dict[str, Any],
    ) -> float:
        """
        Rank chunks using lexical matching.

        This is a lightweight ranking heuristic, not semantic search.
        """

        query_normalized = self.normalize(query)
        query_tokens = self.tokenize(query)

        software = self.normalize(chunk["software"])
        occupation = self.normalize(chunk["occupation"])

        categories = self.normalize(
            " ".join(chunk["categories"])
        )

        parents = self.normalize(
            " ".join(chunk["parents"])
        )

        score = 0.0

        # Exact software mention.
        if software and software in query_normalized:
            score += 12.0

        # Exact occupation mention.
        if occupation and occupation in query_normalized:
            score += 10.0

        # Occupation token overlap.
        occupation_tokens = self.tokenize(occupation)

        if occupation_tokens:
            overlap = query_tokens.intersection(
                occupation_tokens
            )

            score += 5.0 * (
                len(overlap) / len(occupation_tokens)
            )

        # Category and parent competency relevance.
        for text, weight in [
            (categories, 1.5),
            (parents, 1.0),
        ]:

            tokens = self.tokenize(text)

            if tokens:
                overlap = query_tokens.intersection(tokens)

                score += weight * (
                    len(overlap) / len(tokens)
                )

        return score

    # ---------------------------------------------------------
    # Convert evidence into natural language
    # ---------------------------------------------------------

    def format_chunk(
        self,
        chunk: dict[str, Any],
    ) -> str:
        """Convert one evidence chunk into a natural sentence."""

        software = chunk["software"]
        occupation = chunk["occupation"]
        parents = chunk["parents"]
        categories = chunk["categories"]

        if parents:
            description = "; ".join(parents[:2])

            sentence = (
                f"{software} is a software tool associated with "
                f"the following competency: {description}"
            )

        elif categories:
            sentence = (
                f"{software} belongs to the "
                f"{', '.join(categories[:2])} category."
            )

        else:
            sentence = (
                f"{software} is identified as a software competency."
            )

        if occupation:
            sentence += (
                f" It is associated with the occupation "
                f"{occupation} in the O*NET dataset."
            )

        if self.include_market_flags:

            hot = chunk["hot_technology"].upper()
            demand = chunk["in_demand"].upper()

            if hot in {"Y", "N"}:
                sentence += (
                    " It is classified as "
                    + (
                        "a hot technology."
                        if hot == "Y"
                        else "not a hot technology."
                    )
                )

            if demand in {"Y", "N"}:
                sentence += (
                    " It is classified as "
                    + (
                        "in demand."
                        if demand == "Y"
                        else "not in demand."
                    )
                )

        return sentence

    # ---------------------------------------------------------
    # Main context generation
    # ---------------------------------------------------------

    def build_context(
        self,
        query: str,
        top_k_chunks: int | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve, filter, rank and format evidence.

        Default: 2 chunks.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        limit = (
            self.top_k_chunks
            if top_k_chunks is None
            else top_k_chunks
        )

        if limit < 1:
            raise ValueError("top_k_chunks must be >= 1.")

        # Retrieve occupation candidates.
        raw_result = self.retriever.retrieve(
            query=query,
            top_k=2,
        )

        chunks = self.extract_chunks(raw_result)

        # Search RDF directly as well. This is important when a question
        # names software instead of an occupation.
        graph_retriever = getattr(
            self.retriever,
            "graph_retriever",
            None,
        )

        if graph_retriever is not None:

            try:
                graph_result = graph_retriever.retrieve(
                    query=query,
                    top_k=limit,
                )

                direct_chunks = self.extract_chunks({
                    "occupations": [],
                    "direct_graph_matches": graph_result.get(
                        "matches", []
                    ),
                })

                chunks.extend(direct_chunks)

            except (AttributeError, KeyError, TypeError):
                pass

        # Deduplicate chunks.
        unique_chunks = {}

        for chunk in chunks:

            key = (
                self.normalize(chunk["software"]),
                self.normalize(chunk["occupation"]),
                self.normalize(" ".join(chunk["parents"])),
            )

            unique_chunks.setdefault(key, chunk)

        # Rank chunks.
        ranked_chunks = []

        for chunk in unique_chunks.values():

            score = self.calculate_relevance(
                query,
                chunk,
            )

            if score > 0:
                ranked_chunks.append((score, chunk))

        ranked_chunks.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        selected_chunks = [
            chunk
            for _, chunk in ranked_chunks[:limit]
        ]

        # Fallback if no lexical score is available.
        if not selected_chunks:
            selected_chunks = list(
                unique_chunks.values()
            )[:limit]

        # Generate natural-language context.
        context = "\n".join(
            f"- {self.format_chunk(chunk)}"
            for chunk in selected_chunks
        )

        if not context:
            context = (
                "No relevant software competency evidence was found."
            )

        return {
            "query": query,
            "chunks_count": len(selected_chunks),
            "chunks": selected_chunks,
            "context": context,
        }


# -------------------------------------------------------------
# Standalone test
# -------------------------------------------------------------

if __name__ == "__main__":

    from app.rag.graph_rag_retriever import GraphRAGRetriever

    retriever = GraphRAGRetriever()

    context_builder = GraphRAGContextBuilder(
        retriever=retriever,
        top_k_chunks=2,
    )

    while True:

        question = input(
            "\nEnter your question (or 'exit'): "
        ).strip()

        if question.lower() in {"exit", "quit"}:
            break

        result = context_builder.build_context(question)

        print("\n=== LLM CONTEXT ===")
        print(result["context"])

        print(
            f"\nChunks selected: {result['chunks_count']}"
        )
