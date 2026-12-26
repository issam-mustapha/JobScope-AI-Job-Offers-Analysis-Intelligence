
"""
Hybrid Semantic RAG + GraphRAG pipeline for JobScope AI.

Semantic retrieval:
    OpenAI embeddings + Qdrant

Graph retrieval:
    O*NET occupation/software mapping + RDF competency graph

Generation:
    OpenAI Responses API

The returned dictionary is JSON-serializable and contains:
    - answer
    - semantic retrieval results
    - graph retrieval results
    - graph nodes and edges
    - contexts sent to the LLM
    - retrieval metadata and warnings
"""

from __future__ import annotations

import os
import re
import logging

from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models

from app.rag.graph_rag_retriever import GraphRAGRetriever


# ============================================================
# Configuration
# ============================================================

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env", override=True)

OPENAI_EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small",
)

OPENAI_CHAT_MODEL = os.getenv(
    "OPENAI_CHAT_MODEL",
    "gpt-5-nano",
)

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333",
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "onet_software_skills",
)

DEFAULT_TOP_K = 4
MAX_TOP_K = 4

openai_client = OpenAI()

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    timeout=30,
    check_compatibility=False,
)

# Initialize GraphRAG once, not for every user request.
graph_retriever = GraphRAGRetriever()


# ============================================================
# Utilities
# ============================================================

def clean(value: Any) -> str:
    """Convert values to clean strings."""

    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    return str(value).strip()


def unique_strings(values: list[str]) -> list[str]:
    """Remove duplicate strings while preserving order."""

    result = []
    seen = set()

    for value in values:
        value = clean(value)

        if not value:
            continue

        key = value.casefold()

        if key not in seen:
            seen.add(key)
            result.append(value)

    return result


def normalize_id(value: str) -> str:
    """Create a stable identifier for graph visualization."""

    value = clean(value).casefold()
    value = re.sub(r"[^a-z0-9]+", "_", value)

    return value.strip("_")


# ============================================================
# 1. Semantic RAG - Query embedding
# ============================================================

def generate_query_embedding(question: str) -> list[float]:
    """Generate the embedding of the user question."""

    response = openai_client.embeddings.create(
        model=OPENAI_EMBEDDING_MODEL,
        input=question,
    )

    return response.data[0].embedding


# ============================================================
# 2. Semantic RAG - Metadata filters
# ============================================================

def build_metadata_filter(
    title: str | None = None,
    onetsoc_code: str | None = None,
    hot_technology: str | None = None,
    in_demand: str | None = None,
) -> models.Filter | None:
    """Build optional Qdrant metadata filters."""

    conditions = []

    metadata_values = {
        "title": title,
        "onetsoc_code": onetsoc_code,
        "hot_technology": hot_technology,
        "in_demand": in_demand,
    }

    for field, value in metadata_values.items():

        if value is not None:
            conditions.append(
                models.FieldCondition(
                    key=field,
                    match=models.MatchValue(value=value),
                )
            )

    if not conditions:
        return None

    return models.Filter(must=conditions)


# ============================================================
# 3. Semantic RAG - Qdrant retrieval
# ============================================================

def retrieve_semantic_chunks(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    title: str | None = None,
    onetsoc_code: str | None = None,
    hot_technology: str | None = None,
    in_demand: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve relevant O*NET chunks from Qdrant."""

    query_vector = generate_query_embedding(question)

    metadata_filter = build_metadata_filter(
        title=title,
        onetsoc_code=onetsoc_code,
        hot_technology=hot_technology,
        in_demand=in_demand,
    )

    response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=metadata_filter,
        limit=min(max(top_k, 1), MAX_TOP_K),
        with_payload=True,
        with_vectors=False,
    )

    results = []

    for point in response.points:

        payload = point.payload or {}

        results.append({
            "chunk_id": clean(payload.get("chunk_id")),
            "score": float(point.score or 0.0),
            "text": clean(payload.get("text")),
            "metadata": {
                "title": clean(payload.get("title")),
                "onetsoc_code": clean(payload.get("onetsoc_code")),
                "workplace_example": clean(
                    payload.get("workplace_example")
                ),
                "element_name": clean(payload.get("element_name")),
                "hot_technology": clean(
                    payload.get("hot_technology")
                ),
                "in_demand": clean(payload.get("in_demand")),
            },
        })

    return results


# ============================================================
# 4. Semantic RAG - Context construction
# ============================================================

def build_semantic_context(
    chunks: list[dict[str, Any]],
) -> str:
    """Convert Qdrant chunks into LLM context."""

    context_parts = []

    for index, chunk in enumerate(chunks, start=1):

        metadata = chunk["metadata"]

        context_parts.append(
            f"""
[Semantic Source {index}]
Occupation: {metadata.get("title")}
O*NET Code: {metadata.get("onetsoc_code")}
Software: {metadata.get("workplace_example")}
Software Category: {metadata.get("element_name")}
Hot Technology: {metadata.get("hot_technology")}
In Demand: {metadata.get("in_demand")}

Content:
{chunk.get("text", "")}
""".strip()
        )

    return "\n\n".join(context_parts)


# ============================================================
# 5. GraphRAG - Retrieval
# ============================================================

def retrieve_graph_data(
    question: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Retrieve occupation/software relationships and direct RDF matches.

    The occupation retrieval uses the existing GraphRAGRetriever.
    The direct RDF retrieval helps with questions about specific
    software or competencies.
    """

    result = {
        "occupation_result": {},
        "direct_graph_result": {},
        "warnings": [],
    }

    try:
        result["occupation_result"] = graph_retriever.retrieve(
            query=question,
            top_k=top_k,
        )

    except Exception as exc:
        logger.exception("Graph occupation retrieval failed.")

        result["warnings"].append(
            f"Occupation graph retrieval failed: {str(exc)}"
        )

    # Direct RDF search.
    rdf_retriever = getattr(
        graph_retriever,
        "graph_retriever",
        None,
    )

    if rdf_retriever is not None:

        try:
            result["direct_graph_result"] = rdf_retriever.retrieve(
                query=question,
                top_k=top_k,
            )

        except Exception as exc:
            logger.exception("Direct RDF retrieval failed.")

            result["warnings"].append(
                f"Direct RDF retrieval failed: {str(exc)}"
            )

    return result


# ============================================================
# 6. GraphRAG - Graph construction for frontend
# ============================================================

def build_graph_visualization(
    graph_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Build a frontend-friendly graph representation.

    Node types:
        occupation
        software
        competency

    Edge types:
        USES
        ASSOCIATED_WITH
        RELATED_TO
        PARENT_OF
    """

    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, Any]] = {}

    def add_node(
        name: str,
        node_type: str,
        properties: dict[str, Any] | None = None,
    ) -> str | None:

        name = clean(name)

        if not name:
            return None

        node_id = f"{node_type}_{normalize_id(name)}"

        if node_id not in nodes:
            nodes[node_id] = {
                "id": node_id,
                "label": name,
                "type": node_type,
                "properties": properties or {},
            }
        elif properties:
            nodes[node_id]["properties"].update(properties)

        return node_id

    def add_edge(
        source: str | None,
        target: str | None,
        relation: str,
        properties: dict[str, Any] | None = None,
    ) -> None:

        if not source or not target or source == target:
            return

        edge_id = f"{source}_{relation}_{target}"

        edges.setdefault(
            edge_id,
            {
                "id": edge_id,
                "source": source,
                "target": target,
                "label": relation,
                "type": relation,
                "properties": properties or {},
            },
        )

    occupation_result = graph_data.get(
        "occupation_result",
        {},
    )

    occupations = occupation_result.get("occupations", [])

    # Occupation -> Software -> Competency -> Parent competency.
    for occupation in occupations:

        occupation_name = clean(
            occupation.get("occupation")
        )

        occupation_id = add_node(
            occupation_name,
            "occupation",
            {
                "onetsoc_code": occupation.get("onetsoc_code"),
            },
        )

        for skill in occupation.get("software_skills", []):

            software_name = clean(
                skill.get("software_name")
            )

            software_id = add_node(
                software_name,
                "software",
                {
                    "hot_technology": skill.get("hot_technology"),
                    "in_demand": skill.get("in_demand"),
                    "categories": unique_strings(
                        skill.get("element_names", [])
                    ),
                },
            )

            add_edge(
                occupation_id,
                software_id,
                "USES",
            )

            for competency in skill.get("competencies", []):

                competency_label = clean(
                    competency.get("label")
                )

                competency_id = add_node(
                    competency_label,
                    "competency",
                )

                add_edge(
                    software_id,
                    competency_id,
                    "ASSOCIATED_WITH",
                )

                for parent in competency.get("parents", []):

                    parent_label = clean(
                        parent.get("label")
                    )

                    parent_id = add_node(
                        parent_label,
                        "competency",
                    )

                    add_edge(
                        competency_id,
                        parent_id,
                        "RELATED_TO",
                    )

    # Direct RDF matches.
    direct_result = graph_data.get(
        "direct_graph_result",
        {},
    )

    for match in direct_result.get("matches", []):

        label = clean(match.get("label"))

        competency_id = add_node(
            label,
            "competency",
            {
                "uri": match.get("uri"),
            },
        )

        for parent in match.get("parents", []):

            parent_label = clean(
                parent.get("label")
            )

            parent_id = add_node(
                parent_label,
                "competency",
            )

            add_edge(
                competency_id,
                parent_id,
                "RELATED_TO",
            )

        for child in match.get("children", []):

            child_label = clean(
                child.get("label")
            )

            child_id = add_node(
                child_label,
                "competency",
            )

            add_edge(
                competency_id,
                child_id,
                "HAS_CHILD",
            )

    return {
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "statistics": {
            "nodes_count": len(nodes),
            "edges_count": len(edges),
            "occupations_count": sum(
                1 for node in nodes.values()
                if node["type"] == "occupation"
            ),
            "software_count": sum(
                1 for node in nodes.values()
                if node["type"] == "software"
            ),
            "competencies_count": sum(
                1 for node in nodes.values()
                if node["type"] == "competency"
            ),
        },
    }


# ============================================================
# 7. GraphRAG - Context construction
# ============================================================

def build_graph_context(
    graph_data: dict[str, Any],
) -> str:
    """Build a readable context from GraphRAG results."""

    context_parts = []

    occupation_result = graph_data.get(
        "occupation_result",
        {},
    )

    for occupation in occupation_result.get("occupations", []):

        occupation_name = clean(
            occupation.get("occupation")
        )

        if not occupation_name:
            continue

        context_parts.append(
            f"Occupation: {occupation_name}"
        )

        for skill in occupation.get("software_skills", []):

            software = clean(
                skill.get("software_name")
            )

            if not software:
                continue

            categories = unique_strings(
                skill.get("element_names", [])
            )

            context_parts.append(
                f"Software: {software}"
            )

            if categories:
                context_parts.append(
                    f"Software categories: {', '.join(categories)}"
                )

            for competency in skill.get("competencies", []):

                label = clean(competency.get("label"))

                if label:
                    context_parts.append(
                        f"RDF competency: {label}"
                    )

                parents = unique_strings([
                    clean(parent.get("label"))
                    for parent in competency.get("parents", [])
                ])

                if parents:
                    context_parts.append(
                        f"Related parent competencies: {', '.join(parents)}"
                    )

    direct_result = graph_data.get(
        "direct_graph_result",
        {},
    )

    for match in direct_result.get("matches", []):

        label = clean(match.get("label"))

        if not label:
            continue

        context_parts.append(
            f"Direct RDF competency: {label}"
        )

        parents = unique_strings([
            clean(parent.get("label"))
            for parent in match.get("parents", [])
        ])

        children = unique_strings([
            clean(child.get("label"))
            for child in match.get("children", [])
        ])

        if parents:
            context_parts.append(
                f"Parent competencies: {', '.join(parents)}"
            )

        if children:
            context_parts.append(
                f"Child competencies: {', '.join(children)}"
            )

    return "\n".join(unique_strings(context_parts))


# ============================================================
# 8. Combined context
# ============================================================

def build_hybrid_context(
    semantic_context: str,
    graph_context: str,
) -> str:
    """Combine Semantic RAG and GraphRAG evidence."""

    sections = []

    if semantic_context:
        sections.append(
            "=== SEMANTIC RAG - QDRANT EVIDENCE ===\n"
            + semantic_context
        )

    if graph_context:
        sections.append(
            "=== GRAPHRAG - RDF RELATIONSHIPS ===\n"
            + graph_context
        )

    return "\n\n".join(sections)


# ============================================================
# 9. LLM generation
# ============================================================

def generate_answer(
    question: str,
    context: str,
) -> str:
    """Generate the final answer using both retrieval sources."""

    if not context.strip():
        return (
            "No relevant information was found "
            "in the available O*NET data."
        )

    instructions = """
You are JobScope AI, a friendly and knowledgeable assistant specializing in occupations, software skills, and competencies.

Your goal is to provide helpful, natural, and easy-to-understand answers based on the available context.

Guidelines:
- Answer naturally, like a human expert having a conversation.
- Focus on the information that is most relevant to the user's question.
- Combine semantic search results and graph information when useful, while keeping their sources clear.
- Give practical examples of occupations, software skills, and competencies when relevant.
- Explain relationships and technology indicators only when supported by the data.
- If some information is missing, briefly mention it without making the answer unnecessarily negative.
- Avoid repetitive disclaimers, unnecessary technical details, and overly long explanations.
- Adapt the answer's language and level of detail to the user.
- Never invent facts or relationships.
"""
    response = openai_client.responses.create(
        model=OPENAI_CHAT_MODEL,
        instructions=instructions,
        input=f"""
Context:
{context}

Question:
{question}
""",
    )

    return response.output_text


# ============================================================
# 10. Complete Hybrid RAG pipeline
# ============================================================

def ask(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    graph_top_k: int = 5,
    title: str | None = None,
    onetsoc_code: str | None = None,
    hot_technology: str | None = None,
    in_demand: str | None = None,
) -> dict[str, Any]:
    """
    Execute the complete Semantic RAG + GraphRAG pipeline.

    Returns a frontend-friendly JSON-serializable dictionary.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    top_k = min(max(top_k, 1), MAX_TOP_K)
    graph_top_k = max(graph_top_k, 1)

    warnings = []

    # 1. Semantic retrieval.
    semantic_chunks = []

    try:
        semantic_chunks = retrieve_semantic_chunks(
            question=question,
            top_k=top_k,
            title=title,
            onetsoc_code=onetsoc_code,
            hot_technology=hot_technology,
            in_demand=in_demand,
        )

    except Exception as exc:
        logger.exception("Semantic retrieval failed.")

        warnings.append(
            f"Semantic retrieval failed: {str(exc)}"
        )

    # 2. Graph retrieval.
    graph_data = retrieve_graph_data(
        question=question,
        top_k=graph_top_k,
    )

    warnings.extend(graph_data.get("warnings", []))

    # 3. Context construction.
    semantic_context = build_semantic_context(
        semantic_chunks
    )

    graph_context = build_graph_context(
        graph_data
    )

    combined_context = build_hybrid_context(
        semantic_context,
        graph_context,
    )

    # 4. Graph visualization data.
    graph_visualization = build_graph_visualization(
        graph_data
    )

    # 5. LLM generation.
    try:
        answer = generate_answer(
            question=question,
            context=combined_context,
        )

        generation_status = "success"

    except Exception as exc:
        logger.exception("Answer generation failed.")

        answer = (
            "The information was retrieved, but answer generation failed."
        )

        generation_status = "error"

        warnings.append(
            f"Answer generation failed: {str(exc)}"
        )

    # 6. Structured response.
    return {
        "success": generation_status == "success",
        "question": question,

        "answer": {
            "text": answer,
            "model": OPENAI_CHAT_MODEL,
            "status": generation_status,
        },

        "retrieval": {
            "strategy": "hybrid_semantic_rag_graphrag",
            "semantic_rag": {
                "engine": "Qdrant",
                "collection": COLLECTION_NAME,
                "embedding_model": OPENAI_EMBEDDING_MODEL,
                "retrieved_chunks": len(semantic_chunks),
                "top_k": top_k,
            },
            "graph_rag": {
                "engine": "O*NET + RDF",
                "retrieved_occupations": len(
                    graph_data.get(
                        "occupation_result", {}
                    ).get("occupations", [])
                ),
                "direct_rdf_matches": len(
                    graph_data.get(
                        "direct_graph_result", {}
                    ).get("matches", [])
                ),
                "top_k": graph_top_k,
            },
        },

        "sources": {
            "semantic": semantic_chunks,
            "graph": {
                "occupations": graph_data.get(
                    "occupation_result", {}
                ).get("occupations", []),
                "direct_matches": graph_data.get(
                    "direct_graph_result", {}
                ).get("matches", []),
            },
        },

        "graph_visualization": graph_visualization,

        "contexts": {
            "semantic": semantic_context,
            "graph": graph_context,
            "combined": combined_context,
        },

        "warnings": warnings,
    }


# ============================================================
# Manual test
# ============================================================

if __name__ == "__main__":

    import json

    question = (
        "Which software skills are used "
        "by Chief Executives?"
    )

    result = ask(
        question=question,
        top_k=4,
        graph_top_k=5,
        title="Chief Executives",
    )

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        )
    )
