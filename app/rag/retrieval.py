
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env", override=True)

OPENAI_EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small",
)

OPENAI_CHAT_MODEL = os.getenv(
    "OPENAI_CHAT_MODEL",
    "gpt-6-luna",
)

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333",
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "onet_software_skills",
)

TOP_K = 4

openai_client = OpenAI()

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    timeout=30,
    check_compatibility=False,
)


# --------------------------------------------------
# Query embedding
# --------------------------------------------------

def generate_query_embedding(question: str) -> list[float]:
    """Generate an embedding for the user question."""

    response = openai_client.embeddings.create(
        model=OPENAI_EMBEDDING_MODEL,
        input=question,
    )

    return response.data[0].embedding


# --------------------------------------------------
# Metadata filter
# --------------------------------------------------

def build_metadata_filter(
    title: str | None = None,
    onetsoc_code: str | None = None,
    hot_technology: str | None = None,
    in_demand: str | None = None,
) -> models.Filter | None:
    """Build Qdrant metadata filters."""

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

    return models.Filter(
        must=conditions
    )


# --------------------------------------------------
# Semantic retrieval with metadata filtering
# --------------------------------------------------

def retrieve_chunks(
    question: str,
    top_k: int = TOP_K,
    title: str | None = None,
    onetsoc_code: str | None = None,
    hot_technology: str | None = None,
    in_demand: str | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant chunks using cosine similarity
    and optional metadata filtering.
    """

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
        limit=min(top_k, 4),
        with_payload=True,
        with_vectors=False,
    )

    results = []

    for point in response.points:

        payload = point.payload or {}

        results.append({
            "chunk_id": payload.get("chunk_id"),
            "score": point.score,
            "text": payload.get("text", ""),
            "metadata": {
                "title": payload.get("title"),
                "onetsoc_code": payload.get("onetsoc_code"),
                "workplace_example": payload.get("workplace_example"),
                "element_name": payload.get("element_name"),
                "hot_technology": payload.get("hot_technology"),
                "in_demand": payload.get("in_demand"),
            },
        })

    return results


# --------------------------------------------------
# Context construction
# --------------------------------------------------

def build_context(chunks: list[dict]) -> str:
    """Build the context for the LLM."""

    if not chunks:
        return ""

    context_parts = []

    for index, chunk in enumerate(chunks, start=1):

        metadata = chunk["metadata"]

        context_parts.append(
            f"""
[Source {index}]
Occupation: {metadata.get('title')}
O*NET Code: {metadata.get('onetsoc_code')}
Software: {metadata.get('workplace_example')}
Software Category: {metadata.get('element_name')}
Hot Technology: {metadata.get('hot_technology')}
In Demand: {metadata.get('in_demand')}

Content:
{chunk['text']}
"""
        )

    return "\n".join(context_parts)


# --------------------------------------------------
# LLM generation
# --------------------------------------------------

def generate_answer(
    question: str,
    context: str,
) -> str:

    if not context:
        return (
            "No relevant information was found "
            "in the O*NET dataset."
        )

    instructions = """
You are JobScope AI, an assistant specialized in
occupations and software skills.

Answer using only the provided O*NET context.

Rules:
- Do not invent information.
- Mention the occupation and software examples.
- Explain Hot Technology and In Demand flags accurately.
- If information is missing, say so.
- Answer in the same language as the user.
- Keep the answer clear and structured.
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


# --------------------------------------------------
# Complete RAG pipeline
# --------------------------------------------------

def ask(
    question: str,
    top_k: int = TOP_K,
    title: str | None = None,
    onetsoc_code: str | None = None,
    hot_technology: str | None = None,
    in_demand: str | None = None,
) -> dict:

    chunks = retrieve_chunks(
        question=question,
        top_k=top_k,
        title=title,
        onetsoc_code=onetsoc_code,
        hot_technology=hot_technology,
        in_demand=in_demand,
    )

    context = build_context(chunks)

    answer = generate_answer(
        question=question,
        context=context,
    )

    return {
        "question": question,
        "answer": answer,
        "retrieved_chunks": len(chunks),
        "sources": chunks,
    }


# --------------------------------------------------
# Manual tests
# --------------------------------------------------

if __name__ == "__main__":

    question = (
        "Which software skills are used "
        "by Labor Relations Specialists?"
    )

    result = ask(
        question=question,
        top_k=4,
        title="Labor Relations Specialists",
    )

    print("\nQUESTION:")
    print(result["question"])

    print("\nANSWER:")
    print(result["answer"])

    print(
        f"\nRetrieved chunks: "
        f"{result['retrieved_chunks']}"
    )

    print("\nSOURCES:")

    for source in result["sources"]:
        print("\n-------------------------")
        print("Chunk:", source["chunk_id"])
        print("Score:", round(source["score"], 4))
        print("Metadata:", source["metadata"])
