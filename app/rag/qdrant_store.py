
import json
import os
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_FILE = PROJECT_ROOT / ".env"
CHUNKS_FILE = PROJECT_ROOT / "data" / "corpus_B" / "onet_chunks.json"
METADATA_FILE = PROJECT_ROOT / "data" / "corpus_B" / "meta_data_software_skill.json"

load_dotenv(dotenv_path=ENV_FILE, override=True)

OPENAI_EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small",
)

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333",
).strip().rstrip("/")

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "onet_software_skills",
)

BATCH_SIZE = 100


# --------------------------------------------------
# Clients
# --------------------------------------------------

openai_client = OpenAI()

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    timeout=30,
    check_compatibility=False,
)


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_json(file_path: Path) -> Any:
    """Load a JSON file."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_chunks(file_path: Path = CHUNKS_FILE) -> list[dict]:
    """Load preprocessed O*NET chunks."""
    chunks = load_json(file_path)

    if not isinstance(chunks, list):
        raise ValueError("The chunks JSON file must contain a list.")

    return chunks


def load_dataset_metadata(file_path: Path = METADATA_FILE) -> dict:
    """Load metadata describing the software skills dataset."""
    if not file_path.exists():
        print(f"Warning: Metadata file not found: {file_path}")
        return {}

    metadata = load_json(file_path)

    if isinstance(metadata, dict):
        return metadata

    return {"metadata": metadata}


# --------------------------------------------------
# Qdrant connection
# --------------------------------------------------

def check_qdrant_connection() -> None:
    """Verify that Qdrant is reachable."""
    print(f"Connecting to Qdrant: {QDRANT_URL}")

    try:
        collections = qdrant_client.get_collections()
        print("Qdrant connection successful.")
        print(
            "Existing collections:",
            [item.name for item in collections.collections],
        )

    except Exception as error:
        raise ConnectionError(
            f"Cannot connect to Qdrant at {QDRANT_URL}. "
            "Check that Docker is running and QDRANT_URL is correct."
        ) from error


# --------------------------------------------------
# OpenAI embeddings
# --------------------------------------------------

def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings using OpenAI."""
    response = openai_client.embeddings.create(
        model=OPENAI_EMBEDDING_MODEL,
        input=texts,
    )

    return [item.embedding for item in response.data]


# --------------------------------------------------
# Collection management
# --------------------------------------------------

def create_collection(vector_size: int) -> None:
    """Create the Qdrant collection if it does not exist."""
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

        print(f"Collection '{COLLECTION_NAME}' created.")

    else:
        print(f"Collection '{COLLECTION_NAME}' already exists.")


# --------------------------------------------------
# Indexing
# --------------------------------------------------

def index_chunks(
    chunks: list[dict],
    dataset_metadata: dict | None = None,
) -> None:
    """Generate embeddings and index chunks in Qdrant."""

    if not chunks:
        print("No chunks found.")
        return

    dataset_metadata = dataset_metadata or {}

    # Generate the first embedding to determine vector dimension.
    first_embedding = generate_embeddings(
        [chunks[0]["text"]]
    )[0]

    create_collection(vector_size=len(first_embedding))

    total_chunks = len(chunks)

    for start in range(0, total_chunks, BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        # Reuse the first embedding in the first batch.
        if start == 0:
            embeddings = [first_embedding]

            remaining_texts = [
                item["text"] for item in batch[1:]
            ]

            if remaining_texts:
                embeddings.extend(
                    generate_embeddings(remaining_texts)
                )

        else:
            texts = [item["text"] for item in batch]
            embeddings = generate_embeddings(texts)

        points = []

        for chunk, embedding in zip(batch, embeddings):
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    chunk["chunk_id"],
                )
            )

            payload = {
                # Chunk information
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],

                # Dataset-level metadata
                "dataset_metadata": dataset_metadata,

                # Chunk-level metadata
                **chunk.get("metadata", {}),
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                )
            )

        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True,
        )

        indexed = min(start + len(batch), total_chunks)

        print(f"Indexed {indexed}/{total_chunks} chunks")

    print("Indexing completed successfully.")


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":
    print("Starting O*NET indexing...")

    # Check Qdrant before calling OpenAI.
    check_qdrant_connection()

    chunks = load_chunks()
    dataset_metadata = load_dataset_metadata()

    print(f"Loaded {len(chunks)} chunks.")
    print(f"Loaded {len(dataset_metadata)} metadata fields.")

    index_chunks(
        chunks=chunks,
        
        dataset_metadata=dataset_metadata,
    )
