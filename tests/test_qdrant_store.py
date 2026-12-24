from unittest.mock import MagicMock

from app.rag import qdrant_store


def test_index_chunks(monkeypatch):
    chunks = [
        {
            "chunk_id": "skill_001",
            "text": "Chief Executives use Adobe Acrobat.",
            "metadata": {
                "occupation": "Chief Executives"
            },
        },
        {
            "chunk_id": "skill_002",
            "text": "Software Developers use Python.",
            "metadata": {
                "occupation": "Software Developers"
            },
        },
    ]

    fake_qdrant = MagicMock()

    monkeypatch.setattr(
        qdrant_store,
        "qdrant_client",
        fake_qdrant,
    )

    monkeypatch.setattr(
        qdrant_store,
        "generate_embeddings",
        lambda texts: [[0.1] * 384 for _ in texts],
    )

    monkeypatch.setattr(
        qdrant_store,
        "create_collection",
        lambda vector_size: None,
    )

    qdrant_store.index_chunks(chunks)

    fake_qdrant.upsert.assert_called_once()

    call_args = fake_qdrant.upsert.call_args

    assert call_args.kwargs["collection_name"] == (
        qdrant_store.COLLECTION_NAME
    )

    points = call_args.kwargs["points"]

    assert len(points) == 2
    assert points[0].payload["text"] == (
        "Chief Executives use Adobe Acrobat."
    )
    assert points[1].payload["occupation"] == (
        "Software Developers"
    )