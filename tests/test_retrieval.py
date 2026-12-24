from app.rag import retrieval


def test_retrieve_chunks(monkeypatch):
    fake_response = type(
        "Response",
        (),
        {
            "points": [
                type(
                    "Point",
                    (),
                    {
                        "score": 0.95,
                        "payload": {
                            "chunk_id": "skill_001",
                            "text": "Chief Executives use Adobe Acrobat.",
                            "occupation": "Chief Executives",
                        },
                    },
                )()
            ]
        },
    )()

    monkeypatch.setattr(
        retrieval,
        "create_query_embedding",
        lambda query: [0.1] * 384,
    )

    monkeypatch.setattr(
        retrieval.qdrant_client,
        "query_points",
        lambda **kwargs: fake_response,
    )

    results = retrieval.retrieve_chunks(
        "What software do Chief Executives use?",
        top_k=5,
    )

    assert len(results) == 1
    assert results[0]["score"] == 0.95
    assert results[0]["chunk_id"] == "skill_001"
    assert "Adobe Acrobat" in results[0]["text"]


def test_generate_answer(monkeypatch):
    chunks = [
        {
            "chunk_id": "skill_001",
            "score": 0.95,
            "text": "Chief Executives use Adobe Acrobat.",
            "metadata": {},
        }
    ]

    monkeypatch.setattr(
        retrieval,
        "retrieve_chunks",
        lambda query, top_k: chunks,
    )

    monkeypatch.setattr(
        retrieval,
        "generate_answer",
        lambda question, retrieved_chunks: (
            "Chief Executives use Adobe Acrobat. [Source 1]"
        ),
    )

    result = retrieval.ask(
        "What software do Chief Executives use?"
    )

    assert result["answer"].startswith("Chief Executives")
    assert len(result["sources"]) == 1
    assert result["sources"][0]["chunk_id"] == "skill_001"