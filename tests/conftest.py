import os

os.environ.setdefault("OPENAI_API_KEY", "test-api-key")
os.environ.setdefault("OPENAI_CHAT_MODEL", "gpt-5-nano")
os.environ.setdefault(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small",
)
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
os.environ.setdefault("QDRANT_COLLECTION", "test_collection")