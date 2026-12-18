from __future__ import annotations

from app.domain.models import RetrievalHit
from app.integrations.embeddings import EmbeddingProvider
from app.integrations.pinecone import PineconeVectorStore
from app.rag.filters import RetrievalFilters


class PineconeSemanticRetriever:
    def __init__(self, embeddings: EmbeddingProvider, vector_store: PineconeVectorStore, filters: RetrievalFilters | None = None, *, embedding_signature: str | None = None) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.filters = filters or RetrievalFilters()
        self.embedding_signature = embedding_signature

    async def search(self, query: str, *, tenant_id: str, top_k: int) -> list[RetrievalHit]:
        vector = await self.embeddings.embed_query(query)
        filters = self.filters.pinecone()
        if self.embedding_signature:
            filters["embedding_signature"] = self.embedding_signature
        return await self.vector_store.query(vector, tenant_id=tenant_id, top_k=top_k, filters=filters)
