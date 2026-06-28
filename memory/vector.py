import uuid
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer
from config.settings import settings

_client: AsyncQdrantClient = None
_encoder = SentenceTransformer("all-MiniLM-L6-v2")

async def get_client() -> AsyncQdrantClient:
    global _client
    if not _client:
        _client = AsyncQdrantClient(url=settings.qdrant_url)
        await _ensure_collection(_client)
    return _client

async def _ensure_collection(client: AsyncQdrantClient):
    cols = [c.name for c in (await client.get_collections()).collections]
    if settings.qdrant_collection not in cols:
        await client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE)
        )

async def upsert_memory(session_id: str, text: str, meta: dict = {}):
    client = await get_client()
    vec = _encoder.encode(text).tolist()
    await client.upsert(
        collection_name=settings.qdrant_collection,
        points=[PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={"session_id": session_id, "text": text, **meta}
        )]
    )

async def recall(session_id: str, query: str, top_k: int = None) -> list[str]:
    client = await get_client()
    k = top_k or settings.memory_top_k
    vec = _encoder.encode(query).tolist()
    results = await client.search(
        collection_name=settings.qdrant_collection,
        query_vector=vec,
        query_filter={"must": [{"key": "session_id", "match": {"value": session_id}}]},
        limit=k
    )
    return [r.payload["text"] for r in results]
