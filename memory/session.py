import json
import redis.asyncio as redis
from config.settings import settings

_pool: redis.Redis = None

async def get_redis() -> redis.Redis:
    global _pool
    if not _pool:
        _pool = redis.from_url(settings.redis_url, decode_responses=True)
    return _pool

def _key(session_id: str) -> str:
    return f"session:{session_id}:turns"

async def push_turn(session_id: str, role: str, content: str):
    r = await get_redis()
    turn = json.dumps({"role": role, "content": content})
    await r.rpush(_key(session_id), turn)
    await r.ltrim(_key(session_id), -settings.buffer_max_turns, -1)
    await r.expire(_key(session_id), settings.redis_ttl_seconds)

async def get_turns(session_id: str) -> list:
    r = await get_redis()
    raw = await r.lrange(_key(session_id), 0, -1)
    return [json.loads(t) for t in raw]
