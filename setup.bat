#!/usr/bin/env bash
# ============================================
#  MemOrch - Multi-Agent Orchestrator Setup
#  Run in Git Bash: bash setup.sh
# ============================================

set -e

PROJECT="memoroch"

echo "============================================"
echo " MemOrch - Multi-Agent Orchestrator Setup"
echo "============================================"

mkdir -p "$PROJECT"
cd "$PROJECT"

# --- Folder structure ---
mkdir -p orchestrator/routers orchestrator/services \
         agents memory models tools tasks config tests docker

# --- .env ---
cat > .env << 'ENVEOF'
# LLM
LITELLM_MODEL=claude-sonnet-4-6
ANTHROPIC_API_KEY=sk-ant-...

# Redis
REDIS_URL=redis://localhost:6379/0
REDIS_TTL_SECONDS=3600

# Postgres
DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/memoroch

# Qdrant
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=memoroch_memory

# Celery
CELERY_BROKER_URL=redis://localhost:6379/1
CELERY_RESULT_BACKEND=redis://localhost:6379/2

# App
APP_SECRET=changeme
LOG_LEVEL=INFO
ENVEOF

# --- requirements.txt ---
cat > requirements.txt << 'REQEOF'
fastapi==0.115.0
uvicorn[standard]==0.30.0
celery[redis]==5.4.0
redis==5.0.8
sqlalchemy[asyncio]==2.0.35
asyncpg==0.29.0
alembic==1.13.2
qdrant-client==1.11.0
litellm==1.48.0
openai==1.51.0
sentence-transformers==3.1.1
pydantic==2.9.0
pydantic-settings==2.5.2
python-dotenv==1.0.1
httpx==0.27.2
loguru==0.7.2
langfuse==2.50.0
pytest==8.3.3
pytest-asyncio==0.24.0
pytest-httpx==0.32.0
REQEOF

# --- docker/docker-compose.yml ---
cat > docker/docker-compose.yml << 'DCEOF'
version: "3.9"
services:
  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_DB: memoroch
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
    ports: ["5432:5432"]
    volumes: [pgdata:/var/lib/postgresql/data]
  qdrant:
    image: qdrant/qdrant:v1.11.0
    ports: ["6333:6333","6334:6334"]
    volumes: [qdrant_storage:/qdrant/storage]
volumes:
  pgdata:
  qdrant_storage:
DCEOF

# --- config/settings.py ---
cat > config/settings.py << 'PYEOF'
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    litellm_model: str = "claude-sonnet-4-6"
    anthropic_api_key: str
    redis_url: str
    redis_ttl_seconds: int = 3600
    database_url: str
    qdrant_url: str
    qdrant_collection: str = "memoroch_memory"
    celery_broker_url: str
    celery_result_backend: str
    app_secret: str = "changeme"
    log_level: str = "INFO"
    memory_top_k: int = 5
    buffer_max_turns: int = 20

    class Config:
        env_file = ".env"

settings = Settings()
PYEOF

# --- memory/session.py ---
cat > memory/session.py << 'PYEOF'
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
PYEOF

# --- memory/vector.py ---
cat > memory/vector.py << 'PYEOF'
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
PYEOF

# --- agents/base.py ---
cat > agents/base.py << 'PYEOF'
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

@dataclass
class AgentContext:
    session_id: str
    task: str
    history: list[dict] = field(default_factory=list)
    recalled_memories: list[str] = field(default_factory=list)

class BaseAgent(ABC):
    name: str = "base"
    description: str = ""

    @abstractmethod
    async def run(self, ctx: AgentContext) -> str:
        ...

    def build_messages(self, ctx: AgentContext) -> list[dict]:
        memory_block = "\n".join(ctx.recalled_memories) or "None yet."
        system = (
            f"You are {self.name}. {self.description}\n\n"
            f"Relevant past context:\n{memory_block}"
        )
        return [{"role": "system", "content": system}] + ctx.history + [{"role": "user", "content": ctx.task}]
PYEOF

# --- agents/registry.py ---
cat > agents/registry.py << 'PYEOF'
from agents.base import BaseAgent
from typing import Type

_registry: dict[str, Type[BaseAgent]] = {}

def register(cls: Type[BaseAgent]) -> Type[BaseAgent]:
    _registry[cls.name] = cls
    return cls

def get_agent(name: str) -> BaseAgent:
    if name not in _registry:
        raise KeyError(f"Agent '{name}' not registered. Available: {list_agents()}")
    return _registry[name]()

def list_agents() -> list[str]:
    return list(_registry.keys())
PYEOF

# --- agents/researcher.py (example agent) ---
cat > agents/researcher.py << 'PYEOF'
import litellm
from agents.base import BaseAgent, AgentContext
from agents.registry import register
from config.settings import settings

@register
class ResearcherAgent(BaseAgent):
    name = "researcher"
    description = "You research topics thoroughly and summarise findings clearly."

    async def run(self, ctx: AgentContext) -> str:
        resp = await litellm.acompletion(
            model=settings.litellm_model,
            messages=self.build_messages(ctx)
        )
        return resp.choices[0].message.content
PYEOF

# --- orchestrator/services/context_builder.py ---
cat > orchestrator/services/context_builder.py << 'PYEOF'
from memory.session import get_turns
from memory.vector import recall
from agents.base import AgentContext

async def build_context(session_id: str, task: str) -> AgentContext:
    history = await get_turns(session_id)
    memories = await recall(session_id, task)
    return AgentContext(
        session_id=session_id,
        task=task,
        history=history,
        recalled_memories=memories
    )
PYEOF

# --- orchestrator/services/dispatcher.py ---
cat > orchestrator/services/dispatcher.py << 'PYEOF'
from agents.registry import get_agent
from agents.base import AgentContext
from memory.session import push_turn
from memory.vector import upsert_memory

async def dispatch(agent_name: str, ctx: AgentContext) -> str:
    agent = get_agent(agent_name)
    result = await agent.run(ctx)
    await push_turn(ctx.session_id, "assistant", result)
    await upsert_memory(ctx.session_id, result, {"agent": agent_name, "task": ctx.task})
    return result
PYEOF

# --- orchestrator/routers/run.py ---
cat > orchestrator/routers/run.py << 'PYEOF'
from fastapi import APIRouter
from pydantic import BaseModel
from orchestrator.services.context_builder import build_context
from orchestrator.services.dispatcher import dispatch
from memory.session import push_turn

router = APIRouter(prefix="/run", tags=["run"])

class RunRequest(BaseModel):
    session_id: str
    task: str
    agent: str

@router.post("/")
async def run_task(req: RunRequest):
    await push_turn(req.session_id, "user", req.task)
    ctx = await build_context(req.session_id, req.task)
    result = await dispatch(req.agent, ctx)
    return {"session_id": req.session_id, "agent": req.agent, "result": result}
PYEOF

# --- orchestrator/routers/agents.py ---
cat > orchestrator/routers/agents.py << 'PYEOF'
from fastapi import APIRouter
from agents.registry import list_agents

router = APIRouter(prefix="/agents", tags=["agents"])

@router.get("/")
async def get_agents():
    return {"agents": list_agents()}
PYEOF

# --- main.py ---
cat > main.py << 'PYEOF'
from fastapi import FastAPI
from orchestrator.routers.run import router as run_router
from orchestrator.routers.agents import router as agents_router
import agents.researcher  # registers agent on import

app = FastAPI(title="MemOrch", version="0.1.0")
app.include_router(run_router)
app.include_router(agents_router)

@app.get("/health")
async def health():
    return {"status": "ok"}
PYEOF

# --- tests/test_run.py ---
cat > tests/test_run.py << 'PYEOF'
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch
from main import app

@pytest.mark.asyncio
async def test_health():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
PYEOF

# --- __init__.py files ---
touch orchestrator/__init__.py \
      orchestrator/routers/__init__.py \
      orchestrator/services/__init__.py \
      agents/__init__.py \
      memory/__init__.py \
      config/__init__.py \
      tools/__init__.py \
      tasks/__init__.py \
      models/__init__.py \
      tests/__init__.py

# --- .gitignore ---
cat > .gitignore << 'GIEOF'
.env
__pycache__/
*.pyc
.pytest_cache/
venv/
.venv/
*.egg-info/
dist/
GIEOF

# --- README.md ---
cat > README.md << 'MDEOF'
# MemOrch

Multi-agent orchestrator with shared chat memory (Redis + Qdrant + Postgres).

## Quick start

```bash
# 1. Start infrastructure
docker compose -f docker/docker-compose.yml up -d

# 2. Install deps
pip install -r requirements.txt

# 3. Run
uvicorn main:app --reload
```

## API

### POST /run/
```json
{ "session_id": "abc123", "task": "Research quantum computing", "agent": "researcher" }
```

### GET /agents/
Lists registered agents.

### GET /health

## Add an agent
Create `agents/your_agent.py`, decorate with `@register`, import in `main.py`.
MDEOF

echo ""
echo "============================================"
echo " Done! Project created in ./$PROJECT/"
echo "============================================"
echo ""
echo " Next steps:"
echo "   cd $PROJECT"
echo "   docker compose -f docker/docker-compose.yml up -d"
echo "   pip install -r requirements.txt"
echo "   uvicorn main:app --reload"
echo ""
echo " Then hit: http://localhost:8000/docs"
echo ""