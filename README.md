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
