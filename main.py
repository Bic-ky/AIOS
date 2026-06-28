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
