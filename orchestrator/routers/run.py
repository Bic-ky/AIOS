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
