from fastapi import APIRouter
from agents.registry import list_agents

router = APIRouter(prefix="/agents", tags=["agents"])

@router.get("/")
async def get_agents():
    return {"agents": list_agents()}
