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
