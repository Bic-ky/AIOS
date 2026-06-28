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
