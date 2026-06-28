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
