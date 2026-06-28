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
