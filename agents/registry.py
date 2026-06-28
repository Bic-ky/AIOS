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
