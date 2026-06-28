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
