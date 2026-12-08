
from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"

load_dotenv(BASE_DIR / ".env")

DEFAULT_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
DEFAULT_MODEL = os.getenv("CHAT_MODEL", "deepseek-chat")


class Settings:
    day_cap_minutes: ClassVar[dict[str, int]] = {"轻松": 450, "标准": 540, "紧凑": 630}
    day_start: ClassVar[dict[str, str]] = {"轻松": "09:30", "标准": "09:00", "紧凑": "08:30"}
    meal_per_person_day: ClassVar[dict[str, float]] = {"轻松": 120.0, "标准": 90.0, "紧凑": 70.0}

    max_leg_minutes: int = 130
    local_transport_per_person_day: float = 25.0
    budget_tolerance: float = 1.05

    max_rounds: int = 24
    max_repair: int = 2
    max_tool_steps: int = 3
    max_agent_runs: int = 3

    rag_top_k: int = 3
    rag_min_score: float = 0.10

    llm_timeout: int = 45
    llm_retries: int = 3


settings = Settings()
