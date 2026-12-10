import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./local_orders.db")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    API_KEY: str = os.getenv("API_KEY", "ita203-secret-key-2026")
    MODEL_PATH: Path = BASE_DIR / "models" / "order_priority_model.pkl"
    TEMPLATES_DIR: Path = BASE_DIR / "templates"


settings = Settings()
