import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class AppConfig:
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    LLM_MODEL: str = "gemini-3.5-flash-lite"
    TEMPERATURE: float = 0.2
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_RESULTS: int = 4
    MAX_FILE_SIZE_MB: int = 25
    MAX_PAGES_PER_DOC: int = 150
    CACHE_DIR: Path = Path(".cache/faiss_indexes")
    LOG_DIR: Path = Path("logs")



    def validate(self) -> None:
        if not self.GOOGLE_API_KEY:
            raise ValueError("Missing GOOGLE_API_KEY in .env file.")
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)

config = AppConfig()
