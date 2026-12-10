import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

HF_TOKEN = os.getenv("HF_TOKEN")

UPLOAD_DIR = BASE_DIR / "uploads"
LOG_FILE = BASE_DIR / "app.log"

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB

UPLOAD_DIR.mkdir(exist_ok=True)

MODEL_NAME = "pyannote/speaker-diarization-community-1"