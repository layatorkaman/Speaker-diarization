from app.diarization import diarize_audio
from pathlib import Path
from uuid import uuid4
from contextlib import asynccontextmanager
from app.config import UPLOAD_DIR, LOG_FILE, MAX_FILE_SIZE

import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, Request

from app.model import load_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app.log", encoding="utf-8")
    ]
)

logger = logging.getLogger(__name__)



# Load model when application starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = load_model()
    yield


app = FastAPI(
    title="Speaker Diarization API",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "message": "Speaker Diarization API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok"
    }


@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):

    # Check file extension
    extension = Path(file.filename or "").suffix.lower()

    if extension != ".wav":
        raise HTTPException(
            status_code=400,
            detail="Only WAV files are supported"
        )

    # Read uploaded file
    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 20 MB"
        )

    saved_filename = f"{uuid4().hex}{extension}"
    file_path = UPLOAD_DIR / saved_filename

    file_path.write_bytes(content)
    logger.info("Audio file uploaded: %s", saved_filename)

    await file.close()

    return {
        "message": "File uploaded successfully",
        "original_filename": file.filename,
        "saved_filename": saved_filename,
        "content_type": file.content_type,
        "size_bytes": len(content)
    }


@app.post("/diarize/{filename}")
def diarize_audio_endpoint(filename: str, request: Request):
    if Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename"
        )

    file_path = UPLOAD_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Audio file not found"
        )

    pipeline = request.app.state.pipeline
    logger.info("Starting diarization for file: %s", filename)

    try:
        segments = diarize_audio(file_path, pipeline)
        logger.info("Diarization completed for file: %s", filename)

    except ValueError as e:
        logger.warning("Invalid audio file %s: %s", filename, e)
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception:
        logger.exception("Unexpected error during diarization: %s", filename)
        raise HTTPException(
            status_code=500,
            detail="An error occurred during audio processing"
        )

    return {
        "filename": filename,
        "segments": segments
    }
