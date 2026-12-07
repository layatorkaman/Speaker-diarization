
from pathlib import Path
from uuid import uuid4
from contextlib import asynccontextmanager

import soundfile as sf
import numpy as np
import torch

from fastapi import FastAPI, UploadFile, File, HTTPException, Request

from app.model import load_model


# Upload settings
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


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

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 20 MB"
        )

    saved_filename = f"{uuid4().hex}{extension}"
    file_path = UPLOAD_DIR / saved_filename

    file_path.write_bytes(content)

    await file.close()

    return {
        "message": "File uploaded successfully",
        "original_filename": file.filename,
        "saved_filename": saved_filename,
        "content_type": file.content_type,
        "size_bytes": len(content)
    }


@app.post("/diarize/{filename}")
def diarize_audio(filename: str, request: Request):

    file_path = UPLOAD_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Audio file not found"
        )

    pipeline = request.app.state.pipeline

    # Read audio file using SoundFile
    waveform, sample_rate = sf.read(
        str(file_path),
        dtype="float32"
    )

    # Convert audio shape to (channels, samples)
    if waveform.ndim == 1:
        waveform = waveform[np.newaxis, :]
    else:
        waveform = waveform.T

    # Prepare audio for Pyannote
    audio = {
        "waveform": torch.from_numpy(waveform),
        "sample_rate": sample_rate
    }

    # Run speaker diarization
    diarization = pipeline(audio).speaker_diarization

    segments = []

    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "start": round(turn.start, 2),
            "end": round(turn.end, 2),
            "speaker": speaker
        })

    return {
        "filename": filename,
        "segments": segments
    }
