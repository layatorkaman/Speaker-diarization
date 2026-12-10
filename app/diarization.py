
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def diarize_audio(file_path: Path, pipeline) -> list[dict]:
    """
    Run speaker diarization on an audio file.
    """

    # Read audio file
    try:
        waveform, sample_rate = sf.read(
            str(file_path),
            dtype="float32"
        )

    except Exception as e:
        raise ValueError(
            f"Invalid or corrupted audio file: {e}"
        )
    if waveform.size == 0:
        raise ValueError("Audio file contains no audio data")

    # Convert shape to (channels, samples)
    if waveform.ndim == 1:
        waveform = waveform[np.newaxis, :]
    else:
        waveform = waveform.T

    # Prepare audio for Pyannote
    audio = {
        "waveform": torch.from_numpy(waveform),
        "sample_rate": sample_rate
    }

    # Run diarization
    diarization = pipeline(audio).speaker_diarization

    # Extract speaker segments
    segments = []

    for turn, _, speaker in diarization.itertracks(
        yield_label=True
    ):
        segments.append({
            "start": round(turn.start, 2),
            "end": round(turn.end, 2),
            "speaker": speaker
        })

    return segments
