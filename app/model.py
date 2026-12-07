
import torch
from pyannote.audio import Pipeline

MODEL_NAME = "pyannote/speaker-diarization-community-1"

pipeline = None


def load_model():
    global pipeline

    if pipeline is None:
        # pipeline = Pipeline.from_pretrained(MODEL_NAME)
        pipeline = Pipeline.from_pretrained(MODEL_NAME, token=True)

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        pipeline.to(device)

        print(f"Pyannote model loaded on {device}")

    return pipeline
