import torch
from pyannote.audio import Pipeline
from app.config import MODEL_NAME, HF_TOKEN


pipeline = None


def load_model():
    global pipeline

    if pipeline is None:
        pipeline = Pipeline.from_pretrained(
            MODEL_NAME,
            token=HF_TOKEN if HF_TOKEN else True
        )

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        pipeline.to(device)

        print(f"Pyannote model loaded on {device}")

    return pipeline