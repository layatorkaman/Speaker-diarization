
import pytest
from fastapi.testclient import TestClient

import app.main as main


@pytest.fixture
def client(monkeypatch, tmp_path):
    # Prevent loading the real AI model during tests
    monkeypatch.setattr(main, "load_model", lambda: None)

    # Store test uploads in a temporary directory
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)

    with TestClient(main.app) as test_client:
        yield test_client


def test_home(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Speaker Diarization API is running"
    }


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_upload_wav(client, tmp_path):
    response = client.post(
        "/upload",
        files={"file": ("meeting.wav", b"fake wav data", "audio/wav")}
    )

    assert response.status_code == 200
    assert response.json()["message"] == "File uploaded successfully"

    saved_filename = response.json()["saved_filename"]
    assert (tmp_path / saved_filename).exists()


def test_upload_invalid_format(client):
    response = client.post(
        "/upload",
        files={"file": ("document.txt", b"some text", "text/plain")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only WAV files are supported"


def test_upload_empty_file(client):
    response = client.post(
        "/upload",
        files={"file": ("empty.wav", b"", "audio/wav")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty"

def test_diarize_file_not_found(client):
    response = client.post("/diarize/missing.wav")

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Audio file not found"
    }


def test_diarize_success(client, tmp_path, monkeypatch):
    # Create a fake audio file
    file_path = tmp_path / "meeting.wav"
    file_path.write_bytes(b"fake audio")

    # Mock diarization function
    monkeypatch.setattr(
        main,
        "diarize_audio",
        lambda file_path, pipeline: [
            {
                "start": 0.5,
                "end": 2.3,
                "speaker": "SPEAKER_00"
            }
        ]
    )

    response = client.post("/diarize/meeting.wav")

    assert response.status_code == 200
    assert response.json() == {
        "filename": "meeting.wav",
        "segments": [
            {
                "start": 0.5,
                "end": 2.3,
                "speaker": "SPEAKER_00"
            }
        ]
    }
def test_diarize_internal_error(client, tmp_path, monkeypatch):
    file_path = tmp_path / "meeting.wav"
    file_path.write_bytes(b"fake audio")

    def raise_error(file_path, pipeline):
        raise RuntimeError("Unexpected error")

    monkeypatch.setattr(main, "diarize_audio", raise_error)

    response = client.post("/diarize/meeting.wav")

    assert response.status_code == 500
    assert response.json() == {
        "detail": "An error occurred during audio processing"
    }