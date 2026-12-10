import pytest
import numpy as np
from unittest.mock import Mock

from app.diarization import diarize_audio


def test_diarize_audio_empty_waveform(tmp_path, monkeypatch):
    file_path = tmp_path / "empty.wav"
    file_path.touch()

    # Simulate an audio file with no samples
    monkeypatch.setattr(
        "app.diarization.sf.read",
        lambda *args, **kwargs: (
            np.array([], dtype="float32"),
            16000
        )
    )

    with pytest.raises(
            ValueError,
            match="Audio file contains no audio data"
    ):
        diarize_audio(file_path, Mock())


def test_diarize_audio_invalid_file(tmp_path):
    file_path = tmp_path / "invalid.wav"
    file_path.write_text("This is not a valid WAV file")

    with pytest.raises(
            ValueError,
            match="Invalid or corrupted audio file"
    ):
        diarize_audio(file_path, Mock())


import soundfile as sf


def test_diarize_audio_success(tmp_path):
    file_path = tmp_path / "meeting.wav"

    # Create a valid WAV file
    audio_data = np.zeros(16000, dtype="float32")
    sf.write(file_path, audio_data, 16000)

    # Create a mock diarization result
    turn = Mock(start=0.5, end=2.3)

    mock_pipeline = Mock()
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = [
        (turn, None, "SPEAKER_00")
    ]

    result = diarize_audio(file_path, mock_pipeline)

    assert result == [
        {
            "start": 0.5,
            "end": 2.3,
            "speaker": "SPEAKER_00"
        }
    ]
