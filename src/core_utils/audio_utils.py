import logging
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from core_utils.constants import SAMPLE_RATE

logger = logging.getLogger(__name__)


def check_audio_devices() -> bool:
    """Check if audio I/O devices are available."""
    try:
        sd.query_devices(kind="input")
        sd.query_devices(kind="output")
        logger.info("Found audio I/O devices.")
    except (sd.PortAudioError, ValueError):
        logger.error("Audio I/O devices are not available.")
        return False
    return True


def play_file(path: Path) -> None:
    """
    Play audiofile.

    Args:
        path (Path): Path to the audio file to play.
    """
    data, rate = sf.read(path, always_2d=True)
    try:
        sd.play(data, rate)
        sd.wait()
    finally:
        sd.stop()


def record_answer(path: Path) -> None:
    """
    Record an answer.

    Args:
        path (Path): Path to the recorded file.
    """
    frames: list[np.ndarray] = []

    def callback(indata, frames_count, time, status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        print("● Recording! Press Enter to stop recording...")
        logger.info("Recording an answer.")
        input()

    audio = np.concatenate(frames) if frames else np.zeros((0, 1), dtype="float32")
    sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
    logger.info(f"Successfully recorded an answer to {path}.")

    duration = len(audio) / SAMPLE_RATE
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if duration < 1:
        print("Recording is too short.")
    elif duration > 45:
        print("Recording is too long.")
    elif peak < 0.005:
        print("Recording is too quiet. Please check the microphone settings.")
    else:
        print(f"Recorded {duration:.1f} s.")
