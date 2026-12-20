import logging
from functools import lru_cache
from pathlib import Path

import torch
from numpy import isnan, mean

from core_utils.constants import VAD_THRESHOLD

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_pauses(audio_path: Path | str, pause_threshold=VAD_THRESHOLD, format_output=True):
    """
    Get pauses in an audio input.

    Args:
        audio_path (str): Path to audio file.
        pause_threshold (float, int): Pause threshold. Defaults to VAD_THRESHOLD from core_utils.constants.
        format_output (bool): Specify if the output has to be formatted.
    """
    torch.set_num_threads(1)

    model, utils = torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad")
    (get_speech_timestamps, _, read_audio, _, _) = utils

    audio = read_audio(str(audio_path))
    speech_timestamps = get_speech_timestamps(audio, model, return_seconds=True)

    try:
        end = speech_timestamps[0]["end"]
        pauses = []
        for timestamp in speech_timestamps[1:]:
            start = timestamp["start"]
            pause = start - end
            end = timestamp["end"]
            pauses.append(pause)

        filtered_pauses = [p for p in pauses if p >= pause_threshold]

        if not format_output:
            pauses_mean = mean(pauses)
            filtered_pauses_mean = mean(filtered_pauses)
            return {
                "pauses": pauses,
                "filtered_pauses": filtered_pauses,
                "mean_pause_len": 0 if isnan(pauses_mean) else pauses_mean,
                "mean_filtered_pause_len": 0 if isnan(filtered_pauses) else filtered_pauses_mean,
            }

        return f"""Паузы: {filtered_pauses}. Средняя длина пауз больше {pause_threshold}: {mean(filtered_pauses)}."""

    except IndexError:
        logger.error(f"Recorded audio seems to have no speech content (path: {audio_path}).")
        return {
            "pauses": 0,
            "filtered_pauses": 0,
            "mean_pause_len": 0,
            "mean_filtered_pause_len": 0,
        }
