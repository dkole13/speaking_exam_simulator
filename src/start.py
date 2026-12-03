import glob
import sqlite3 as sl

from nemo.utils.nemo_logging import Logger

from asr import get_pauses
from core_utils.constants import ANSWERS_DIR, DB_PATH
from core_utils.logging_config import setup_logging
from core_utils.timestamps import ASRTimestampsTypes
from scripts.create_db import create_db
from src.asr.transcript import ASRModule
from src.llm.generation import generate_feedback


def select_sample_tasks():
    """Select first task for each task type for demo."""
    conn = sl.connect(DB_PATH)
    transcripts_repetition = conn.execute(
        "SELECT transcription FROM audio_files WHERE (id_task_type=0 AND id_group=1)"
    ).fetchall()
    transcripts_interview = conn.execute(
        "SELECT transcription FROM audio_files WHERE (id_task_type=1 AND id_group=1)"
    ).fetchall()
    conn.close()
    return {"repetition": transcripts_repetition, "interview": transcripts_interview}


if __name__ == "__main__":
    setup_logging()
    nemo_logger = Logger()
    nemo_logger.remove_stream_handlers()

    if not DB_PATH.exists():
        create_db()

    samples = select_sample_tasks()
    repetition_tasks = samples["repetition"]
    interview_tasks = samples["interview"]

    repetition_audios = glob.glob(str(ANSWERS_DIR / "0.*.wav"))
    interview_audios = glob.glob(str(ANSWERS_DIR / "1.*.wav"))

    asr = ASRModule()
    timestamp_type = ASRTimestampsTypes.FULL_TEXT

    repetition_formatted_tasks = []
    for i, (audio, task) in enumerate(zip(repetition_audios, repetition_tasks, strict=False)):
        transcript = asr.transcribe(audio_path=audio, timestamp_type=timestamp_type)
        pause_metrics = get_pauses(transcript, format_output=False)
        repetition_formatted_tasks.append({
            "answer_id": i + 1,
            "db_task": task[0],
            "answer_text": transcript,
            "pauses": pause_metrics
        })

    interview_formatted_tasks = []
    for i, (audio, task) in enumerate(zip(interview_audios, interview_tasks, strict=False)):
        transcript = asr.transcribe(audio_path=audio, timestamp_type=timestamp_type)
        pause_metrics = get_pauses(transcript, format_output=False)
        interview_formatted_tasks.append({
            "answer_id": i + 1,
            "db_task": task[0],
            "answer_text": transcript,
            "pauses": pause_metrics
        })

    repetition_feedback = generate_feedback("repetition", repetition_formatted_tasks)
    interview_feedback = generate_feedback("interview", interview_formatted_tasks)

    print(repetition_feedback)
    print(interview_feedback)
