# ruff: disable [E402]
import argparse
import json
import sys
from pathlib import Path

src_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(src_dir))

from random import choice

from nemo.utils.nemo_logging import Logger
from tqdm import tqdm

from src.asr import ASRModule, get_pauses
from src.core_utils.audio_utils import check_audio_devices, play_file, record_answer
from src.core_utils.constants import ANSWERS_DIR, DB_PATH
from src.core_utils.logging_config import setup_logging
from src.core_utils.timestamps import ASRTimestampsTypes
from src.db import Task, fetch_available_groups, fetch_tasks
from src.llm.generation import generate_feedback

# ruff: enable [E402]


def setup():
    """Set up logging and ensure the database."""
    print("Setting up...")
    setup_logging()
    nemo_logger = Logger()
    nemo_logger.remove_stream_handlers()

    if not check_audio_devices():
        raise IOError("Input / Output device(s) are not available. Please check the permissions.")

    if not DB_PATH.exists():
        raise FileNotFoundError("Database file does not exist. Please run scripts/create_db.py to create.")

    if not ANSWERS_DIR.exists():
        ANSWERS_DIR.mkdir(exist_ok=True)


def parse_args():
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("task_type", choices=["repetition", "interview"])
    parser.add_argument("--raw-output", action="store_true")
    parser.add_argument("--output-task-transcript", action="store_true")
    parser.add_argument("--output-answer-transcript", action="store_true")
    return parser.parse_args()


def randomize_group(available_groups: list[int]) -> int:
    """
    Get a random task group ID.

    Args:
        available_groups (list[int]): List of available group IDs.
    Returns:
        int: Random group ID.
    """
    return choice(available_groups)


def exam(task_list: list[Task]) -> list[Path | str]:
    """
    Play task recordings and record answers.

    Args:
        task_list (list[Task]): List of tasks.
    Returns:
        List of paths to recorded answers.
    """
    answers_paths = []
    for task_id, task in enumerate(task_list):
        print(f"Playing {task_type} task #{task_id + 1}...")
        play_file(task.audio_path)
        task_full_id = task.audio_path.stem
        print(ANSWERS_DIR / task_full_id)
        answer_path = ANSWERS_DIR / f"{task_full_id}.wav"
        record_answer(answer_path)
        answers_paths.append(answer_path)
    return answers_paths


def feedback_factory(task_list: list[Task], answer_path_list: list[Path | str], task_type: str):
    """
    Transcribe answers and generate feedback.

    Args:
        task_list (list[Task]): List of tasks.
        answer_path_list (list[Path | str]): List of paths to answers.
        task_type (str): Task type (repetition / interview).
    """
    asr = ASRModule()
    timestamp_type = ASRTimestampsTypes.FULL_TEXT

    formatted_answers = []
    for i, (task, answer_path) in tqdm(
        enumerate(zip(task_list, answer_path_list, strict=True)), desc="Transcribing your answers"
    ):
        answer_transcript = asr.transcribe(answer_path, timestamp_type)
        pause_metrics = get_pauses(answer_transcript, format_output=False)
        formatted_answers.append(
            {"answer_id": i + 1, "db_task": task.transcript, "answer_text": answer_transcript, "pauses": pause_metrics}
        )

    print("Generating feedback...")
    return generate_feedback(task_type, formatted_answers)


if __name__ == "__main__":
    setup()
    args = parse_args()

    task_type = args.task_type
    group_id = randomize_group(fetch_available_groups(task_type))
    tasks = fetch_tasks(task_type, group_id)
    input("Successfully collected tasks. Press Enter to start.")
    answers_paths = exam(tasks)
    print()
    print("You answers are recorded successfully. Please wait for the feedback, it might take a few minutes.")
    feedback = json.loads(feedback_factory(tasks, answers_paths, task_type))
    print("Feedback generated!")
    print()

    if args.raw_output:
        print(feedback)
    else:
        for i, answer in enumerate(feedback["answers"]):
            print(f"Task #{i + 1}:")

            if args.output_task_transcript:
                print(f"    Task: {answer['db_task']}")
            if args.output_answer_transcript:
                print(f"    Your answer: {answer['student_answer']}")

            print(f"    Score: {answer['answer_score']}")
            print("    Criteria:")
            if not answer["criteria"]:
                print("      Criteria not available.")
            else:
                for criterion, value in answer["criteria"].items():
                    print(f"    - {criterion}: {value['comment']}")
        print(f"Total score: {feedback['total_score']} / {feedback['max_score']}")
