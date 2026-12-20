import logging
import sqlite3 as sl
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import List

from core_utils.constants import CORPUS_DIR, DB_PATH, SUPPORTED_TASK_TYPES

logger = logging.getLogger(__name__)


@dataclass
class Task:
    """
    Represents a task fetched from the database.

    Attributes:
        transcript: Task transcript.
        audio_path: Full path to task audio file.
    """

    transcript: str
    audio_path: Path


def fetch_tasks(task_type: str, group_id: int) -> List[Task]:
    """
    Fetch particular tasks from the database.

    Args:
        task_type (str): The type of task to fetch.
        group_id (int): The group id of the task to fetch.
    Returns:
        List[Task]: A list of tasks (transcript, relative path only) fetched from the database.
    """
    if task_type not in SUPPORTED_TASK_TYPES:
        logger.error(f"Task type {task_type} not supported.")
        raise ValueError(f"Task type {task_type} not supported.")

    type_id = SUPPORTED_TASK_TYPES.index(task_type)

    with closing(sl.connect(DB_PATH)) as conn:
        rows = conn.execute(
            "SELECT transcription, audio_path FROM audio_files WHERE (id_task_type=? AND id_group=?)",
            (type_id, group_id),
        ).fetchall()
    logger.info(f"Successfully fetched {len(rows)} {task_type} tasks from group {group_id}.")
    return [
        Task(transcript=row[0], audio_path=CORPUS_DIR / str(type_id) / str(group_id) / f"{row[1]}.wav") for row in rows
    ]


def fetch_available_groups(task_type: str) -> List[int]:
    """
    Fetch available group ids for a particular task type.

    Args:
         task_type: The type of task to fetch ('interview' or 'repetition' are supported).
    Returns:
        List[int]: A list of group ids.
    """
    if task_type not in SUPPORTED_TASK_TYPES:
        logger.error(f"Task type {task_type} not supported.")
        raise ValueError(f"Task type {task_type} not supported.")

    type_id = SUPPORTED_TASK_TYPES.index(task_type)

    with closing(sl.connect(DB_PATH)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT id_group FROM audio_files WHERE id_task_type = ? ORDER BY id_group",
            (type_id,),
        ).fetchall()
    return [row[0] for row in rows]
