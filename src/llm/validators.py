"""Parse model output and validate feedback structure and consistency."""

import json
import logging
import re

from pydantic import ValidationError

from core_utils.constants import (
    ANSWERS_PER_TASK,
    INTERVIEW,
    MAX_TASK_SCORE,
    REPETITION,
    SUPPORTED_TASK_TYPES,
)
from llm.exceptions import OutputValidationError
from llm.schemas import AnswerFeedback, FeedbackResponse, TaskAnswer

logger = logging.getLogger(__name__)


def extract_json(text: str) -> dict | None:
    """
    Parse raw JSON, tolerating accidental Markdown fences or surrounding text.

    Args:
        text: Raw text returned by the model.

    Returns:
        The parsed JSON value, expected to be a dictionary.

    Raises:
        OutputValidationError: If initial parsing fails and no brace-delimited
        JSON object can be found, or if the extracted substring is invalid JSON.
    """
    logger.info("Extracting JSON from model output.")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.info("Direct JSON parsing failed. Trying to extract a JSON object.")
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            logger.warning("Model output does not contain a JSON object.")
            raise OutputValidationError("Model output does not contain a JSON object.") from None
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            logger.error("Could not parse JSON from model output: %s", exc)
            raise OutputValidationError(f"Could not parse JSON from model output: {exc}") from exc
    if not isinstance(data, dict):
        logger.warning("Model output is not a JSON object.")
        raise OutputValidationError("Model output must be a JSON object.")
    logger.info("JSON extracted successfully.")
    return data


def _normalize_task_type(task_type: str) -> str:
    """
    Normalize and validate the task type.

    Args:
        task_type: Task type as a string or Enum value.

    Returns:
        Normalized task type string.

    Raises:
        OutputValidationError: If the task type is unsupported.
    """
    if task_type not in SUPPORTED_TASK_TYPES:
        logger.warning("Unsupported task type: %s.", task_type)
        raise OutputValidationError(f"Unsupported task type: {task_type}.")
    return task_type


def _parse_feedback(data: dict, task_type: str) -> FeedbackResponse:
    """
    Validate the structure of the generated feedback.

    Args:
        data: Parsed JSON object returned by the model.
        task_type: Task type of user answer.

    Returns:
        Validated FeedbackResponse instance.

    Raises:
        OutputValidationError: If the data does not match the schema.
    """
    try:
        data = data.copy()
        answers = data.get("answers")
        if not isinstance(answers, list):
            logger.warning("Feedback does not contain a valid answers list.")
            raise OutputValidationError("Feedback must contain an answers list.")
        data["total_score"] = sum(answer.get("answer_score", 0) for answer in answers if isinstance(answer, dict))
        data["max_score"] = MAX_TASK_SCORE[REPETITION] if task_type == REPETITION else MAX_TASK_SCORE[INTERVIEW]
        result = FeedbackResponse.model_validate(data)
        logger.info("Feedback schema validated successfully: %d answers.", len(result.answers))
        return result
    except ValidationError as exc:
        logger.error("Feedback schema validation failed: %s", exc)
        raise OutputValidationError(f"Feedback schema validation failed: {exc}") from exc


def _validate_task_type(result: FeedbackResponse, expected_task_type: str) -> None:
    """
    Check whether the generated feedback has the expected task type.

    Args:
        result: Validated feedback response.
        expected_task_type: Expected task type.

    Raises:
        OutputValidationError: If the task types do not match.
    """
    actual_task_type = result.task_type

    if actual_task_type != expected_task_type:
        logger.warning("Wrong task_type: expected %s, got %s.", expected_task_type, actual_task_type)
        raise OutputValidationError(f"Wrong task_type: expected {expected_task_type}, got {actual_task_type}.")


def _validate_answer_count(
    result: FeedbackResponse, expected_task_type: str, expected_count: int | None = None
) -> None:
    """
    Check the number of answers in the generated feedback.

    Args:
        result: Validated feedback response.
        expected_count: Expected number of answers in the generated feedback.
        expected_task_type: Task type determining the required count.

    Raises:
        OutputValidationError: If the number of answers is incorrect.
    """
    if expected_count is None:
        expected_count = ANSWERS_PER_TASK[expected_task_type]
    actual_count = len(result.answers)
    if actual_count != expected_count:
        logger.warning("Incorrect number of answers: expected %s, got %s.", expected_count, actual_count)
        raise OutputValidationError(f"Incorrect number of answers: expected {expected_count}, got {actual_count}.")
    logger.info("Task type validated: %s.", expected_task_type)


def _validate_source_answers(result: FeedbackResponse, expected_answers: list[TaskAnswer]) -> None:
    """
    Compare generated feedback with the original input answers.

    Checks the number of answers, their identifiers, source tasks,
    and ASR transcriptions. The original order must be preserved.

    Args:
        result: Validated feedback response.
        expected_answers: Original answers supplied to the model.

    Raises:
        OutputValidationError: If the input count or any answer data
            differs from the generated feedback.
    """
    for generated, source in zip(result.answers, expected_answers, strict=True):
        _validate_single_answer(generated, source)
    logger.info("Source answers consistency validated.")


def _validate_single_answer(generated: AnswerFeedback, source: TaskAnswer) -> None:
    """
    Compare one generated answer with its original input.

    Args:
        generated: Generated AnswerFeedback instance.
        source: Original answer dictionary.

    Raises:
        OutputValidationError: If the answer ID, db_task,
            or student transcription does not match.
    """
    source_id = source.get("answer_id")
    source_task = source.get("db_task")
    source_text = source.get("answer_text", "")

    if generated.answer_id != source_id:
        logger.warning("Answer ID mismatch: expected %s, got %s.", source_id, generated.answer_id)
        raise OutputValidationError(f"Answer ID mismatch: expected {source_id}, got {generated.answer_id}.")

    if generated.db_task != source_task:
        logger.warning("db_task mismatch for answer %s.", source_id)
        raise OutputValidationError(f"db_task mismatch for answer {source_id}.")

    if generated.student_answer != source_text:
        logger.warning("student_answer mismatch for answer %s.", source_id)
        raise OutputValidationError(f"student_answer mismatch for answer {source_id}.")

    logger.info("Answer %s consistency validated.", source_id)


def validate_feedback(
    raw_text: str,
    expected_task_type: str,
    expected_answers: list[TaskAnswer] | None = None,
) -> FeedbackResponse:
    """
    Parse and validate the complete feedback returned by the model.

    Args:
        raw_text: Raw feedback text returned by the model.
        expected_task_type: Expected task type.
        expected_answers: Optional original answers used for consistency
            checks. Each dictionary contains answer_id, db_task,
            and answer_text.

    Returns:
        Parsed and validated FeedbackResponse instance.

    Raises:
        OutputValidationError: If JSON parsing, schema validation,
            task type, answer count, or source consistency
            checks fail.
    """
    logger.info(
        "Starting feedback validation for task type '%s' and answer '%s'.", expected_task_type, expected_answers
    )
    task_type = _normalize_task_type(expected_task_type)
    data = extract_json(raw_text)
    result = _parse_feedback(data, task_type)

    _validate_task_type(result, task_type)
    expected_count = len(expected_answers) if expected_answers is not None else None
    _validate_answer_count(result, task_type, expected_count)

    if expected_answers is not None:
        _validate_source_answers(result, expected_answers)

    logger.info(
        "Feedback validation completed successfully: task_type=%s, answers=%d, total_score=%d/%d.",
        task_type,
        len(result.answers),
        result.total_score,
        result.max_score,
    )
    return result
