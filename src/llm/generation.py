"""Generate and validate LLM feedback for submitted answers."""

import json
import logging

from src.asr import count_wer
from src.core_utils.constants import INTERVIEW, MAX_TASK_SCORE, REPETITION
from src.llm.config import settings
from src.llm.exceptions import GenerationError
from src.llm.model import get_model
from src.llm.prompts import build_messages
from src.llm.schemas import AnswerFeedback, FeedbackRequest, FeedbackResponse, TaskAnswer, TaskType
from src.llm.validators import validate_feedback

logger = logging.getLogger(__name__)


def _call_model(messages: list[dict[str, str]]) -> str:
    """
    Generate a response using the configured language model.

    Args:
        messages: Chat messages containing roles and content.

    Returns:
        The generated message content with leading and trailing whitespace
        removed.
    """
    logger.debug("Sending request to LLM.")

    try:
        response = get_model().create_chat_completion(
            messages=messages,
            temperature=settings.temperature,
            top_k=settings.top_k,
            top_p=settings.top_p,
            max_tokens=settings.max_tokens,
            response_format={"type": "json_object"},
        )
        finish_reason = response["choices"][0].get("finish_reason")
        logger.info("LLM finish reason: %s", finish_reason)
        if finish_reason == "length":
            logger.warning("LLM response was truncated due to token limit.")

        content = response["choices"][0]["message"]["content"]
        if not content:
            raise GenerationError("The model returned an empty response.")
        logger.debug("LLM response received successfully.")
        return content.strip()

    except GenerationError as err:
        logger.exception("LLM generation failed.")
        raise GenerationError("LLM feedback generation failed.") from err


def _enforce_empty_answer_scores(
    feedback: FeedbackResponse,
    source_answers: list[TaskAnswer],
) -> FeedbackResponse:
    """
    Assign zero scores to answers with empty ASR transcripts.

    Args:
        feedback: Generated and validated feedback.
        source_answers: Original answers containing ASR transcripts.

    Returns:
        Feedback with zero scores for empty answers
        and a recalculated total score.
    """
    generated_answers = {answer.answer_id: answer for answer in feedback.answers}
    answer_feedbacks = []

    for source in source_answers:
        answer_id = source.answer_id
        answer_text = source.answer_text

        if not answer_text.strip():
            answer_feedbacks.append(
                AnswerFeedback(
                    answer_id=answer_id,
                    db_task=source.db_task,
                    answer_text=answer_text,
                    answer_score=0,
                    criteria={},
                )
            )
        else:
            answer_feedbacks.append(generated_answers[answer_id])
    total_score = sum(answer.answer_score for answer in answer_feedbacks)

    return feedback.model_copy(
        update={
            "answers": answer_feedbacks,
            "total_score": total_score,
        }
    )


def _get_validated_feedback(task_type: str, answers: list[TaskAnswer]) -> FeedbackResponse:
    """
    Build prompts and generate feedback for given task type.

    Args:
        task_type: Type of task for which feedback should be generated.
        answers: Submitted answers, represented as a list of TaskAnswers.

    Returns:
        The validated feedback returned by validate_feedback.
    """
    messages = build_messages(task_type=task_type, answers=answers)
    logger.debug("Prompt messages built successfully.")
    logger.info("Messages sent to LLM:\n%s", json.dumps(messages, ensure_ascii=False, indent=2))
    raw_response = _call_model(messages)
    logger.info("Raw LLM response:\n%s", raw_response)
    return validate_feedback(
        raw_text=raw_response,
        expected_task_type=task_type,
        expected_answers=answers,
    )


def generate_feedback(task_type: str, answers: list[TaskAnswer]):
    """
    Generate and validate feedback for the given task type and answers.

    Args:
        task_type: Type of task for which feedback should be generated.
        answers: Submitted answers, represented as a list of TaskAnswers.

    Returns:
        A JSON string representing a FeedbackResponse with per-answer
        feedback, the total score, and the maximum score.

    Raises:
        Exception: Any error raised during generation or validation.
    """
    logger.info("Starting feedback generation: task_type=%s, answers=%d", task_type, len(answers))

    try:
        answers_dicts = [answer.model_dump() for answer in answers]
        request = FeedbackRequest(task_type=TaskType(task_type), answers=answers_dicts)
        normalized_answers = [answer for answer in request.answers]

        answer_feedbacks = []
        if request.task_type == REPETITION:
            for answer in normalized_answers:
                answer_dict = {
                    "answer_id": answer.answer_id,
                    "db_task": answer.db_task,
                    "answer_text": answer.answer_text,
                }
                if not answer_dict["answer_text"].strip():
                    continue
                answer_dict["wer"] = count_wer(
                    hypothesis=answer_dict["answer_text"],
                    reference=answer_dict["db_task"],
                    format_output=False,
                )
                feedback = _get_validated_feedback(task_type=request.task_type, answers=[answer])
                answer_feedbacks.extend(feedback.answers)
        else:
            answer_feedbacks = _get_validated_feedback(task_type=request.task_type, answers=normalized_answers).answers

        total_score = sum(answer.answer_score for answer in answer_feedbacks)
        feedback = FeedbackResponse(
            task_type=request.task_type,
            answers=answer_feedbacks,
            total_score=total_score,
            max_score=MAX_TASK_SCORE[REPETITION] if request.task_type == REPETITION else MAX_TASK_SCORE[INTERVIEW],
        )
        feedback = _enforce_empty_answer_scores(feedback=feedback, source_answers=normalized_answers)
        logger.info("Feedback generated successfully: score=%d/%d", feedback.total_score, feedback.max_score)
        return feedback.model_dump_json(indent=4)

    except Exception:
        logger.exception("Feedback generation failed: task_type=%s", task_type)
        raise
