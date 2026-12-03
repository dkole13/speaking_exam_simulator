"""Generate and validate LLM feedback for submitted answers."""

import logging
from typing import Any

from asr import count_wer
from core_utils.constants import REPETITION
from llm.config import settings
from llm.exceptions import GenerationError
from llm.model import get_model
from llm.prompts import build_messages
from llm.schemas import FeedbackRequest, TaskAnswer, FeedbackResponse
from llm.validators import validate_feedback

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

    except GenerationError:
        logger.exception("LLM generation failed.")
        raise GenerationError("LLM feedback generation failed.")


def _enforce_empty_answer_scores(
    feedback: FeedbackResponse,
    source_answers: list[dict[str, Any]],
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
    empty_answer_ids = {answer["answer_id"] for answer in source_answers if not answer["answer_text"].strip()}

    updated_answers = [answer.model_copy(update={"answer_score": 0}) if answer.answer_id in empty_answer_ids
                       else answer for answer in feedback.answers]

    total_score = sum(answer.answer_score for answer in updated_answers)

    return feedback.model_copy(
        update={
            "answers": updated_answers,
            "total_score": total_score,
        }
    )


def generate_feedback(task_type: str, answers: list[TaskAnswer]):
    """
    Generate and validate feedback for the given task type and answers.

    Args:
        task_type: Type of task for which feedback should be generated.
        answers: Submitted answers, represented as dictionaries.

    Returns:
        The validated feedback returned by validate_feedback.
    """
    logger.info("Starting feedback generation: task_type=%s, answers=%d",task_type, len(answers))

    try:
        request = FeedbackRequest(task_type=task_type, answers=answers)
        normalized_answers = [answer.model_dump() for answer in request.answers]

        answer_feedbacks = []
        if request.task_type == REPETITION:
            for answer in normalized_answers:
                answer["wer"] = count_wer(
                    hypothesis=answer["answer_text"],
                    reference=answer["db_task"],
                    format_output=False,
                )
                messages = build_messages(task_type=request.task_type, answers=[answer])
                logger.debug("Prompt messages built for repetition answer_id=%s.",answer["answer_id"])
                raw_response = _call_model(messages)
                feedback = validate_feedback(
                    raw_text=raw_response,
                    expected_task_type=request.task_type,
                    expected_answers=[answer],
                )
                answer_feedbacks.extend(feedback.answers)
        else:
            messages = build_messages(task_type=request.task_type, answers=normalized_answers,)
            logger.debug("Prompt messages built successfully.")
            raw_response = _call_model(messages)
            feedback = validate_feedback(
                raw_text=raw_response,
                expected_task_type=request.task_type,
                expected_answers=normalized_answers,
            )
            answer_feedbacks = feedback.answers

        total_score = sum(answer.answer_score for answer in answer_feedbacks)
        feedback = FeedbackResponse(
            task_type=request.task_type,
            answers=answer_feedbacks,
            total_score=total_score,
            max_score=len(answer_feedbacks) * 5,
        )
        feedback = _enforce_empty_answer_scores(feedback=feedback, source_answers=normalized_answers)
        logger.info("Feedback generated successfully: score=%d/%d",feedback.total_score, feedback.max_score)
        return feedback

    except Exception:
        logger.exception("Feedback generation failed: task_type=%s", task_type)
        raise
