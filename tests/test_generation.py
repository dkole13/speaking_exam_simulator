# ruff: disable [E402]
import argparse
import json
import sys
from pathlib import Path

src_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(src_dir))

from typing import cast
from unittest.mock import MagicMock, patch

import pytest

from src.core_utils.constants import INTERVIEW
from src.llm.generation import _call_model, generate_feedback, _enforce_empty_answer_scores
from src.llm.schemas import TaskAnswer, FeedbackResponse, AnswerFeedback


@pytest.fixture
def mock_model():
    """Patch get_model() with mock."""
    with patch("src.llm.generation.get_model") as mock_get:
        model = MagicMock()
        model.create_chat_completion.return_value = {
            "choices": [{"message": {"content": "feedback content"}}]
        }
        mock_get.return_value = model
        yield model


@pytest.fixture
def mock_settings():
    with patch("src.llm.config.settings") as s:
        s.temperature = 0.2
        s.top_k = 50
        s.top_p = 0.9
        s.max_tokens = 2048
        yield s


@pytest.fixture
def sample_answers() -> list[TaskAnswer]:
    return cast(
        list[TaskAnswer],
        [
            TaskAnswer(answer_id=1, db_task="hello world", answer_text="hello word"),
            TaskAnswer(answer_id=2, db_task="foo bar", answer_text="foo bar"),
        ],
    )


@pytest.fixture
def wrong_feedback_empty_answers() -> FeedbackResponse:
    return FeedbackResponse(
        task_type="repetition",
        answers=[
            AnswerFeedback(
                answer_id=1,
                db_task="hello world",
                answer_text="bruh",
                answer_score=4,
                criteria={"smth": "good pronunciation"},
            ),
            AnswerFeedback(
                answer_id=2,
                db_task="foo bar",
                answer_text="",
                answer_score=5,
                criteria={"smth": "good job"},
            ),
        ],
        total_score=9,
        max_score=35,
    )


@pytest.fixture
def feedback_empty_answers() -> FeedbackResponse:
    return FeedbackResponse(
        task_type="repetition",
        answers=[
            AnswerFeedback(
                answer_id=1,
                db_task="hello world",
                answer_text="",
                answer_score=0,
                criteria={},
            ),
            AnswerFeedback(
                answer_id=2,
                db_task="foo bar",
                answer_text="",
                answer_score=0,
                criteria={},
            )
        ],
        total_score=0,
        max_score=35,
    )


@pytest.fixture
def empty_answers() -> list[TaskAnswer]:
    return cast(
        list[TaskAnswer],
        [
            TaskAnswer(answer_id=1, db_task="hello world", answer_text=""),
            TaskAnswer(answer_id=2, db_task="foo bar", answer_text=""),
        ],
    )


def test_returns_stripped_content(mock_model, mock_settings):
    result = _call_model([{"role": "user", "content": "hi"}])
    assert result == "feedback content"


def test_should_validate_model_output(mock_model, mock_settings, sample_answers):
    task_type = INTERVIEW
    request_mock = MagicMock()
    request_mock.task_type = task_type
    request_mock.answers = sample_answers
    feedback_response = MagicMock()
    feedback_response.answers = [
        AnswerFeedback(
            answer_id=ans.answer_id,
            db_task=ans.db_task,
            answer_text=ans.answer_text,
            answer_score=2,
            criteria={},
        )
        for ans in sample_answers
    ]

    with patch("src.llm.generation.FeedbackRequest", return_value=request_mock), \
            patch("src.llm.generation.build_messages",
                  return_value=[{"role": "user", "content": "p"}]), \
            patch("src.llm.generation.validate_feedback",
                  return_value=feedback_response) as mock_validate:
        generate_feedback(request_mock.task_type, request_mock.answers)

    mock_validate.assert_called_once_with(
        raw_text="feedback content",
        expected_task_type=request_mock.task_type,
        expected_answers=request_mock.answers,
    )


def test_enforce_empty_answer_scores(feedback_empty_answers,
                                     empty_answers,
                                     wrong_feedback_empty_answers):
    result = _enforce_empty_answer_scores(wrong_feedback_empty_answers, empty_answers)
    assert result == feedback_empty_answers
