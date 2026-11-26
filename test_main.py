"""Основные тесты моделей, извлечения и форматирования."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

import main


def test_topic_is_stripped_and_validated() -> None:
    """Тема обрезается по краям."""
    value = main.InputModel(url="https://example.com", topic="  климат  ")
    assert value.topic == "климат"


def test_topic_rejects_control_characters() -> None:
    """Управляющие символы в теме отклоняются."""
    with pytest.raises(ValidationError):
        main.InputModel(url="https://example.com", topic="abc\ninject")


def test_summary_result_accepts_valid_payload() -> None:
    """Корректная тематическая выжимка проходит проверку."""
    payload = {
        "found": True,
        "summary": [f"Пункт номер {index}" for index in range(5)],
        "quotes": ["Первая точная цитата", "Вторая точная цитата"],
        "unexpected": "ignored",
    }
    result = main.SummaryResult.model_validate(payload)
    assert result.found is True
    assert len(result.summary) == 5


def test_summary_result_rejects_too_few_points() -> None:
    """Недостаточное число пунктов отклоняется."""
    with pytest.raises(ValidationError):
        main.SummaryResult.model_validate(
            {"found": True, "summary": ["один"], "quotes": ["цитата", "цитата 2"]}
        )


def test_not_found_shape_is_valid() -> None:
    """Для нераскрытой темы принимается стандартный ответ."""
    result = main.parse_summary(
        json.dumps(
            {
                "found": False,
                "summary": ["Тема не раскрыта в источнике"],
                "quotes": [],
            },
            ensure_ascii=False,
        )
    )
    assert result.found is False


def test_trim_respects_sentence_boundary() -> None:
    """Обрезка предпочитает последнюю границу предложения."""
    result = main.trim_at_sentence_boundary("Первое предложение. Второе длинное предложение.", 35)
    assert result == "Первое предложение."
