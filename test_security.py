"""Регрессионные тесты защитных проверок."""

from __future__ import annotations

import ipaddress
import logging
import socket

import pytest

import main


@pytest.fixture
def settings() -> main.Settings:
    """Возвращает тестовые настройки без чтения внешнего окружения."""
    return main.Settings(_env_file=None)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "data:text/plain,hello",
        "https://user:pass@example.com/",
        "https://example.com:8443/",
        "https://localhost/",
        "https://metadata.google.internal/",
        "https://example.local/",
        "https://127.0.0.1/",
        "https://169.254.169.254/latest/meta-data/",
    ],
)
def test_rejects_unsafe_urls(url: str, settings: main.Settings) -> None:
    """Запрещённые схемы, адреса, userinfo и порты отклоняются."""
    with pytest.raises(main.InvalidURLError):
        main.validate_url(url, settings)


def test_rejects_dns_resolving_to_private_ip(
    monkeypatch: pytest.MonkeyPatch, settings: main.Settings
) -> None:
    """Публично выглядящее имя с private DNS-ответом отклоняется."""
    def fake_getaddrinfo(*args: object, **kwargs: object) -> list[tuple]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 443))]

    monkeypatch.setattr(main.socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(main.InvalidURLError):
        main.validate_url("https://attacker.example/path", settings)


def test_redirect_to_http_is_rejected(settings: main.Settings) -> None:
    """HTTP Location не проходит проверку до перехода."""
    with pytest.raises(main.InvalidURLError):
        main.validate_redirect_location(
            "https://example.com/start", "http://127.0.0.1/admin", settings
        )


def test_parse_broken_llm_json_raises() -> None:
    """Повреждённый JSON модели превращается в LLMError."""
    with pytest.raises(main.LLMError):
        main.parse_summary("{not-json")


def test_url_log_masking_removes_query_and_fragment() -> None:
    """Секретные параметры и fragment отсутствуют в логируемом URL."""
    masked = main.mask_url("https://example.com/path?token=secret&key=abc#frag")
    assert masked == "https://example.com/path"
    assert "secret" not in masked
    assert "abc" not in masked


def test_private_ip_classifier() -> None:
    """Проверяются типичные частные и metadata-адреса."""
    assert main.is_forbidden_ip(ipaddress.ip_address("127.0.0.1"))
    assert main.is_forbidden_ip(ipaddress.ip_address("169.254.169.254"))
    assert main.is_forbidden_ip(ipaddress.ip_address("fc00::1"))
