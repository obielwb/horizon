from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import resend

from horizon.deliver.email import DeliveryResult, EmailSender, validate_recipients

HTML = "<html><body><p>Report</p></body></html>"


class FakeEmails:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.api_key_at_call: str | None = None
        self._response = response if response is not None else {"id": "msg_123"}
        self._error = error

    def send(self, params: dict[str, Any]) -> Any:
        self.api_key_at_call = resend.api_key
        self.calls.append(params)
        if self._error:
            raise self._error
        return self._response


@pytest.fixture
def fake_emails(monkeypatch: pytest.MonkeyPatch) -> FakeEmails:
    fake = FakeEmails()
    monkeypatch.setattr(resend.Emails, "send", fake.send)
    monkeypatch.setattr(resend, "api_key", None)
    return fake


def _send(sender: EmailSender, **kwargs: Any) -> DeliveryResult:
    defaults: dict[str, Any] = {
        "to": ["team@horizon.example"],
        "subject": "Horizon report",
        "html": HTML,
        "text": "Report",
    }
    return sender.send(**{**defaults, **kwargs})


def test_dry_run_writes_preview_and_does_not_call_resend(
    tmp_path: Path, fake_emails: FakeEmails
) -> None:
    preview = tmp_path / "run" / "email_preview.html"
    result = _send(EmailSender("re_key", "Horizon <bot@horizon.example>"), out_path=preview)

    assert result == DeliveryResult(sent=False, preview_path=preview)
    assert preview.read_text() == HTML
    assert fake_emails.calls == []


def test_dry_run_is_the_default_even_with_a_key(fake_emails: FakeEmails) -> None:
    result = _send(EmailSender("re_key", "bot@horizon.example"))
    assert not result.sent
    assert result.preview_path is None
    assert fake_emails.calls == []


def test_real_send_calls_resend_with_params(fake_emails: FakeEmails) -> None:
    sender = EmailSender("re_key", "Horizon <bot@horizon.example>")
    result = _send(sender, to=[" a@horizon.example ", "b@horizon.example"], dry_run=False)

    assert result == DeliveryResult(sent=True, message_id="msg_123")
    assert fake_emails.api_key_at_call == "re_key"
    assert fake_emails.calls == [
        {
            "from": "Horizon <bot@horizon.example>",
            "to": ["a@horizon.example", "b@horizon.example"],
            "subject": "Horizon report",
            "html": HTML,
            "text": "Report",
        }
    ]


def test_real_send_without_key_reports_error(fake_emails: FakeEmails) -> None:
    result = _send(EmailSender(None, "bot@horizon.example"), dry_run=False)
    assert result.sent is False
    assert result.error == "RESEND_API_KEY is not set"
    assert fake_emails.calls == []


def test_provider_error_is_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeEmails(error=RuntimeError("domain not verified"))
    monkeypatch.setattr(resend.Emails, "send", fake.send)

    result = _send(EmailSender("re_key", "bot@horizon.example"), dry_run=False)

    assert result.sent is False
    assert result.message_id is None
    assert result.error == "RuntimeError: domain not verified"


@pytest.mark.parametrize(
    "to",
    [
        [],
        ["not-an-email"],
        ["a@b"],
        ["team@horizon.example", "two@@horizon.example"],
        ["Team <team@horizon.example>"],
        ["team@horizon.example\nBcc: x@evil.example"],
    ],
)
def test_invalid_recipients_are_refused_before_anything_happens(
    to: list[str], tmp_path: Path, fake_emails: FakeEmails
) -> None:
    preview = tmp_path / "preview.html"
    with pytest.raises(ValueError):
        _send(EmailSender("re_key", "bot@horizon.example"), to=to, out_path=preview)
    assert not preview.exists()
    assert fake_emails.calls == []


def test_validate_recipients_trims_valid_addresses() -> None:
    assert validate_recipients([" ana.souza+horizon@pampa.example "]) == [
        "ana.souza+horizon@pampa.example"
    ]
