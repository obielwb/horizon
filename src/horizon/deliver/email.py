"""Email delivery through Resend, with a dry-run mode that only writes a preview."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import resend
import structlog

log = structlog.get_logger(__name__)

_EMAIL = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class DeliveryResult:
    sent: bool
    message_id: str | None = None
    preview_path: Path | None = None
    error: str | None = None


def validate_recipients(to: list[str]) -> list[str]:
    """Return the trimmed recipient list, or raise ValueError if any address is invalid."""
    cleaned = [addr.strip() for addr in to]
    if not cleaned:
        raise ValueError("refusing to send: the recipient list is empty")
    invalid = [addr for addr in cleaned if not _EMAIL.fullmatch(addr)]
    if invalid:
        raise ValueError(f"invalid recipient address(es): {', '.join(invalid)}")
    return cleaned


class EmailSender:
    """Sends a report email. Dry-run is the default: nothing leaves the machine."""

    def __init__(self, api_key: str | None, from_addr: str) -> None:
        self.api_key = api_key
        self.from_addr = from_addr

    def send(
        self,
        *,
        to: list[str],
        subject: str,
        html: str,
        text: str,
        dry_run: bool = True,
        out_path: Path | None = None,
    ) -> DeliveryResult:
        """Send (or preview) one email.

        Raises ValueError for an empty or invalid recipient list, before anything
        else happens. Provider failures are returned in ``DeliveryResult.error``.
        """
        recipients = validate_recipients(to)
        if dry_run:
            return self._preview(recipients, subject, html, out_path)
        if not self.api_key:
            return DeliveryResult(sent=False, error="RESEND_API_KEY is not set")
        return self._send(recipients, subject, html, text)

    def _preview(
        self, to: list[str], subject: str, html: str, out_path: Path | None
    ) -> DeliveryResult:
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(html, encoding="utf-8")
        log.info("email.dry_run", to=to, subject=subject, preview=str(out_path or ""))
        return DeliveryResult(sent=False, preview_path=out_path)

    def _send(self, to: list[str], subject: str, html: str, text: str) -> DeliveryResult:
        resend.api_key = self.api_key
        params: dict[str, Any] = {
            "from": self.from_addr,
            "to": to,
            "subject": subject,
            "html": html,
            "text": text,
        }
        try:
            response = resend.Emails.send(params)  # type: ignore[arg-type]
        except Exception as exc:  # provider SDK raises many types; report, never crash
            log.warning("email.failed", error=str(exc))
            return DeliveryResult(sent=False, error=f"{type(exc).__name__}: {exc}")
        message_id = _message_id(response)
        log.info("email.sent", to=to, message_id=message_id)
        return DeliveryResult(sent=True, message_id=message_id)


def _message_id(response: object) -> str | None:
    if isinstance(response, dict):
        value = response.get("id")
        return str(value) if value is not None else None
    value = getattr(response, "id", None)
    return str(value) if value is not None else None
