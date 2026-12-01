"""URL helpers shared by entity resolution and confidence scoring."""

from __future__ import annotations

from urllib.parse import urlsplit

import tldextract

# Offline: use the public suffix snapshot bundled with tldextract instead of
# downloading the list at first use (tests and the demo run without network).
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())

# Sites that host pages *about* many companies. A link to one of them is never
# a company's own website, so it must not become an entity key.
AGGREGATOR_DOMAINS = frozenset(
    {
        "angel.co",
        "bloomberg.com",
        "crunchbase.com",
        "dealroom.co",
        "facebook.com",
        "github.com",
        "glassdoor.com",
        "google.com",
        "instagram.com",
        "linkedin.com",
        "medium.com",
        "techcrunch.com",
        "tiktok.com",
        "twitter.com",
        "wellfound.com",
        "wikipedia.org",
        "x.com",
        "youtube.com",
    }
)


def registered_domain(url: str) -> str | None:
    """``https://blog.acme.com.br/x`` -> ``acme.com.br``; ``None`` if no host.

    Hosts outside the public suffix list (reserved TLDs such as ``.example``,
    used by the offline demo, or intranet names) fall back to their last two
    labels instead of being treated as domain-less.
    """
    host = urlsplit(url if "//" in url else f"//{url}").hostname
    if not host:
        return None
    parts = _EXTRACT(host)
    if parts.suffix and parts.domain:
        return f"{parts.domain}.{parts.suffix}"
    labels = host.removeprefix("www.").split(".")
    return ".".join(labels[-2:]) if len(labels) >= 2 else None


def company_domain(url: str | None) -> str | None:
    """The registered domain of ``url`` if it can be a company's own site."""
    if not url:
        return None
    domain = registered_domain(url)
    return None if domain is None or domain in AGGREGATOR_DOMAINS else domain
