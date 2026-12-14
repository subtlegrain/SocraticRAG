"""Fetch papers from arXiv or any direct HTTPS PDF link, safely.

arXiv references in every common form resolve to an id; metadata (title,
authors, abstract) comes from the official export API and the PDF from
arxiv.org. Other links are downloaded with server-side request forgery (SSRF)
protections, because the server fetches a URL chosen by a user:

- https only, default port, no credentials in the URL
- every hop's host must resolve only to public addresses (no loopback,
  private, link-local, multicast or reserved ranges); redirects are followed
  manually (max 3) so each hop is checked
- streamed with a hard size cap and a timeout; the body must be a PDF

Remaining risk: DNS rebinding between our check and the connection. Mitigate
at the network layer (egress proxy / firewall) in production.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit

import httpx
from defusedxml import ElementTree

from socraticrag.deps import UploadError

USER_AGENT = "SocraticRAG/0.1 (study tool; +https://github.com/subtlegrain/SocraticRAG)"
PDF_MAGIC = b"%PDF-"
MAX_REDIRECTS = 3
TIMEOUT = httpx.Timeout(30.0, connect=10.0)

_NEW_ID = r"\d{4}\.\d{4,5}(v\d+)?"
_OLD_ID = r"[a-z\-]+(\.[A-Z]{2})?/\d{7}(v\d+)?"
_ARXIV = re.compile(
    rf"^\s*(?:arxiv:\s*|https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/)?"
    rf"(?P<id>{_NEW_ID}|{_OLD_ID})(?:\.pdf)?/?\s*$",
    re.IGNORECASE,
)
_ATOM = {"a": "http://www.w3.org/2005/Atom"}


@dataclass(frozen=True)
class FetchedPaper:
    """A downloaded PDF and what we know about it.

    Attributes:
        data: PDF bytes.
        filename: Suggested file name.
        source_url: Where it came from.
        title: Title from the source's metadata, if any.
        authors: Author names, if known.
        abstract: Abstract, if known.
    """

    data: bytes
    filename: str
    source_url: str
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    abstract: str | None = None


def parse_arxiv_id(reference: str) -> str | None:
    """Extract an arXiv id from an id, `arXiv:` reference or arxiv.org URL.

    Args:
        reference: User input.

    Returns:
        The id (e.g. `2106.09685v2`, `hep-th/9901001`), or None if it is not arXiv.
    """
    match = _ARXIV.match(reference)
    return match.group("id") if match else None


def _public_host(host: str) -> None:
    """Raise unless every address `host` resolves to is public."""
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise UploadError(f"Cannot resolve {host}") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global or address.is_multicast:
            raise UploadError("Links to private or internal addresses are not allowed")


def _check_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise UploadError("Only https:// links are supported")
    if parts.username or parts.password or parts.port not in (None, 443):
        raise UploadError("Links with credentials or custom ports are not allowed")
    _public_host(parts.hostname)


def download_pdf(url: str, max_bytes: int, client: httpx.Client | None = None) -> bytes:
    """Download a PDF from a public HTTPS URL with SSRF protections.

    Args:
        url: Link to a PDF.
        max_bytes: Size cap.
        client: Optional preconfigured client (tests inject a mock transport).

    Returns:
        PDF bytes.

    Raises:
        UploadError: Disallowed URL, too many redirects, too large, or not a PDF.
    """
    own = client is None
    http = client or httpx.Client(timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})
    try:
        for _ in range(MAX_REDIRECTS + 1):
            _check_url(url)
            with http.stream("GET", url, follow_redirects=False) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers.get("location", ""))
                    continue
                if response.status_code != 200:
                    raise UploadError(f"Download failed ({response.status_code})")
                data = bytearray()
                for part in response.iter_bytes():
                    data.extend(part)
                    if len(data) > max_bytes:
                        raise UploadError("Linked file is too large", status_code=413)
            if not bytes(data[:5]) == PDF_MAGIC:
                raise UploadError("The link does not point to a PDF", status_code=415)
            return bytes(data)
        raise UploadError("Too many redirects")
    except httpx.HTTPError as exc:
        raise UploadError(f"Download failed: {type(exc).__name__}") from exc
    finally:
        if own:
            http.close()


def arxiv_metadata(arxiv_id: str, client: httpx.Client | None = None) -> dict[str, object]:
    """Title, authors and abstract from the arXiv export API.

    Args:
        arxiv_id: arXiv id.
        client: Optional preconfigured client.

    Returns:
        Metadata dict (empty if arXiv does not know the id).
    """
    own = client is None
    http = client or httpx.Client(timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})
    try:
        response = http.get("https://export.arxiv.org/api/query", params={"id_list": arxiv_id})
        response.raise_for_status()
        entry = ElementTree.fromstring(response.content).find("a:entry", _ATOM)
        if entry is None or entry.find("a:title", _ATOM) is None:
            return {}

        def text(tag: str) -> str:
            node = entry.find(tag, _ATOM)
            return " ".join((node.text or "").split()) if node is not None else ""

        return {
            "title": text("a:title") or None,
            "abstract": text("a:summary") or None,
            "authors": [
                " ".join((n.text or "").split()) for n in entry.findall("a:author/a:name", _ATOM)
            ],
        }
    except httpx.HTTPError as exc:
        raise UploadError(f"arXiv lookup failed: {type(exc).__name__}") from exc
    finally:
        if own:
            http.close()


def fetch_paper(reference: str, max_bytes: int, client: httpx.Client | None = None) -> FetchedPaper:
    """Resolve an arXiv reference or direct PDF link and download it.

    Args:
        reference: arXiv id/URL or https PDF link.
        max_bytes: Size cap.
        client: Optional preconfigured client.

    Returns:
        The downloaded paper.

    Raises:
        UploadError: Unknown arXiv id, disallowed link, or download problem.
    """
    if arxiv_id := parse_arxiv_id(reference):
        meta = arxiv_metadata(arxiv_id, client)
        if not meta:
            raise UploadError(f"arXiv has no paper {arxiv_id}", status_code=404)
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        authors = meta.get("authors")
        return FetchedPaper(
            data=download_pdf(url, max_bytes, client),
            filename=f"{arxiv_id.replace('/', '_')}.pdf",
            source_url=f"https://arxiv.org/abs/{arxiv_id}",
            title=str(meta["title"]) if meta.get("title") else None,
            authors=[str(a) for a in authors] if isinstance(authors, list) else [],
            abstract=str(meta["abstract"]) if meta.get("abstract") else None,
        )
    url = reference.strip()
    name = urlsplit(url).path.rsplit("/", 1)[-1] or "linked.pdf"
    return FetchedPaper(
        data=download_pdf(url, max_bytes, client),
        filename=name if name.lower().endswith(".pdf") else f"{name}.pdf",
        source_url=url,
    )


if __name__ == "__main__":
    for ref in ("2106.09685", "arXiv:1706.03762v7", "https://arxiv.org/abs/hep-th/9901001", "x"):
        print(ref, "->", parse_arxiv_id(ref))
