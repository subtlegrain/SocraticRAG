"""Paper import: arXiv parsing, metadata, SSRF-safe downloads, page rendering."""

import socket
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from socraticrag.deps import UploadError
from socraticrag.ingest import sources
from socraticrag.ingest.sources import download_pdf, fetch_paper, parse_arxiv_id
from tests.conftest import SAMPLE_PDF, upload_sample

PDF = SAMPLE_PDF.read_bytes()
ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>
<title>LoRA: Low-Rank
  Adaptation</title><summary> We propose LoRA. </summary>
<author><name>Edward Hu</name></author><author><name>Yelong Shen</name></author>
</entry></feed>"""


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("2106.09685", "2106.09685"),
        ("arXiv:2106.09685v2", "2106.09685v2"),
        ("https://arxiv.org/abs/2106.09685", "2106.09685"),
        ("https://arxiv.org/pdf/2106.09685v1.pdf", "2106.09685v1"),
        ("http://export.arxiv.org/abs/hep-th/9901001", "hep-th/9901001"),
        ("https://example.org/paper.pdf", None),
        ("not a reference", None),
    ],
)
def test_parse_arxiv_id(ref: str, expected: str | None) -> None:
    assert parse_arxiv_id(ref) == expected


@pytest.fixture
def public_dns(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    table = {
        "arxiv.org": "151.101.1.42",
        "export.arxiv.org": "151.101.1.42",
        "example.org": "93.184.215.14",
    }

    def fake(host: str, *a: Any, **k: Any) -> list[Any]:
        if host not in table:
            raise socket.gaierror("unknown")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (table[host], 443))]

    monkeypatch.setattr(sources.socket, "getaddrinfo", fake)
    return table


def _client(routes: dict[str, httpx.Response]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        # Downloads connect to the pinned IP; the Host header carries the real name.
        host = request.headers.get("host", request.url.host)
        key = f"{request.url.scheme}://{host}{request.url.path}"
        return routes.get(key, httpx.Response(404))

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_arxiv_import_gets_metadata_and_pdf(public_dns: dict[str, str]) -> None:
    client = _client(
        {
            "https://export.arxiv.org/api/query": httpx.Response(200, content=ATOM),
            "https://arxiv.org/pdf/2106.09685": httpx.Response(200, content=PDF),
        }
    )
    paper = fetch_paper("arXiv:2106.09685", 10_000_000, client)
    assert paper.title == "LoRA: Low-Rank Adaptation"
    assert paper.authors == ["Edward Hu", "Yelong Shen"]
    assert paper.abstract == "We propose LoRA."
    assert paper.source_url == "https://arxiv.org/abs/2106.09685" and paper.data == PDF


def test_unknown_arxiv_id(public_dns: dict[str, str]) -> None:
    empty = b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    client = _client({"https://export.arxiv.org/api/query": httpx.Response(200, content=empty)})
    with pytest.raises(UploadError, match="no paper") as info:
        fetch_paper("2101.00001", 10_000_000, client)
    assert info.value.status_code == 404


def test_rejects_http_credentials_ports_and_private_hosts(
    public_dns: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client({})
    for url in (
        "http://example.org/a.pdf",
        "https://user:pw@example.org/a.pdf",
        "https://example.org:8443/a.pdf",
        "file:///etc/passwd",
    ):
        with pytest.raises(UploadError):
            download_pdf(url, 1000, client)
    public_dns["internal.example"] = "10.0.0.5"
    public_dns["meta.example"] = "169.254.169.254"
    public_dns["local.example"] = "127.0.0.1"
    for host in ("internal.example", "meta.example", "local.example"):
        with pytest.raises(UploadError, match="private or internal"):
            download_pdf(f"https://{host}/a.pdf", 1000, client)


def test_redirect_to_private_address_is_blocked(public_dns: dict[str, str]) -> None:
    public_dns["evil.example"] = "192.168.1.1"
    client = _client(
        {
            "https://example.org/a.pdf": httpx.Response(
                302, headers={"location": "https://evil.example/x"}
            )
        }
    )
    with pytest.raises(UploadError, match="private or internal"):
        download_pdf("https://example.org/a.pdf", 10_000_000, client)


def test_size_cap_and_pdf_check(public_dns: dict[str, str]) -> None:
    client = _client(
        {
            "https://example.org/big.pdf": httpx.Response(200, content=b"%PDF-" + b"0" * 5000),
            "https://example.org/page.html": httpx.Response(200, content=b"<html>"),
        }
    )
    with pytest.raises(UploadError, match="too large"):
        download_pdf("https://example.org/big.pdf", 1000, client)
    with pytest.raises(UploadError, match="not point to a PDF"):
        download_pdf("https://example.org/page.html", 1000, client)


def test_import_endpoint_ingests_with_arxiv_title(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from socraticrag import api
    from socraticrag.ingest.sources import FetchedPaper

    monkeypatch.setattr(
        api,
        "fetch_paper",
        lambda ref, cap: FetchedPaper(
            PDF, "x.pdf", "https://arxiv.org/abs/1", "Real Title", ["A. B."]
        ),
    )
    paper = client.post("/papers/import", json={"reference": "1234.56789"}).json()
    paper = client.get(f"/papers/{paper['id']}").json()
    assert paper["status"] == "ready"
    assert paper["title"] == "Real Title" and paper["authors"] == ["A. B."]
    assert paper["source_url"] == "https://arxiv.org/abs/1"


def test_page_image_with_highlight(client: TestClient) -> None:
    paper_id = upload_sample(client)
    hit = client.get(f"/papers/{paper_id}/search", params={"q": "masking decoder"}).json()[0]
    plain = client.get(f"/papers/{paper_id}/pages/{hit['page']}/image")
    marked = client.get(
        f"/papers/{paper_id}/pages/{hit['page']}/image", params={"highlight": hit["chunk_id"]}
    )
    assert plain.status_code == marked.status_code == 200
    assert plain.content.startswith(b"\x89PNG") and plain.content != marked.content
    assert client.get(f"/papers/{paper_id}/pages/99/image").status_code == 404


@pytest.mark.parametrize(
    "address",
    [
        "64:ff9b::a9fe:a9fe",
        "64:ff9b::7f00:1",
        "::127.0.0.1",
        "::ffff:10.0.0.1",
        "fec0::1",
        "fe80::1",
    ],
)
def test_ipv6_forms_of_internal_addresses_are_rejected(address: str) -> None:
    import ipaddress

    from socraticrag.ingest.sources import is_public_address

    assert not is_public_address(ipaddress.ip_address(address))
    assert is_public_address(ipaddress.ip_address("64:ff9b::5db8:d70e"))  # NAT64 of a public IPv4


def test_download_connects_to_checked_ip_with_real_host(public_dns: dict[str, str]) -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(
            host=request.url.host,
            header=request.headers["host"],
            sni=request.extensions.get("sni_hostname"),
        )
        return httpx.Response(200, content=PDF)

    download_pdf(
        "https://example.org/a.pdf",
        10_000_000,
        httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert seen == {"host": "93.184.215.14", "header": "example.org", "sni": "example.org"}


def test_slow_drip_download_hits_deadline(
    public_dns: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = iter([0.0, *[10.0 * i for i in range(1, 100)]])
    monkeypatch.setattr(sources.time, "monotonic", lambda: next(clock))

    def drip() -> Any:
        yield from (b"%PDF-" if i == 0 else b"0" for i in range(50))

    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=drip()))
    )
    with pytest.raises(UploadError, match="too long"):
        download_pdf("https://example.org/a.pdf", 10_000_000, client)


def test_malformed_link_is_a_client_error() -> None:
    with pytest.raises(UploadError, match="Malformed"):
        download_pdf("https://example.org:99999/a.pdf", 1000, httpx.Client())


def test_giant_page_renders_at_bounded_size(tmp_path: Any) -> None:
    import pymupdf

    from socraticrag.ingest.pages import render_page

    doc = pymupdf.open()
    doc.new_page(width=14400, height=14400)
    path = tmp_path / "giant.pdf"
    doc.save(path)
    png = render_page(path, 1)
    width = int.from_bytes(png[16:20], "big")
    assert width <= 2000
