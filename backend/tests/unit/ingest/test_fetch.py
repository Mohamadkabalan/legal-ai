from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from lex.ingest import fetch
from lex.ingest.fetch import FetchError, SourceClient, fetch_sources, new_http_client, unpack
from lex.ingest.snapshots import read_manifest
from lex.ingest.sources import Source
from tests.unit.ingest.samples import ACT_XML, source, zip_of

CELEX_URL = "https://publications.europa.eu/resource/celex/32024R0001"
PACKAGE_URL = "http://publications.europa.eu/resource/cellar/abc.0001.01/zip"
PACKAGE_HTTPS = PACKAGE_URL.replace("http://", "https://")

Handler = Callable[[httpx.Request], httpx.Response]


def redirect(location: str = PACKAGE_URL) -> httpx.Response:
    return httpx.Response(303, headers={"location": location})


def package(files: dict[str, bytes] | None = None) -> httpx.Response:
    content = zip_of(files if files is not None else {"act.xml": ACT_XML})
    return httpx.Response(
        200, headers={"content-type": "application/zip;charset=UTF-8"}, content=content
    )


class FakeCellar:
    """Serves queued responses per URL and records requests and sleeps."""

    def __init__(self, responses: dict[str, list[httpx.Response | Exception]]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queued = self.responses[str(request.url)]
        answer = queued.pop(0) if len(queued) > 1 else queued[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def client(self, http: httpx.AsyncClient) -> SourceClient:
        return SourceClient(http, sleep=self.sleep)


def serve(
    responses: dict[str, list[httpx.Response | Exception]],
) -> tuple[FakeCellar, httpx.AsyncClient]:
    fake = FakeCellar(responses)
    return fake, new_http_client(httpx.MockTransport(fake.handle))


async def test_downloads_over_https_with_polite_headers() -> None:
    fake, http = serve({CELEX_URL: [redirect()], PACKAGE_HTTPS: [package()]})
    async with http:
        download = await fake.client(http).formex(source())

    assert download.resolved_url == PACKAGE_HTTPS
    assert download.files == {"act.xml": ACT_XML}
    first = fake.requests[0]
    assert first.headers["accept"] == "application/zip;mtype=fmx4"
    assert first.headers["accept-language"] == "eng"
    assert first.headers["user-agent"].startswith("lex/")


async def test_refuses_redirects_away_from_cellar() -> None:
    fake, http = serve({CELEX_URL: [redirect("https://evil.example/zip")]})
    async with http:
        with pytest.raises(FetchError, match="refusing redirect"):
            await fake.client(http).formex(source())


async def test_retries_transient_failures_with_backoff_and_retry_after() -> None:
    busy = httpx.Response(503, headers={"retry-after": "2"})
    throttled = httpx.Response(429, headers={"retry-after": "600"})
    fake, http = serve(
        {
            CELEX_URL: [httpx.ConnectError("refused"), busy, throttled, redirect()],
            PACKAGE_HTTPS: [package()],
        }
    )
    async with http:
        await fake.client(http).formex(source())

    # Exponential backoff for the transport error, then Retry-After (capped at 60 s).
    assert fake.sleeps == [1.0, 2.0, 60.0]


async def test_gives_up_after_the_last_attempt() -> None:
    fake, http = serve({CELEX_URL: [httpx.Response(503)]})
    async with http:
        with pytest.raises(FetchError, match="got HTTP 503"):
            await fake.client(http).formex(source())

    assert fake.sleeps == [1.0, 2.0, 4.0]
    assert len(fake.requests) == 4


async def test_transport_errors_on_every_attempt_raise_fetch_error() -> None:
    fake, http = serve({CELEX_URL: [httpx.ReadTimeout("slow")]})
    async with http:
        with pytest.raises(FetchError, match="ReadTimeout"):
            await fake.client(http).formex(source())


async def test_rejects_a_response_that_is_not_a_zip() -> None:
    page = httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>")
    fake, http = serve({CELEX_URL: [redirect()], PACKAGE_HTTPS: [page]})
    async with http:
        with pytest.raises(FetchError, match="expected a zip"):
            await fake.client(http).formex(source())


@pytest.mark.parametrize("name", ["../evil.xml", "dir/act.xml", "act.exe", ".hidden.xml"])
def test_unpack_accepts_only_flat_xml_files(name: str) -> None:
    with pytest.raises(FetchError, match="unexpected file"):
        unpack(zip_of({name: b"<ACT/>"}))


def test_unpack_rejects_broken_empty_and_oversized_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(FetchError, match="not a valid zip"):
        unpack(b"not a zip")
    with pytest.raises(FetchError, match="empty"):
        unpack(zip_of({}))
    monkeypatch.setattr(fetch, "MAX_UNPACKED_BYTES", 10)
    with pytest.raises(FetchError, match="unpacks to more than 10 bytes"):
        unpack(zip_of({"act.xml": ACT_XML}))


async def test_fetch_sources_stores_new_content_and_skips_unchanged(tmp_path: Path) -> None:
    fake, http = serve({CELEX_URL: [redirect()], PACKAGE_HTTPS: [package()]})
    async with http:
        first = await fetch_sources([source()], tmp_path, fake.client(http))
        manifest_bytes = (tmp_path / "manifest.json").read_bytes()
        second = await fetch_sources([source()], tmp_path, fake.client(http))

    assert [r.status for r in first + second] == ["new", "unchanged"]
    assert (tmp_path / "reg" / "act.xml").read_bytes() == ACT_XML
    assert (tmp_path / "manifest.json").read_bytes() == manifest_bytes
    entry = read_manifest(tmp_path)["reg"]
    assert (entry.celex, entry.resolved_url) == ("32024R0001", PACKAGE_HTTPS)


async def test_fetch_sources_reports_changed_content_and_restores_damaged_files(
    tmp_path: Path,
) -> None:
    changed = ACT_XML.replace(b"lays down rules", b"lays down new rules")
    fake, http = serve(
        {CELEX_URL: [redirect()], PACKAGE_HTTPS: [package(), package({"act.xml": changed})]}
    )
    async with http:
        cellar = fake.client(http)
        await fetch_sources([source()], tmp_path, cellar)
        [result] = await fetch_sources([source()], tmp_path, cellar)
        assert result.status == "changed"
        (tmp_path / "reg" / "act.xml").write_bytes(b"edited by hand")
        [result] = await fetch_sources([source()], tmp_path, cellar)

    assert result.status == "restored"
    assert (tmp_path / "reg" / "act.xml").read_bytes() == changed


async def test_a_download_that_does_not_parse_leaves_the_snapshot_alone(tmp_path: Path) -> None:
    broken = {"act.xml": b"<ACT><ENACTING.TERMS><SURPRISE/></ENACTING.TERMS></ACT>"}
    fake, http = serve({CELEX_URL: [redirect()], PACKAGE_HTTPS: [package(), package(broken)]})
    async with http:
        await fetch_sources([source()], tmp_path, fake.client(http))
        with pytest.raises(ValueError, match="unexpected <SURPRISE>") as caught:
            await fetch_sources([source()], tmp_path, fake.client(http))

    assert "snapshot left unchanged" in caught.value.__notes__[0]
    assert (tmp_path / "reg" / "act.xml").read_bytes() == ACT_XML


async def test_fetch_sources_pauses_between_documents(tmp_path: Path) -> None:
    other = "https://publications.europa.eu/resource/celex/32024R0002"
    fake, http = serve({CELEX_URL: [redirect()], other: [redirect()], PACKAGE_HTTPS: [package()]})
    pauses: list[float] = []

    async def record(seconds: float) -> None:
        pauses.append(seconds)

    async with http:
        sources = [source("one", "32024R0001"), source("two", "32024R0002")]
        await fetch_sources(sources, tmp_path, fake.client(http), pause_seconds=1.5, sleep=record)

    assert pauses == [1.5]
    assert set(read_manifest(tmp_path)) == {"one", "two"}


PDF_URL = "https://ec.europa.eu/newsroom/dae/redirection/document/1"
PDF_FINAL = "https://www.edpb.europa.eu/system/files/guide.pdf"


def pdf_source(url: str = PDF_URL) -> Source:
    return Source.model_validate(
        {
            "slug": "guide",
            "kind": "guidance",
            "regulation": "gdpr",
            "format": "pdf",
            "url": url,
            "title": "A guide",
            "short_title": "Guide",
            "version_date": "2024-01-01",
            "official_url": "https://ec.europa.eu/guide",
            "layout": {"pages": "1", "paragraphs": "dot", "paragraph_count": 1},
        }
    )


async def test_downloads_a_pdf_following_redirects_within_europa_eu() -> None:
    fake, http = serve(
        {
            PDF_URL: [httpx.Response(302, headers={"location": PDF_FINAL})],
            PDF_FINAL: [
                httpx.Response(200, headers={"content-type": "/"}, content=b"%PDF-1.7 ...")
            ],
        }
    )
    async with http:
        download = await fake.client(http).download(pdf_source())

    assert download.resolved_url == PDF_FINAL
    assert download.files == {"guide.pdf": b"%PDF-1.7 ..."}
    assert fake.requests[0].headers["accept"] == "application/pdf"


@pytest.mark.parametrize(
    ("responses", "message"),
    [
        (
            {PDF_URL: [httpx.Response(302, headers={"location": "https://evil.example/a.pdf"})]},
            "only https on europa.eu",
        ),
        (
            {
                PDF_URL: [
                    httpx.Response(302, headers={"location": "http://www.edpb.europa.eu/a.pdf"})
                ]
            },
            "only https on europa.eu",
        ),
        (
            {PDF_URL: [httpx.Response(200, content=b"<html>not a pdf</html>")]},
            "did not return a PDF",
        ),
        ({PDF_URL: [httpx.Response(404)]}, "returned HTTP 404"),
        ({PDF_URL: [httpx.Response(302, headers={"location": PDF_URL})]}, "more than 5 redirects"),
    ],
)
async def test_pdf_downloads_are_checked(
    responses: dict[str, list[httpx.Response | Exception]], message: str
) -> None:
    fake, http = serve(responses)
    async with http:
        with pytest.raises(FetchError, match=message):
            await fake.client(http).download(pdf_source())


async def test_a_pdf_url_off_europa_eu_is_refused_before_any_request() -> None:
    fake, http = serve({})
    async with http:
        with pytest.raises(FetchError, match=r"only https on europa\.eu"):
            await fake.client(http).download(pdf_source("https://example.com/guide.pdf"))
    assert fake.requests == []
