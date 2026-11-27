"""``lex fetch``: download source documents and store them as snapshots.

Acts come from Cellar, the Publications Office repository behind EUR-Lex: it serves a
document's Formex XML by content negotiation on its CELEX URL, answering with a 303
redirect to the stored package, a zip of XML files. (EUR-Lex's own HTML pages block
scripted clients.) Guidance documents are PDFs downloaded from the EDPB and Commission
websites; redirects are followed only over HTTPS and only within europa.eu.

The fetcher is deliberately polite: one request at a time, a pause between documents,
an identifying User-Agent, and retries with exponential backoff that honour
``Retry-After``. A download is unpacked and parsed before it replaces a snapshot, so a
broken or unexpected package never reaches the corpus.
"""

import asyncio
import io
import re
import zipfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
import structlog

from lex import __version__
from lex.ingest.snapshots import (
    SnapshotError,
    content_sha256,
    load_snapshot,
    make_entry,
    read_manifest,
    write_manifest,
    write_snapshot,
)
from lex.ingest.sources import Source, parse_source

logger = structlog.get_logger(__name__)

USER_AGENT = f"lex/{__version__} (EU legal text snapshot fetcher; one request at a time)"
CELLAR_HOST = "publications.europa.eu"
# Cellar answers 400 when Accept-Language is missing.
FORMEX_HEADERS = {"Accept": "application/zip;mtype=fmx4", "Accept-Language": "eng"}
PDF_HEADERS = {"Accept": "application/pdf"}
MAX_REDIRECTS = 5
TIMEOUT = httpx.Timeout(30.0)
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 60.0
MAX_PACKAGE_BYTES = 20_000_000
MAX_UNPACKED_BYTES = 50_000_000
_SAFE_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.xml")

Sleep = Callable[[float], Awaitable[None]]


class FetchError(RuntimeError):
    """A source could not be downloaded or its package is not acceptable."""


@dataclass(frozen=True)
class Download:
    resolved_url: str
    files: dict[str, bytes]


FetchStatus = Literal["new", "changed", "unchanged", "restored"]
"""``restored``: the content is unchanged, but the files on disk did not match the manifest."""


@dataclass(frozen=True)
class FetchResult:
    slug: str
    status: FetchStatus
    sha256: str
    files: int


def new_http_client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT, transport=transport
    )


class SourceClient:
    """Downloads sources: Formex packages from Cellar, guidance PDFs from their publishers."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        attempts: int = 4,
        backoff_seconds: float = 1.0,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._http = http
        self._attempts = attempts
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep

    async def download(self, source: Source) -> Download:
        return await (self.pdf(source) if source.format == "pdf" else self.formex(source))

    async def formex(self, source: Source) -> Download:
        """Download and unpack the Formex package of a source."""
        response = await self._get(source.source_url, FORMEX_HEADERS)
        location = response.headers.get("location")
        if response.status_code != httpx.codes.SEE_OTHER or location is None:
            raise FetchError(
                f"{source.celex}: expected a redirect from Cellar, got HTTP {response.status_code}"
            )
        package_url = _cellar_https_url(location)
        response = await self._get(package_url, FORMEX_HEADERS)
        content_type = response.headers.get("content-type", "")
        if response.status_code != httpx.codes.OK or not content_type.startswith("application/zip"):
            raise FetchError(
                f"{source.celex}: expected a zip from {package_url}, "
                f"got HTTP {response.status_code} ({content_type or 'no content type'})"
            )
        return Download(resolved_url=package_url, files=unpack(response.content))

    async def pdf(self, source: Source) -> Download:
        """Download a guidance PDF, following redirects within europa.eu."""
        url = _europa_https_url(source.source_url)
        for _ in range(MAX_REDIRECTS + 1):
            response = await self._get(url, PDF_HEADERS)
            location = response.headers.get("location")
            if not response.is_redirect or location is None:
                break
            url = _europa_https_url(str(response.url.join(location)))
        else:
            raise FetchError(f"{source.slug}: more than {MAX_REDIRECTS} redirects")
        if response.status_code != httpx.codes.OK:
            raise FetchError(f"{source.slug}: GET {url} returned HTTP {response.status_code}")
        if not response.content.startswith(b"%PDF-"):
            raise FetchError(f"{source.slug}: {url} did not return a PDF")
        if len(response.content) > MAX_PACKAGE_BYTES:
            raise FetchError(f"{source.slug}: the PDF exceeds {MAX_PACKAGE_BYTES} bytes")
        return Download(resolved_url=url, files={source.pdf_name: response.content})

    async def _get(self, url: str, headers: dict[str, str]) -> httpx.Response:
        """GET without following redirects, retrying transport errors and transient statuses."""
        for attempt in range(1, self._attempts + 1):
            delay = self._backoff_seconds * 2 ** (attempt - 1)
            try:
                response = await self._http.get(url, headers=headers)
            except httpx.TransportError as error:
                if attempt == self._attempts:
                    raise FetchError(f"GET {url} failed: {error!r}") from error
                logger.warning(
                    "fetch.retry", url=url, attempt=attempt, error=repr(error), delay_s=delay
                )
            else:
                if response.status_code not in RETRY_STATUSES or attempt == self._attempts:
                    return response
                delay = _retry_after(response) or delay
                logger.warning(
                    "fetch.retry",
                    url=url,
                    attempt=attempt,
                    status=response.status_code,
                    delay_s=delay,
                )
            await self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover


def _cellar_https_url(location: str) -> str:
    """Accept redirects only to Cellar itself, and upgrade them to HTTPS.

    Cellar redirects to plain-HTTP URLs, which it also serves over HTTPS.
    """
    parts = urlsplit(location)
    if parts.hostname != CELLAR_HOST or parts.scheme not in ("http", "https"):
        raise FetchError(f"refusing redirect to {location!r}: not {CELLAR_HOST}")
    return urlunsplit(parts._replace(scheme="https"))


def _europa_https_url(url: str) -> str:
    """Accept only HTTPS URLs on europa.eu, where the EU institutions publish."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme != "https" or not (host == "europa.eu" or host.endswith(".europa.eu")):
        raise FetchError(f"refusing to fetch {url!r}: only https on europa.eu is allowed")
    return url


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after", "")
    return min(float(value), MAX_RETRY_AFTER_SECONDS) if value.isdigit() else None


def unpack(package: bytes) -> dict[str, bytes]:
    """Unpack a Formex zip, accepting only a modest number of flat ``.xml`` files."""
    if len(package) > MAX_PACKAGE_BYTES:
        raise FetchError(f"package is {len(package)} bytes; the limit is {MAX_PACKAGE_BYTES}")
    try:
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            members = archive.infolist()
            if sum(member.file_size for member in members) > MAX_UNPACKED_BYTES:
                raise FetchError(f"package unpacks to more than {MAX_UNPACKED_BYTES} bytes")
            for member in members:
                if not _SAFE_FILE_NAME.fullmatch(member.filename):
                    raise FetchError(f"unexpected file in package: {member.filename!r}")
            files = {member.filename: archive.read(member) for member in members}
    except zipfile.BadZipFile as error:
        raise FetchError(f"not a valid zip: {error}") from error
    if not files:
        raise FetchError("package is empty")
    return files


async def fetch_sources(
    sources: list[Source],
    snapshots_dir: Path,
    client: SourceClient,
    *,
    pause_seconds: float = 1.0,
    sleep: Sleep = asyncio.sleep,
) -> list[FetchResult]:
    """Download each source and update its snapshot and the manifest if the content changed."""
    results = []
    for i, source in enumerate(sources):
        if i:
            await sleep(pause_seconds)
        download = await client.download(source)
        results.append(await asyncio.to_thread(store_download, source, download, snapshots_dir))
    return results


def store_download(source: Source, download: Download, snapshots_dir: Path) -> FetchResult:
    """Check that a download parses, then store it as the snapshot if its content changed."""
    try:
        parse_source(source, download.files)
    except ValueError as error:
        error.add_note(f"while checking the download of {source.slug}; snapshot left unchanged")
        raise
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(snapshots_dir)
    sha256 = content_sha256(download.files)
    previous = manifest.get(source.slug)
    status: FetchStatus
    if previous and previous.sha256 == sha256 and previous.celex == source.celex:
        # Same content: keep the manifest entry (and its retrieval date) as it is.
        status = "unchanged" if _snapshot_intact(snapshots_dir, source.slug) else "restored"
        if status == "restored":
            write_snapshot(snapshots_dir, source.slug, download.files)
    else:
        status = "changed" if previous else "new"
        write_snapshot(snapshots_dir, source.slug, download.files)
        manifest[source.slug] = make_entry(
            celex=source.celex,
            source_url=source.source_url,
            resolved_url=download.resolved_url,
            retrieved_at=datetime.now(UTC).replace(microsecond=0),
            files=download.files,
        )
        write_manifest(snapshots_dir, manifest)
    logger.info("fetch.done", slug=source.slug, status=status, sha256=sha256)
    return FetchResult(source.slug, status, sha256, len(download.files))


def _snapshot_intact(snapshots_dir: Path, slug: str) -> bool:
    try:
        load_snapshot(snapshots_dir, slug)
    except SnapshotError:
        return False
    return True
