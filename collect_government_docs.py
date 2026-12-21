"""Download PDF attachments linked from government.ru's public documents archive."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import IO
from urllib.error import URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen


DEFAULT_START_URL = "http://government.ru/docs/"
USER_AGENT = "zakupki-ml-document-collector/0.1 (academic research; polite scraper)"
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
ARTICLE_PATH = re.compile(r"^/docs/(\d+)/?$")


@dataclass
class ListingItem:
    article_url: str
    title: str
    lead: str = ""
    date: str = ""


class DocsListingParser(HTMLParser):
    """Extract article links and pagination from a /docs/ listing response."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[ListingItem] = []
        self.next_page: str | None = None
        self._active_item: ListingItem | None = None
        self._active_text: str | None = None
        self._text_parts: list[str] = []
        self._last_date = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())

        next_page = attributes.get("data-next-page-url")
        if next_page and "page=" in next_page and self.next_page is None:
            self.next_page = next_page

        if tag == "time":
            self._last_date = attributes.get("datetime") or ""

        if tag == "a" and "show-more" in classes:
            self.next_page = self.next_page or attributes.get("href")

        if tag == "a" and "headline__link" in classes:
            href = attributes.get("href")
            if href:
                self._active_item = ListingItem(
                    article_url=urljoin(DEFAULT_START_URL, href),
                    title="",
                    date=self._last_date,
                )
                self._active_text = None
                self._text_parts = []

        if tag == "span" and self._active_item is not None:
            if "headline_title_link" in classes:
                self._active_text = "title"
                self._text_parts = []
            elif "headline_lead" in classes:
                self._active_text = "lead"
                self._text_parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "span" and self._active_text is not None and self._active_item is not None:
            value = " ".join("".join(self._text_parts).split())
            if self._active_text == "title":
                self._active_item.title = value
            else:
                self._active_item.lead = value
            self._active_text = None
            self._text_parts = []

        if tag == "a" and self._active_item is not None:
            if self._active_item.title:
                self.items.append(self._active_item)
            self._active_item = None
            self._active_text = None
            self._text_parts = []

    def handle_data(self, data: str) -> None:
        if self._active_text is not None:
            self._text_parts.append(data)


class ArticleParser(HTMLParser):
    """Extract the article headline and its linked PDF attachments."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.pdf_links: list[dict[str, str]] = []
        self._in_headline = False
        self._headline_depth = 0
        self._active_pdf: dict[str, str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())

        if tag == "h3" and "reader_article_headline" in classes:
            self._in_headline = True
            self._headline_depth = 1
        elif self._in_headline:
            self._headline_depth += 1

        href = attributes.get("href")
        if tag == "a" and href and "entry_file_link" in classes:
            self._active_pdf = {"url": href, "label": ""}

    def handle_endtag(self, tag: str) -> None:
        if self._in_headline:
            self._headline_depth -= 1
            if self._headline_depth <= 0:
                self._in_headline = False

        if tag == "a" and self._active_pdf is not None:
            self._active_pdf["label"] = " ".join(self._active_pdf["label"].split())
            self.pdf_links.append(self._active_pdf)
            self._active_pdf = None

    def handle_data(self, data: str) -> None:
        if self._in_headline:
            self.title_parts.append(data)
        if self._active_pdf is not None:
            self._active_pdf["label"] += data

    @property
    def title(self) -> str:
        return " ".join("".join(self.title_parts).split())


class PoliteFetcher:
    def __init__(self, delay: float, timeout: float) -> None:
        self.delay = delay
        self.timeout = timeout
        self._last_request = 0.0

    def open(self, url: str):
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in {"http", "https"} or not (
            host == "government.ru" or host.endswith(".government.ru")
        ):
            raise ValueError(f"Refusing non-government.ru URL: {url}")

        wait = self.delay - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)

        request = Request(url, headers={"User-Agent": USER_AGENT})
        self._last_request = time.monotonic()
        response = urlopen(request, timeout=self.timeout)
        return response

    def read_text(self, url: str) -> str:
        with self.open(url) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(charset, errors="replace")

    def download_pdf(self, url: str, destination: Path) -> int:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            with self.open(url) as response, temporary.open("wb") as output:
                first_chunk = response.read(8192)
                if not first_chunk.startswith(b"%PDF-"):
                    raise ValueError(f"Response is not a PDF: {url}")
                output.write(first_chunk)
                total = len(first_chunk)
                while chunk := response.read(8192):
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ValueError(f"PDF exceeds {MAX_DOWNLOAD_BYTES} bytes: {url}")
                    output.write(chunk)
            temporary.replace(destination)
            return total
        finally:
            temporary.unlink(missing_ok=True)


def _article_id(url: str) -> str | None:
    return (match.group(1) if (match := ARTICLE_PATH.match(urlsplit(url).path)) else None)


def _is_pdf_link(link: dict[str, str]) -> bool:
    path = urlsplit(link["url"]).path.lower()
    return path.endswith(".pdf") or link["label"].strip().lower() == "pdf"


def _listing_from_html(html: str, page_url: str) -> tuple[list[ListingItem], str | None]:
    parser = DocsListingParser()
    parser.feed(html)
    items: list[ListingItem] = []
    for item in parser.items:
        article_id = _article_id(item.article_url)
        if article_id:
            item.article_url = urljoin(page_url, f"/docs/{article_id}/")
            items.append(item)
    next_page = urljoin(page_url, parser.next_page) if parser.next_page else None
    return items, next_page


def _article_from_html(html: str, article_url: str) -> tuple[str, list[str]]:
    parser = ArticleParser()
    parser.feed(html)
    pdf_urls = [
        urljoin(article_url, link["url"])
        for link in parser.pdf_links
        if _is_pdf_link({**link, "url": urljoin(article_url, link["url"])})
    ]
    return parser.title, list(dict.fromkeys(pdf_urls))


def _write_record(manifest: IO[str], record: dict[str, object]) -> None:
    manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest.flush()


def collect(start_url: str, limit: int, output_dir: Path, delay: float, timeout: float) -> int:
    fetcher = PoliteFetcher(delay=delay, timeout=timeout)
    pdf_dir = output_dir / "pdfs"
    output_dir.mkdir(parents=True, exist_ok=True)
    page_url: str | None = start_url
    seen_pages: set[str] = set()
    seen_articles: set[str] = set()
    documents_with_pdf = 0
    article_attempts = 0

    with (output_dir / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        while page_url and page_url not in seen_pages and documents_with_pdf < limit:
            seen_pages.add(page_url)
            try:
                html = fetcher.read_text(page_url)
            except (URLError, TimeoutError, OSError, ValueError) as error:
                print(f"Listing request failed ({page_url}): {error}", file=sys.stderr)
                break

            items, next_page = _listing_from_html(html, page_url)
            new_items = [item for item in items if item.article_url not in seen_articles]
            seen_articles.update(item.article_url for item in new_items)
            if not new_items:
                break

            for item in new_items:
                if documents_with_pdf >= limit or article_attempts >= max(limit * 5, 200):
                    break
                article_attempts += 1
                article_id = _article_id(item.article_url)
                if article_id is None:
                    continue

                record: dict[str, object] = {
                    **asdict(item),
                    "article_id": article_id,
                    "pdf_urls": [],
                    "pdf_files": [],
                    "status": "error",
                }
                try:
                    article_html = fetcher.read_text(item.article_url)
                    article_title, pdf_urls = _article_from_html(article_html, item.article_url)
                    record["title"] = article_title or item.title
                    record["pdf_urls"] = pdf_urls
                    saved_files: list[str] = []
                    for index, pdf_url in enumerate(pdf_urls, start=1):
                        filename = f"{article_id}.pdf" if index == 1 else f"{article_id}-{index:02d}.pdf"
                        destination = pdf_dir / filename
                        if destination.exists() and destination.stat().st_size >= 5:
                            with destination.open("rb") as existing_pdf:
                                valid_pdf = existing_pdf.read(5).startswith(b"%PDF-")
                        else:
                            valid_pdf = False
                        if not valid_pdf:
                            fetcher.download_pdf(pdf_url, destination)
                        saved_files.append(str(destination.relative_to(output_dir)))
                    record["pdf_files"] = saved_files
                    record["status"] = "downloaded" if saved_files else "no_pdf"
                    if saved_files:
                        documents_with_pdf += 1
                        print(f"[{documents_with_pdf}/{limit}] {record['title']}")
                except (URLError, TimeoutError, OSError, ValueError) as error:
                    record["error"] = str(error)
                    print(f"Article failed ({item.article_url}): {error}", file=sys.stderr)
                finally:
                    _write_record(manifest, record)

            if article_attempts >= max(limit * 5, 200):
                print("Stopped after the safety cap on article requests.", file=sys.stderr)
                break
            page_url = next_page

    print(f"Collected {documents_with_pdf} documents with PDFs; manifest: {output_dir / 'manifest.jsonl'}")
    return documents_with_pdf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-url", default=DEFAULT_START_URL, help="Documents listing URL")
    parser.add_argument("--limit", type=int, default=200, help="Number of articles with PDFs to collect")
    parser.add_argument("--output-dir", type=Path, default=Path("data/government_docs"))
    parser.add_argument("--delay", type=float, default=1.0, help="Minimum delay between HTTP requests")
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-request timeout in seconds")
    args = parser.parse_args()
    if args.limit < 1 or args.delay < 0 or args.timeout <= 0:
        parser.error("--limit and --timeout must be positive; --delay cannot be negative")
    return 0 if collect(args.start_url, args.limit, args.output_dir, args.delay, args.timeout) else 1


if __name__ == "__main__":
    raise SystemExit(main())