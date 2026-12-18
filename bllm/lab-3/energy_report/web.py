import ipaddress
import re
import socket
from datetime import date, datetime
from urllib.parse import urljoin, urlsplit

import httpx
import trafilatura
from ddgs import DDGS
from ddgs.exceptions import DDGSException


SEARCH_BACKEND = "yahoo"


class SearchUnavailable(RuntimeError):
    """The search service could not provide a response."""


def search_pages(query):
    try:
        results = DDGS(timeout=12).text(query, backend=SEARCH_BACKEND, max_results=6)
    except DDGSException as error:
        if str(error) == "No results found.":
            return []
        raise SearchUnavailable(f"Search is unavailable through the {SEARCH_BACKEND} backend.") from error
    return [{"title": result["title"], "url": result["href"], "snippet": result["body"]} for result in results]


def public_url(url):
    parsed = urlsplit(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Provide a public HTTP or HTTPS URL.")
    addresses = socket.getaddrinfo(parsed.hostname, parsed.port, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(info[4][0]).is_global for info in addresses):
        raise ValueError("Page retrieval is limited to public hosts.")


def publication_date(document, text):
    if match := re.search(r"(?:Date of publication|Pierwsza publikacja):\s*\|?\s*(\d{2}\.\d{2}\.\d{4})", text, re.I):
        try:
            return datetime.strptime(match[1], "%d.%m.%Y").date().isoformat()
        except ValueError:
            pass
    if document is None:
        return None
    body = " ".join(" ".join(document.xpath("//body//text()[not(ancestor::style or ancestor::script)]")).split())
    if match := re.search(r"\bPublished on (\d{1,2})(?:st|nd|rd|th)? (?:of )?([A-Za-z]+ \d{4})\b", body, re.I):
        try:
            return datetime.strptime(f"{match[1]} {match[2]}", "%d %B %Y").date().isoformat()
        except ValueError:
            pass
    timestamps = document.xpath('//time[@datetime and not(@itemprop="dateModified")]/@datetime')
    if len(timestamps) == 1 and re.match(r"\d{4}-\d{2}-\d{2}", timestamps[0]):
        try:
            return date.fromisoformat(timestamps[0][:10]).isoformat()
        except ValueError:
            pass
    dates = set()
    for metadata in document.xpath('//script[@type="application/ld+json"]/text()'):
        dates.update(re.findall(r'"datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})', metadata))
    if not dates:
        dates.update(s[:10] for s in document.xpath(
            '//meta[@property="article:published_time" or @itemprop="datePublished"]/@content'
        ))
    if len(dates) == 1:
        try:
            return date.fromisoformat(dates.pop()).isoformat()
        except ValueError:
            pass
    return None


def passages(text):
    sentences = re.split(r"\n+|(?<=[.!?])\s+(?=[A-ZА-ЯЁ0-9])", text)
    return [s.strip() for s in sentences if 5 <= len(s.split()) <= 25 and s.strip().endswith((".", "!", "?"))]


def extract_page(url):
    with httpx.Client(timeout=12, follow_redirects=False, trust_env=False) as client:
        for _ in range(5):
            public_url(url)
            with client.stream("GET", url, headers={"Accept": "text/html, application/xhtml+xml"}) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                if "html" not in response.headers.get("content-type", "").casefold():
                    raise ValueError("The page did not return HTML.")
                content = bytearray()
                for chunk in response.iter_bytes():
                    content.extend(chunk)
                    if len(content) > 3_000_000:
                        raise ValueError("The page exceeds the retrieval size limit.")
                url = str(getattr(response, "url", url))
                break
        else:
            raise ValueError("The page exceeded the redirect limit.")
    document = trafilatura.load_html(bytes(content))
    extracted = trafilatura.bare_extraction(
        bytes(content), url=url, with_metadata=True, include_comments=False,
    )
    if extracted is None or not extracted.text or len(extracted.text.strip()) < 80:
        raise ValueError("The page did not provide readable article text.")
    title = (extracted.title or "").strip()
    if title.casefold() in {"radware page", "access denied", "just a moment..."}:
        raise ValueError("The page returned an access challenge instead of an article.")
    return {
        "url": url, "title": title or urlsplit(url).hostname,
        "published_on": publication_date(document, extracted.text), "text": extracted.text[:9000],
    }
