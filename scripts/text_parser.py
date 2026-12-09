"""SEC 10-K section text extraction (Item 1A Risk Factors, Item 7 MD&A).

Downloads 10-K HTML from EDGAR, strips to plain text, and extracts sections
using a subtitle-gated max-length heuristic.  Designed to run on the full
panel (~6 700 filings).
"""

import re
import time
import warnings

import pandas as pd
import requests
from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from config import SEC_HEADERS, REQUEST_SLEEP, DATA_DIR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MIN_SECTION_WORDS = 200          # below this → stub / cross-reference

# Running page headers/footers inserted by SEC HTML filings
_PAGE_HEADER_RE = re.compile(
    r"(?:^|\n)\s*\d{1,3}\s+Table of Contents\s*(?:\n|$)",
    re.IGNORECASE,
)
# Standalone "Table of Contents" on its own line (no page number)
_TOC_LINE_RE = re.compile(
    r"(?m)^\s*Table of Contents\s*$",
    re.IGNORECASE,
)
# Page footers like "2019 Form 10-K 59", "Annual Report 33"
_PAGE_FOOTER_RE = re.compile(
    r"(?m)^\s*(?:\d{4}\s+)?(?:Form\s+10-K|Annual\s+Report(?:\s+on\s+Form\s+10-K)?)\s+\d{1,3}\s*$",
    re.IGNORECASE,
)

_INLINE_TAGS = frozenset(
    ["span", "a", "b", "i", "em", "strong", "font", "sup", "sub",
     "u", "s", "small", "big", "mark", "abbr", "cite", "code"]
)

# Broad item-number patterns (no subtitle required)
_ITEM_RE: dict[str, re.Pattern] = {
    "1a":  re.compile(r"\bitem\s+1[\s.]*\(?a\)?\.?",  re.IGNORECASE),
    "1b":  re.compile(r"\bitem\s+1[\s.]*\(?b\)?\.?",  re.IGNORECASE),
    "1c":  re.compile(r"\bitem\s+1[\s.]*\(?c\)?\.?",  re.IGNORECASE),
    "2":   re.compile(r"\bitem\s+2\b\.?",          re.IGNORECASE),
    "7":   re.compile(r"\bitem\s+7\b\.?(?![\s.(]*a)", re.IGNORECASE),
    "7a":  re.compile(r"\bitem\s+7[\s.]*\(?a\)?\.?",  re.IGNORECASE),
    "8":   re.compile(r"\bitem\s+8\b\.?",          re.IGNORECASE),
    "9":   re.compile(r"\bitem\s+9\b\.?(?![\s.(]*[ab])", re.IGNORECASE),
    "9a":  re.compile(r"\bitem\s+9[\s.]*\(?a\)?\.?",  re.IGNORECASE),
    "9b":  re.compile(r"\bitem\s+9[\s.]*\(?b\)?\.?",  re.IGNORECASE),
}

# Subtitle keywords expected right after the section header
_SUBTITLE_KW: dict[str, list[str]] = {
    "1a": ["risk"],
    "7":  ["management", "discussion", "md&a"],
}

# Which items terminate each section
_END_ITEMS: dict[str, list[str]] = {
    "1a": ["1b", "1c", "2"],
    "7":  ["7a", "8", "9", "9a", "9b"],
}

# Canonical Item ordering within the 10-K (used for fallback end-boundary)
_ITEM_ORDER = ["1a", "1b", "1c", "2", "7", "7a", "8", "9", "9a", "9b"]

_EXHIBIT_RE = re.compile(r"exhibit\s+\(?(\d+(?:\.\d+)?)\)?", re.IGNORECASE)
_MARKER_CHAR = "\x00"

# Title-only patterns for exhibits (no "Item X" prefix)
# These must match near the START of the element text (first 10 chars)
# to avoid mid-sentence false positives like "see Note 4 to the
# consolidated financial statements".
_TITLE_RE: dict[str, re.Pattern] = {
    "1a":  re.compile(r"\brisk\s+factors\b",                          re.IGNORECASE),
    "1b":  re.compile(r"\bunresolved\s+staff\s+comments\b",           re.IGNORECASE),
    "2":   re.compile(r"\bproperties\b",                              re.IGNORECASE),
    "7":   re.compile(r"\bmanagement.?s?\s+discussion",               re.IGNORECASE),
    "7a":  re.compile(r"\bquantitative\s+and\s+qualitative",          re.IGNORECASE),
    "8":   re.compile(r"\b(?:consolidated\s+)?financial\s+statements"
                      r"|(?:consolidated\s+balance\s+sheets?)"
                      r"|(?:report\s+of\s+independent\s+registered)",
                      re.IGNORECASE),
    "9a":  re.compile(r"\bmanagement.s\s+report\s+on\s+internal\s+control",
                      re.IGNORECASE),
}

# Max words for title-only (t_*) header candidates.  Item-based headers
# use the global 25-word limit from _find_html_headers.
_TITLE_MAX_WORDS = 12

# Section-boundary detection thresholds
_MAX_HEADER_WORDS = 25           # max words for an item-based header candidate
_TITLE_MATCH_OFFSET = 15         # title-only pattern must start within first N chars
_ITEM_END_MIN_DIST = 100         # min chars past start for item-based end markers
_TITLE_END_MIN_DIST = 2000       # min chars past start for title-based end markers
_TOC_PROXIMITY = 300             # char window for neighboring-item TOC detection
_TOC_MIN_NEIGHBORS = 3           # min distinct neighbor items to classify as TOC
_XREF_LOOKBACK = 30              # chars before header to check for cross-ref phrases
_SUBTITLE_WINDOW = 300           # chars after header to search for keywords
_STUB_MAX_WORDS = 500            # max section words to treat as incorporated-ref stub
_MAX_EXHIBIT_TRIES = 3           # cap on exhibit files to attempt per section

# Pre-compiled regexes used inside hot-path functions (avoid recompilation)
_NUM_CELL_RE = re.compile(r"^[\d$€£¥%,.()\-–−\s]+$")
_NUM_CHAR_RE = re.compile(r"[\d$%,.()−–\-]")
_NUM_TOKEN_RE = re.compile(r"^[\d$%,.()\-–−]+$")
_LIKELY_EXHIBIT_RE = re.compile(r'^EX-(13|99(?:\.\d+)?)$')
_XREF_TRAILING_RE = re.compile(
    r'\b(?:see|see\s+also|refer\s+to|as\s+described\s+in|included\s+in)\s*$',
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# SEC EDGAR helpers
# ---------------------------------------------------------------------------

def _build_primary_doc_map(cik: str, include_older: bool = False) -> dict[str, str]:
    """Fetch Submissions API and return {accession_number: primaryDocument}.

    By default only returns the "recent" array (≤1000 filings).
    Set *include_older* to also fetch older filing batches (slower).
    """
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    r = requests.get(url, headers=SEC_HEADERS, timeout=15)
    if r.status_code != 200:
        return {}
    data = r.json()
    filings = data.get("filings", {})
    recent = filings.get("recent", {})
    accns = list(recent.get("accessionNumber", []))
    docs = list(recent.get("primaryDocument", []))

    if include_older:
        for file_entry in filings.get("files", []):
            fname = file_entry.get("name", "")
            if not fname:
                continue
            batch_url = f"https://data.sec.gov/submissions/{fname}"
            br = requests.get(batch_url, headers=SEC_HEADERS, timeout=15)
            time.sleep(REQUEST_SLEEP)
            if br.status_code != 200:
                continue
            batch = br.json()
            accns.extend(batch.get("accessionNumber", []))
            docs.extend(batch.get("primaryDocument", []))

    return dict(zip(accns, docs))


def _download_html(cik: str, accn: str, doc: str) -> str:
    accn_nd = accn.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn_nd}/{doc}"
    r = requests.get(url, headers=SEC_HEADERS, timeout=60)
    r.raise_for_status()
    return r.text


def _fetch_exhibit_map(cik: str, accn: str) -> dict[str, str]:
    """Parse filing index → {exhibit_type: filename}.

    E.g. {'EX-99.1': 'clx-20240630_d2.htm', 'EX-21': 'ex21.htm'}.
    """
    accn_nd = accn.replace("-", "")
    url = (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
           f"{accn_nd}/{accn}-index.htm")
    r = requests.get(url, headers=SEC_HEADERS, timeout=15)
    if r.status_code != 200:
        return {}
    soup = BeautifulSoup(r.text, "html.parser")
    exhibit_map: dict[str, str] = {}
    for row in soup.find_all("tr"):
        cells = row.find_all("td")
        if len(cells) >= 4:
            dtype = cells[3].get_text(strip=True)   # Type column
            doc_cell = cells[2]                      # Document column
            # Prefer the <a> href/text (avoids "iXBRL" annotation)
            link = doc_cell.find("a")
            fname = (link.get("href", link.get_text(strip=True))
                     if link else doc_cell.get_text(strip=True))
            # href may be a relative path — keep just the filename
            fname = fname.rsplit("/", 1)[-1]
            if dtype.startswith("EX-"):
                exhibit_map[dtype] = fname
    return exhibit_map


# ---------------------------------------------------------------------------
# HTML-aware section header detection
# ---------------------------------------------------------------------------

def _has_bold_style(tag) -> bool:
    """True if *tag* or its immediate children have bold styling."""
    if tag.find(["b", "strong"]):
        return True
    for el in [tag] + list(tag.find_all(["span", "font"], recursive=False)):
        style = (el.get("style", "") or "").lower()
        if re.search(r"font-weight:\s*(?:bold|700)", style):
            return True
    return False


def _has_large_font(tag, threshold: float = 12.0) -> bool:
    """True if *tag* or its children use a font-size >= *threshold* pt
    or the legacy HTML <font size> attribute >= 3."""
    for el in [tag] + list(tag.find_all(["span", "font"], recursive=False)):
        style = (el.get("style", "") or "").lower()
        m = re.search(r"font-size:\s*([\d.]+)\s*pt", style)
        if m and float(m.group(1)) >= threshold:
            return True
        size_attr = el.get("size", "")
        if size_attr and str(size_attr).isdigit() and int(size_attr) >= 3:
            return True
    return False


def _find_html_headers(soup) -> dict[str, list]:
    """Detect real section headers in the HTML DOM.

    Matches _ITEM_RE first (plain key like "1a"), then _TITLE_RE (prefixed
    key like "t_1a") so item-based detections take priority over title-only.

    A header must be bold/ALL-CAPS/large-font, ≤25 words, not a TOC link,
    and not a "(Continued)" running header.
    """
    results: dict[str, list] = {}
    for tag in soup.find_all(
        ["p", "div", "td", "h1", "h2", "h3", "h4", "h5", "h6"]
    ):
        txt = " ".join(tag.get_text().split())
        wc = len(txt.split())
        if wc < 2:
            continue
        # If the block is too long, check for a bold leading span that
        # could be an inline section header (common in iXBRL filings).
        if wc > _MAX_HEADER_WORDS:
            first_span = tag.find(["span"], recursive=False)
            if first_span is None:
                continue
            span_txt = " ".join(first_span.get_text().split())
            span_wc = len(span_txt.split())
            if span_wc < 2 or span_wc > _MAX_HEADER_WORDS:
                continue
            if not (_has_bold_style(first_span) or _has_large_font(first_span)):
                continue
            # Use the span text as a potential header; pass the tag for marker
            txt, wc, tag = span_txt, span_wc, first_span
        if re.search(r"\bcontinued\b\s*\)?$", txt, re.IGNORECASE):
            continue
        if not (_has_bold_style(tag) or (txt.upper() == txt and wc >= 2)
               or _has_large_font(tag)):
            continue
        if any(a.get("href") and a.get_text(strip=True)
               for a in tag.find_all("a")):
            continue
        matched = False
        for key, pat in _ITEM_RE.items():
            if pat.search(txt):
                results.setdefault(key, []).append(tag)
                matched = True
                break
        if not matched:
            # Title-only: stricter word limit and require match near start
            if wc <= _TITLE_MAX_WORDS:
                for key, pat in _TITLE_RE.items():
                    m = pat.search(txt)
                    if m and m.start() <= _TITLE_MATCH_OFFSET:
                        results.setdefault(f"t_{key}", []).append(tag)
                        break
    return results


# ---------------------------------------------------------------------------
# HTML → plain text with header position tracking
# ---------------------------------------------------------------------------

def _parse_html(html: str) -> tuple[str, dict[str, list[int]]]:
    """Parse HTML, detect section headers, and convert to plain text.

    Returns (plain_text, {key: [positions]}).  Keys include both item-based
    ("1a", "7") and title-based ("t_1a", "t_7") detections.
    """
    soup = BeautifulSoup(html, "html.parser")

    # --- Phase 1: find headers in the original DOM ---
    headers = _find_html_headers(soup)

    # --- Phase 2: insert unique markers at each header ---
    markers: dict[str, str] = {}          # {marker_text: item_key}
    idx = 0
    for key, elements in headers.items():
        for el in elements:
            marker = f"{_MARKER_CHAR}{key}_{idx}{_MARKER_CHAR}"
            el.insert(0, NavigableString(marker))
            markers[marker] = key
            idx += 1

    # --- Phase 3: convert to plain text ---
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all("ix:header"):
        tag.decompose()
    # Remove data tables while preserving layout tables (prose in <table>).
    # Two-level heuristic:
    #   (a) Cell-level: count <td> cells whose text is a bare number/currency.
    #       Financial data tables have many such cells; layout tables have few.
    #   (b) Character-level fallback: >40% of non-whitespace chars are numeric.
    # A table is removed if EITHER test fires AND it has ≥2 <tr> rows.
    for table in soup.find_all("table"):
        raw = table.get_text()
        non_ws = raw.replace(" ", "").replace("\n", "").replace("\t", "")
        if not non_ws:
            table.decompose()
            continue
        rows = table.find_all("tr")
        cells = table.find_all("td")
        non_empty_cells = [c for c in cells if c.get_text(strip=True)]
        is_data = False
        # (a) Cell-level: if ≥30% of non-empty cells are bare numbers
        if len(non_empty_cells) >= 4:
            num_cells = sum(
                1 for c in non_empty_cells
                if _NUM_CELL_RE.match(c.get_text(strip=True))
            )
            if num_cells / len(non_empty_cells) >= 0.30 and len(rows) >= 2:
                is_data = True
        # (b) Character-level fallback
        if not is_data:
            char_ratio = len(_NUM_CHAR_RE.findall(non_ws)) / len(non_ws)
            if char_ratio > 0.40:
                is_data = True
        if is_data:
            # Rescue section-header markers before removing
            for cell in list(table.find_all("td")):
                cell_text = cell.get_text()
                if _MARKER_CHAR in cell_text:
                    table.insert_before(NavigableString(cell_text))
            table.decompose()
        # else: layout table — keep as-is
    for tag in soup.find_all(list(_INLINE_TAGS)):
        tag.unwrap()
    soup.smooth()
    text = soup.get_text(separator="\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n", "\n", text)
    text = text.strip()

    # --- Phase 4: extract positions from markers, then clean ---
    marker_locs: list[tuple[int, int, str]] = []
    for marker, key in markers.items():
        pos = text.find(marker)
        if pos >= 0:
            marker_locs.append((pos, len(marker), key))
    marker_locs.sort()

    positions: dict[str, list[int]] = {}
    cum_removed = 0
    for pos, mlen, key in marker_locs:
        positions.setdefault(key, []).append(pos - cum_removed)
        cum_removed += mlen

    for marker in markers:
        text = text.replace(marker, "")

    return text, positions


# ---------------------------------------------------------------------------
# Section extraction
# ---------------------------------------------------------------------------

def _extract(text: str, target: str,
             positions: dict[str, list[int]],
             allow_stub: bool = False) -> str | None:
    """Extract a section using HTML-verified header positions.

    Tries item-based positions first ("1a"), then title-based ("t_1a").
    End markers prefer item-based positions for precision.
    """
    keywords = _SUBTITLE_KW.get(target, [])
    end_items = _END_ITEMS[target]

    def _section_end(start: int) -> int:
        end = len(text)

        def _first_past(key: str) -> int | None:
            """First position for *key* past its type-appropriate threshold."""
            min_dist = (_TITLE_END_MIN_DIST if key.startswith("t_")
                        else _ITEM_END_MIN_DIST)
            for ep in sorted(positions.get(key, [])):
                if ep > start + min_dist:
                    return ep
            return None

        # Primary: expected next items
        for ei in end_items:
            for key in (ei, f"t_{ei}"):
                ep = _first_past(key)
                if ep is not None:
                    end = min(end, ep)

        # Fallback: later items in canonical 10-K ordering
        if end == len(text):
            try:
                t_idx = _ITEM_ORDER.index(target)
            except ValueError:
                t_idx = -1
            for item in _ITEM_ORDER[t_idx + 1:]:
                for key in (item, f"t_{item}"):
                    ep = _first_past(key)
                    if ep is not None:
                        end = min(end, ep)

        return end

    def _section_len(start: int) -> int:
        end = _section_end(start)
        wc = len(text[start:end].split())
        # Prefer bounded sections, but don't hard-reject unbounded ones
        return wc if end < len(text) else min(wc, MIN_SECTION_WORDS + 1)

    def _is_toc(p: int) -> bool:
        nearby_keys: set[str] = set()
        for k, plist in positions.items():
            if k in (target, f"t_{target}"):
                continue
            if any(abs(op - p) < _TOC_PROXIMITY for op in plist):
                nearby_keys.add(k.removeprefix("t_"))
        return len(nearby_keys) >= _TOC_MIN_NEIGHBORS

    def _is_cross_ref(p: int) -> bool:
        """True if the header at *p* is a cross-reference like 'See Item 7.'"""
        lookback = text[max(0, p - _XREF_LOOKBACK):p].lower().strip()
        lookahead = text[p:p + 10].lower().strip()
        return bool(
            _XREF_TRAILING_RE.search(lookback)
            or lookahead.startswith("see ")
        )

    # Try item-based candidates, then title-based
    for key in (target, f"t_{target}"):
        candidates = list(positions.get(key, []))
        if not candidates:
            continue

        if keywords:
            def _has_subtitle(p: int) -> bool:
                window = re.sub(r'\s+', '', text[p:p + _SUBTITLE_WINDOW].lower())
                return any(kw.replace(' ', '') in window for kw in keywords)
            candidates = [p for p in candidates if _has_subtitle(p)]
        if not candidates:
            continue

        non_toc = [p for p in candidates if not _is_toc(p)]
        if non_toc:
            candidates = non_toc

        non_xref = [p for p in candidates if not _is_cross_ref(p)]
        if non_xref:
            candidates = non_xref

        best = max(candidates, key=_section_len)
        section = text[best:_section_end(best)].strip()

        if len(section.split()) >= MIN_SECTION_WORDS:
            return section
        if allow_stub and section:
            return section

    return None


def _clean_section(text: str) -> str:
    """Remove running page headers, standalone page numbers, and HTML entities."""
    # '18 Table of Contents' running headers
    text = _PAGE_HEADER_RE.sub("\n", text)
    # Standalone 'Table of Contents' lines
    text = _TOC_LINE_RE.sub("", text)
    # Page footers: "2019 Form 10-K 59", "Annual Report 33"
    text = _PAGE_FOOTER_RE.sub("", text)
    # Standalone page numbers on their own line (1–3 digits)
    text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)
    # Non-breaking spaces (\xa0 from &nbsp;)
    text = text.replace("\xa0", " ")
    # Safety-net: strip residual garbled table lines that survived HTML removal.
    # Lines ≥4 tokens where >40% are bare numbers (e.g. "Revenue 1,234 5,678 9.0").
    lines = text.split("\n")
    lines = [
        ln for ln in lines
        if not (
            len(tokens := ln.split()) >= 4
            and (nc := sum(1 for t in tokens if _NUM_TOKEN_RE.match(t))) >= 3
            and nc / len(tokens) > 0.40
        )
    ]
    text = "\n".join(lines)
    # Repeating running headers/footers (exhibit annual reports):
    # any short line (≤8 words) appearing 4+ times is a page header/footer.
    lines = text.split("\n")
    if len(lines) > 50:
        from collections import Counter
        short_lines = [ln.strip() for ln in lines
                       if 1 <= len(ln.split()) <= 8 and ln.strip()]
        counts = Counter(short_lines)
        spam = {ln for ln, c in counts.items() if c >= 4}
        if spam:
            lines = [ln for ln in lines if ln.strip() not in spam]
            text = "\n".join(lines)
    # Collapse resulting blank lines
    text = re.sub(r"\n\s*\n", "\n", text)
    return text.strip()


def _try_exhibit_fallback(
    cik: str, accn: str, target: str,
    text: str, positions: dict[str, list[int]],
    exhibit_map: dict[str, str] | None,
) -> tuple[str | None, dict[str, str] | None]:
    """Attempt to extract *target* from exhibit files when main doc is a stub.

    Returns (section_text_or_None, updated_exhibit_map).
    """
    stub = _extract(text, target, positions, allow_stub=True)
    if not stub:
        return None, exhibit_map

    stub_lower = stub.lower()
    is_ref = (len(stub.split()) < _STUB_MAX_WORDS
              and ("incorporat" in stub_lower
                   or "refer to" in stub_lower
                   or "annual report" in stub_lower))
    if not is_ref:
        return None, exhibit_map

    if exhibit_map is None:
        exhibit_map = _fetch_exhibit_map(cik, accn)
        time.sleep(REQUEST_SLEEP)

    # Determine which exhibit numbers to try
    m = _EXHIBIT_RE.search(stub)
    if m:
        ex_numbers = [m.group(1)]
    else:
        ex_numbers = [_LIKELY_EXHIBIT_RE.match(t).group(1)
                      for t in exhibit_map
                      if _LIKELY_EXHIBIT_RE.match(t)]

    for ex_num in ex_numbers[:_MAX_EXHIBIT_TRIES]:
        ex_doc = exhibit_map.get(f"EX-{ex_num}")
        if not ex_doc:
            continue
        try:
            ex_html = _download_html(cik, accn, ex_doc)
            time.sleep(REQUEST_SLEEP)
            ex_text, ex_pos = _parse_html(ex_html)
            section = _extract(ex_text, target, ex_pos)
            if section is not None:
                return section, exhibit_map
        except Exception:
            pass

    return None, exhibit_map


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_filing_text(cik: str, accn: str,
                        doc_map: dict[str, str] | None = None) -> dict[str, str | None]:
    """Download one 10-K and extract Item 1A and Item 7.

    Falls back to exhibit files for "incorporated by reference" stubs.
    Returns {"item_1a": text|None, "item_7": text|None}.
    """
    doc = (doc_map or {}).get(accn)
    if not doc:
        dm = _build_primary_doc_map(cik, include_older=True)
        doc = dm.get(accn)
        time.sleep(REQUEST_SLEEP)
    if not doc:
        return {"item_1a": None, "item_7": None}

    html = _download_html(cik, accn, doc)
    time.sleep(REQUEST_SLEEP)
    text, positions = _parse_html(html)

    result: dict[str, str | None] = {}
    exhibit_map: dict[str, str] | None = None   # lazy-fetched

    for target, out_key in [("1a", "item_1a"), ("7", "item_7")]:
        section = _extract(text, target, positions)
        src = "main" if section is not None else "none"

        # Exhibit fallback for stubs that reference an exhibit / annual report
        if section is None:
            section, exhibit_map = _try_exhibit_fallback(
                cik, accn, target, text, positions, exhibit_map,
            )
            if section is not None:
                src = "exhibit"

        result[out_key] = _clean_section(section) if section else None
        result[f"src_{target}"] = src

    return result


def build_text_dataset(panel: pd.DataFrame, cik_map: dict[str, str]) -> pd.DataFrame:
    """Extract Item 1A & Item 7 for every filing in the panel.

    Args:
        panel:   DataFrame with columns [ticker, accession_number, fiscal_year].
        cik_map: {ticker: cik} mapping (10-digit zero-padded).

    Returns:
        DataFrame with columns [ticker, fiscal_year, item_1a, item_7].
        Saved incrementally to data/text_sections.csv for resume.
    """
    out_path = DATA_DIR / "text_sections.csv"

    # Resume: a filing counts as done only if at least one section was
    # extracted.  Rows where both sections are empty (earlier network errors
    # or parse failures) are retried and then replaced, not duplicated.
    done: set[str] = set()
    if out_path.exists():
        prev = pd.read_csv(out_path, usecols=["ticker", "fiscal_year",
                                              "item_1a", "item_7"],
                           on_bad_lines="skip")
        ok = prev["item_1a"].notna() | prev["item_7"].notna()
        done = set(prev.loc[ok, "ticker"] + "_"
                   + prev.loc[ok, "fiscal_year"].astype(int).astype(str))
        print(f"  Resuming: {len(done)} filings already extracted, "
              f"{int((~ok).sum())} empty rows will be retried")

    # 10-K/A rows are kept: since the point-in-time fix they only occur when
    # no original 10-K exists, and a full 10-K/A can hold the sections.
    rows = panel[["ticker", "accession_number", "fiscal_year"]].dropna(
        subset=["accession_number"]
    ).drop_duplicates()
    total = len(rows)
    skipped = extracted = failed = 0

    # Pre-fetch primary-document maps (one Submissions API call per firm)
    doc_maps: dict[str, dict[str, str]] = {}  # {cik: {accn: doc}}
    unique_ciks = {cik_map[t] for t in rows["ticker"].unique() if t in cik_map}
    print(f"  Fetching primary-document index for {len(unique_ciks)} firms …")
    for cik in sorted(unique_ciks):
        doc_maps[cik] = _build_primary_doc_map(cik)
        time.sleep(REQUEST_SLEEP)

    for i, (_, r) in enumerate(rows.iterrows()):
        key = f"{r.ticker}_{int(r.fiscal_year)}"
        if key in done:
            skipped += 1
            continue

        cik = cik_map.get(r.ticker)
        if not cik:
            failed += 1
            continue

        sections = None
        for attempt in range(4):
            try:
                sections = extract_filing_text(cik, r.accession_number,
                                               doc_maps.get(cik))
                break
            except Exception as e:
                wait = 2 ** attempt * 5
                print(f"  ✗ {r.ticker} FY{int(r.fiscal_year)} "
                      f"(attempt {attempt + 1}/4): {e}; retry in {wait}s")
                time.sleep(wait)
        if sections is None:
            # Do NOT write a row: the filing stays "not done" and is
            # retried on the next run instead of becoming a silent NaN.
            failed += 1
            continue        # Replace newlines with spaces so each CSV row = 1 physical line
        # (prevents "EOF inside string" on crash-interrupted writes)
        i1a_text = sections["item_1a"]
        i7_text = sections["item_7"]
        if i1a_text:
            i1a_text = i1a_text.replace("\n", " ")
        if i7_text:
            i7_text = i7_text.replace("\n", " ")

        rec = {
            "ticker": r.ticker,
            "fiscal_year": int(r.fiscal_year),
            "item_1a": i1a_text,
            "item_7": i7_text,
        }
        # Section source (main document vs exhibit fallback) kept in a
        # separate file so text_sections.csv keeps its 4-column layout.
        src_path = DATA_DIR / "text_sources.csv"
        pd.DataFrame([{"ticker": r.ticker, "fiscal_year": int(r.fiscal_year),
                       "src_1a": sections.get("src_1a"),
                       "src_7": sections.get("src_7")}]).to_csv(
            src_path, mode="a", header=not src_path.exists(), index=False)

        # Append incrementally (one row at a time for crash safety)
        pd.DataFrame([rec]).to_csv(
            out_path, mode="a", header=not out_path.exists(), index=False,
        )
        extracted += 1
        done.add(key)

        i1a_w = len(sections["item_1a"].split()) if sections["item_1a"] else 0
        i7_w = len(sections["item_7"].split()) if sections["item_7"] else 0
        if (extracted % 50 == 0) or (i == total - 1):
            print(f"  [{extracted + skipped}/{total}] "
                  f"{r.ticker} FY{int(r.fiscal_year)}: "
                  f"1A={i1a_w:,}w  7={i7_w:,}w")

    print(f"\n  Done: {extracted} extracted, {skipped} resumed, {failed} failed"
          f" / {total} total")

    # Collapse retried filings: keep one row per (ticker, fiscal_year),
    # preferring the row with extracted text (the latest attempt wins ties).
    full = pd.read_csv(out_path)
    full["_has"] = full["item_1a"].notna().astype(int) + full["item_7"].notna().astype(int)
    full["_ord"] = range(len(full))
    full = (full.sort_values(["_has", "_ord"])
                .drop_duplicates(["ticker", "fiscal_year"], keep="last")
                .sort_values("_ord")
                .drop(columns=["_has", "_ord"]))
    full.to_csv(out_path, index=False)
    return full


def load_cik_map() -> dict[str, str]:
    """Fetch the SEC ticker→CIK mapping (cached to disk)."""
    cache_path = DATA_DIR / "cik_map.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path, dtype=str)
        return dict(zip(df["ticker"], df["cik"]))

    data = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers=SEC_HEADERS, timeout=15,
    ).json()
    rows = [{"ticker": data[str(i)]["ticker"].upper(),
             "cik": str(data[str(i)]["cik_str"]).zfill(10)}
            for i in range(len(data))]
    df = pd.DataFrame(rows).drop_duplicates(subset="ticker", keep="first")
    df.to_csv(cache_path, index=False)
    print(f"  CIK map: {len(df)} tickers → {cache_path.name}")
    return dict(zip(df["ticker"], df["cik"]))


if __name__ == "__main__":
    # Use the original text extraction keys. The accounting panel uses corrected fiscal years.
    manifest = pd.read_csv(DATA_DIR / "text_accessions.csv",
                           usecols=["ticker", "accession_text", "fiscal_year_text_label"])
    filings = manifest.rename(columns={"accession_text": "accession_number",
                                       "fiscal_year_text_label": "fiscal_year"})
    build_text_dataset(filings, load_cik_map())
