"""In-memory CSV ingestion for user-uploaded internship postings."""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from typing import BinaryIO, TextIO
from urllib.parse import urlparse

from .schema import Posting
from .textprep import make_posting

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_ROWS = 200
MAX_CHARS_PER_POSTING = 25_000
MAX_TOTAL_CHARS = 2_000_000

_COLUMN_VARIANTS: dict[str, tuple[str, ...]] = {
    "description": (
        "description",
        "job_description",
        "posting_description",
        "desc",
        "text",
        "body",
        "details",
        "job_text",
        "posting_text",
    ),
    "title": (
        "title",
        "job_title",
        "role",
        "position",
        "position_title",
        "role_title",
        "job_name",
    ),
    "company": (
        "company",
        "company_name",
        "employer",
        "organization",
        "org",
    ),
    "location": (
        "location",
        "job_location",
        "city",
        "place",
        "work_location",
    ),
    "source_url": (
        "source_url",
        "url",
        "job_url",
        "job_posting_url",
        "posting_url",
        "link",
        "apply_url",
    ),
    "listed_date": (
        "listed_date",
        "date",
        "posted_date",
        "posting_date",
        "date_posted",
        "listed_at",
        "created_at",
    ),
    "id": (
        "id",
        "job_id",
        "posting_id",
    ),
}

_HEADER_NORM = re.compile(r"[\s\-]+")


def _normalize_header(name: str) -> str:
    cleaned = (name or "").lstrip("\ufeff").strip().lower()
    return _HEADER_NORM.sub("_", cleaned)


def is_safe_http_url(url: str) -> bool:
    """Return True only for http:// or https:// URLs with a non-empty network location."""
    candidate = (url or "").strip()
    if not candidate:
        return False
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


@dataclass
class IngestResult:
    postings: list[Posting] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    encoding: str = "utf-8"
    rows_read: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def _decode_bytes(raw: bytes) -> tuple[str, str, list[str]]:
    warnings: list[str] = []
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig"), "utf-8-sig", warnings
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("utf-8"), "utf-8", warnings
    except UnicodeDecodeError:
        pass
    try:
        text = raw.decode("cp1252")
        warnings.append("File was not valid UTF-8; decoded using Windows-1252 (cp1252).")
        return text, "cp1252", warnings
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
        warnings.append("File contained unrecognized byte sequences; decoded as cp1252 with replacement characters.")
        return text, "cp1252-replace", warnings


def _read_source(
    source: bytes | bytearray | str | BinaryIO | TextIO,
    max_file_bytes: int,
) -> tuple[str | None, str, list[str], list[str]]:
    warnings: list[str] = []
    errors: list[str] = []

    if isinstance(source, (bytes, bytearray)):
        if len(source) > max_file_bytes:
            errors.append(
                f"Uploaded file is too large ({len(source):,} bytes; limit is {max_file_bytes:,} bytes)."
            )
            return None, "", warnings, errors
        text, enc, enc_warnings = _decode_bytes(bytes(source))
        warnings.extend(enc_warnings)
        return text, enc, warnings, errors

    if isinstance(source, str):
        encoded_size = len(source.encode("utf-8"))
        if encoded_size > max_file_bytes:
            errors.append(
                f"Uploaded CSV text is too large ({encoded_size:,} bytes; limit is {max_file_bytes:,} bytes)."
            )
            return None, "", warnings, errors
        if source.startswith("\ufeff"):
            return source.lstrip("\ufeff"), "utf-8-sig", warnings, errors
        return source, "utf-8", warnings, errors

    data = source.read(max_file_bytes + 1)
    if isinstance(data, (bytes, bytearray)):
        if len(data) > max_file_bytes:
            errors.append(
                f"Uploaded file exceeds the size limit of {max_file_bytes:,} bytes."
            )
            return None, "", warnings, errors
        text, enc, enc_warnings = _decode_bytes(bytes(data))
        warnings.extend(enc_warnings)
        return text, enc, warnings, errors

    if isinstance(data, str):
        if len(data.encode("utf-8")) > max_file_bytes:
            errors.append(
                f"Uploaded file exceeds the size limit of {max_file_bytes:,} bytes."
            )
            return None, "", warnings, errors
        if data.startswith("\ufeff"):
            return data.lstrip("\ufeff"), "utf-8-sig", warnings, errors
        return data, "utf-8", warnings, errors

    errors.append("Unsupported CSV input type.")
    return None, "", warnings, errors


def _map_columns(fieldnames: list[str]) -> dict[str, str]:
    normalized_to_actual: dict[str, str] = {}
    for col in fieldnames:
        norm = _normalize_header(col)
        if norm and norm not in normalized_to_actual:
            normalized_to_actual[norm] = col

    mapping: dict[str, str] = {}
    for canonical_col, variants in _COLUMN_VARIANTS.items():
        for variant in variants:
            if variant in normalized_to_actual:
                mapping[canonical_col] = normalized_to_actual[variant]
                break
    return mapping


def read_uploaded_csv(
    source: bytes | bytearray | str | BinaryIO | TextIO,
    *,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_rows: int = MAX_ROWS,
    max_chars_per_posting: int = MAX_CHARS_PER_POSTING,
    max_total_chars: int = MAX_TOTAL_CHARS,
) -> IngestResult:
    """Parse an uploaded CSV strictly in memory into user Postings with clear warnings."""
    result = IngestResult()
    text, enc, dec_warnings, dec_errors = _read_source(source, max_file_bytes=max_file_bytes)
    result.encoding = enc
    result.warnings.extend(dec_warnings)
    result.errors.extend(dec_errors)
    if text is None:
        return result

    if "\x00" in text:
        text = text.replace("\x00", "")
        result.warnings.append("Removed NUL characters found in uploaded CSV.")

    if not text.strip():
        result.errors.append("Uploaded CSV is empty.")
        return result

    try:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        fieldnames = list(reader.fieldnames or [])
    except csv.Error as exc:
        result.errors.append(f"Could not parse CSV header: {exc}")
        return result

    if not fieldnames:
        result.errors.append("Uploaded CSV has no header row.")
        return result

    col_map = _map_columns(fieldnames)
    if "description" not in col_map:
        shown = ", ".join(repr(c) for c in fieldnames if c is not None)
        result.errors.append(
            f"Missing required 'description' column (found columns: {shown})."
        )
        return result

    seen_dedup: dict[tuple[str, str, str], int] = {}
    seen_ids: set[str] = set()
    total_chars = 0

    try:
        for row_idx, row in enumerate(reader, start=2):
            result.rows_read += 1

            values = [v.strip() for k, v in row.items() if k is not None and isinstance(v, str)]
            if not any(values):
                result.warnings.append(f"Row {row_idx}: skipped empty row.")
                continue

            if len(result.postings) >= max_rows:
                result.warnings.append(
                    f"Row {row_idx}: reached the maximum limit of {max_rows} postings; remaining rows were skipped."
                )
                break

            raw_desc = (row.get(col_map["description"]) or "").strip()
            if not raw_desc:
                result.warnings.append(f"Row {row_idx}: skipped because 'description' is empty.")
                continue

            if len(raw_desc) > max_chars_per_posting:
                raw_desc = raw_desc[:max_chars_per_posting]
                result.warnings.append(
                    f"Row {row_idx}: description exceeded {max_chars_per_posting:,} characters and was truncated."
                )

            if total_chars + len(raw_desc) > max_total_chars:
                result.warnings.append(
                    f"Row {row_idx}: total uploaded text exceeded {max_total_chars:,} characters; remaining rows were skipped."
                )
                break

            raw_title = (row.get(col_map["title"]) or "").strip() if "title" in col_map else ""
            if not raw_title:
                raw_title = f"Untitled posting {len(result.postings) + 1}"
                result.warnings.append(
                    f"Row {row_idx}: missing title; labeled as '{raw_title}'."
                )

            company = (row.get(col_map["company"]) or "").strip() if "company" in col_map else ""
            location = (row.get(col_map["location"]) or "").strip() if "location" in col_map else ""
            listed_date = (row.get(col_map["listed_date"]) or "").strip() if "listed_date" in col_map else ""
            source_url = (row.get(col_map["source_url"]) or "").strip() if "source_url" in col_map else ""

            if source_url and not is_safe_http_url(source_url):
                result.warnings.append(
                    f"Row {row_idx}: ignored invalid or non-http(s) source_url."
                )
                source_url = ""

            raw_id = (row.get(col_map["id"]) or "").strip() if "id" in col_map else ""
            base_id = raw_id or f"user-{len(result.postings) + 1:03d}"
            posting_id = base_id
            suffix = 2
            while posting_id in seen_ids:
                posting_id = f"{base_id}-{suffix}"
                suffix += 1

            posting = make_posting(
                posting_id,
                raw_title,
                raw_desc,
                company=company,
                location=location,
                split="user",
                source="User upload",
                source_url=source_url,
                listed_date=listed_date,
            )

            if not posting.text:
                result.warnings.append(f"Row {row_idx}: skipped because description had no text after cleaning.")
                continue

            dedup_key = (posting.title.lower(), posting.company.lower(), posting.text)
            if dedup_key in seen_dedup:
                first_row = seen_dedup[dedup_key]
                result.warnings.append(f"Row {row_idx}: skipped duplicate of row {first_row}.")
                continue

            seen_dedup[dedup_key] = row_idx
            seen_ids.add(posting.id)
            total_chars += len(posting.text)
            result.postings.append(posting)
    except csv.Error as exc:
        result.warnings.append(f"CSV parsing stopped early due to malformed syntax: {exc}")

    if not result.postings and not result.errors:
        result.warnings.append("No valid postings were found in the uploaded CSV.")

    return result
