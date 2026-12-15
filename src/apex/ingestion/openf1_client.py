"""Minimal, reusable HTTP client for querying the OpenF1 REST API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import requests

OPENF1_BASE_URL = "https://api.openf1.org/v1/"
DEFAULT_TIMEOUT_SECONDS = 10.0


class OpenF1APIError(RuntimeError):
    """Raised when an OpenF1 API request fails or returns an invalid payload."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def build_endpoint_url(endpoint: str, base_url: str = OPENF1_BASE_URL) -> str:
    """Build a full OpenF1 endpoint URL from a base URL and relative endpoint path.

    Args:
        endpoint: Relative OpenF1 resource path (for example, ``"sessions"``).
        base_url: Base URL for the OpenF1 API.

    Returns:
        Normalized endpoint URL string.

    Raises:
        ValueError: If ``endpoint`` or ``base_url`` is empty after stripping.
    """
    clean_base = base_url.strip().rstrip("/")
    clean_endpoint = endpoint.strip().lstrip("/")
    if not clean_base:
        raise ValueError("base_url must be a non-empty URL string.")
    if not clean_endpoint:
        raise ValueError("endpoint must be a non-empty string.")
    return f"{clean_base}/{clean_endpoint}"


def build_query_params(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Filter ``None`` values from query parameters before sending an HTTP request.

    Args:
        params: Optional mapping of query parameter names to filter values.

    Returns:
        Dictionary containing only parameters whose values are not ``None``.
    """
    if not params:
        return {}
    return {key: value for key, value in params.items() if value is not None}


def fetch_openf1_json(
    endpoint: str,
    params: Mapping[str, Any] | None = None,
    *,
    base_url: str = OPENF1_BASE_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Send a GET request to an OpenF1 endpoint and return the parsed JSON array.

    Args:
        endpoint: OpenF1 API resource name (for example, ``"sessions"``).
        params: Optional query parameters; entries with ``None`` values are omitted.
        base_url: Base URL for the OpenF1 API.
        timeout: Request timeout in seconds. Must be strictly positive.
        session: Optional ``requests.Session`` for connection reuse or testing.

    Returns:
        List of JSON record dictionaries returned by the endpoint.

    Raises:
        ValueError: If ``endpoint``, ``base_url``, or ``timeout`` is invalid.
        OpenF1APIError: On network errors, timeouts, non-2xx HTTP statuses, or
            malformed/unexpected JSON responses.
    """
    if timeout <= 0:
        raise ValueError("timeout must be a positive number of seconds.")

    url = build_endpoint_url(endpoint, base_url=base_url)
    query_params = build_query_params(params)
    requester = session.get if session is not None else requests.get

    try:
        response = requester(url, params=query_params or None, timeout=timeout)
    except requests.Timeout as exc:
        raise OpenF1APIError(
            f"OpenF1 request timed out after {timeout}s for {url}."
        ) from exc
    except requests.ConnectionError as exc:
        raise OpenF1APIError(
            f"Connection error while requesting OpenF1 API at {url}: {exc}"
        ) from exc
    except requests.RequestException as exc:
        raise OpenF1APIError(
            f"HTTP request failed for OpenF1 API at {url}: {exc}"
        ) from exc

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        status_code = response.status_code
        body_preview = response.text.strip()[:200]
        detail = f" — response: {body_preview}" if body_preview else ""
        raise OpenF1APIError(
            f"OpenF1 API returned HTTP {status_code} for {url}{detail}",
            status_code=status_code,
        ) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise OpenF1APIError(
            f"Invalid JSON response received from OpenF1 API at {url}: {exc}",
            status_code=response.status_code,
        ) from exc

    if not isinstance(payload, list):
        raise OpenF1APIError(
            f"Expected a JSON array from OpenF1 API at {url}, got {type(payload).__name__}.",
            status_code=response.status_code,
        )

    return payload


def records_to_dataframe(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert a sequence of OpenF1 JSON record mappings into a pandas DataFrame.

    Args:
        records: Sequence of JSON objects returned from an OpenF1 endpoint.

    Returns:
        DataFrame containing the records, or an empty DataFrame when ``records``
        is empty.

    Raises:
        OpenF1APIError: If any element in ``records`` is not a mapping.
    """
    if not records:
        return pd.DataFrame()

    if any(not isinstance(record, Mapping) for record in records):
        raise OpenF1APIError(
            "Expected each OpenF1 response item to be a JSON object (mapping)."
        )

    return pd.DataFrame.from_records(records)


def get_sessions(
    year: int | None = None,
    country_name: str | None = None,
    session_type: str | None = None,
    *,
    base_url: str = OPENF1_BASE_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
    **extra_params: Any,
) -> pd.DataFrame:
    """Retrieve Formula 1 session metadata from the OpenF1 ``/sessions`` endpoint.

    Args:
        year: Championship season year (for example, ``2024``).
        country_name: Host country name (for example, ``"Italy"``).
        session_type: Session type filter (for example, ``"Race"``,
            ``"Qualifying"``, or ``"Practice"``).
        base_url: Base URL for the OpenF1 API.
        timeout: Request timeout in seconds. Must be strictly positive.
        session: Optional ``requests.Session`` for connection reuse or testing.
        **extra_params: Additional OpenF1 ``/sessions`` query parameters (for
            example, ``session_name``, ``circuit_short_name``, ``meeting_key``).

    Returns:
        A pandas DataFrame containing matching session records, or an empty
        DataFrame if no sessions match the query.

    Raises:
        ValueError: If ``base_url`` or ``timeout`` is invalid.
        OpenF1APIError: If the HTTP request fails or the API payload is invalid.
    """
    params: dict[str, Any] = dict(extra_params)
    if year is not None:
        params["year"] = year
    if country_name is not None:
        params["country_name"] = country_name
    if session_type is not None:
        params["session_type"] = session_type

    records = fetch_openf1_json(
        "sessions",
        params=params,
        base_url=base_url,
        timeout=timeout,
        session=session,
    )
    return records_to_dataframe(records)
