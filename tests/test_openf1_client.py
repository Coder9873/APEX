"""Unit tests for the OpenF1 API client (offline, using mocked HTTP responses)."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from apex.ingestion.openf1_client import (
    DEFAULT_TIMEOUT_SECONDS,
    OPENF1_BASE_URL,
    OpenF1APIError,
    build_endpoint_url,
    build_query_params,
    fetch_openf1_json,
    get_sessions,
    records_to_dataframe,
)


def _make_mock_response(
    *,
    status_code: int = 200,
    json_data: Any = None,
    json_error: Exception | None = None,
    text: str = "",
) -> Mock:
    """Create a mock ``requests.Response`` object for unit tests."""
    response = Mock(spec=requests.Response)
    response.status_code = status_code
    response.text = text

    if status_code >= 400:
        http_error = requests.HTTPError(f"HTTP {status_code}", response=response)
        response.raise_for_status.side_effect = http_error
    else:
        response.raise_for_status.return_value = None

    if json_error is not None:
        response.json.side_effect = json_error
    else:
        response.json.return_value = json_data

    return response


def test_build_endpoint_url_normalizes_slashes() -> None:
    assert build_endpoint_url("sessions") == "https://api.openf1.org/v1/sessions"
    assert (
        build_endpoint_url("/sessions", base_url="https://api.openf1.org/v1")
        == "https://api.openf1.org/v1/sessions"
    )


@pytest.mark.parametrize(
    ("endpoint", "base_url"),
    [("", OPENF1_BASE_URL), ("///", OPENF1_BASE_URL), ("sessions", "   ")],
)
def test_build_endpoint_url_rejects_empty_inputs(endpoint: str, base_url: str) -> None:
    with pytest.raises(ValueError):
        build_endpoint_url(endpoint, base_url=base_url)


def test_build_query_params_filters_none_values() -> None:
    assert build_query_params(None) == {}
    assert build_query_params({"year": 2024, "country_name": None, "session_type": "Race"}) == {
        "year": 2024,
        "session_type": "Race",
    }


def test_get_sessions_returns_dataframe_with_expected_params() -> None:
    sample_sessions = [
        {
            "session_key": 9165,
            "meeting_key": 1219,
            "year": 2023,
            "country_name": "Singapore",
            "session_type": "Race",
            "session_name": "Race",
        }
    ]
    mock_session = Mock(spec=requests.Session)
    mock_session.get.return_value = _make_mock_response(json_data=sample_sessions)

    df = get_sessions(
        year=2023,
        country_name="Singapore",
        session_type="Race",
        circuit_short_name="Marina Bay",
        session=mock_session,
    )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df.loc[0, "session_key"] == 9165
    assert df.loc[0, "country_name"] == "Singapore"

    mock_session.get.assert_called_once_with(
        "https://api.openf1.org/v1/sessions",
        params={
            "circuit_short_name": "Marina Bay",
            "year": 2023,
            "country_name": "Singapore",
            "session_type": "Race",
        },
        timeout=DEFAULT_TIMEOUT_SECONDS,
    )


def test_get_sessions_empty_response_returns_empty_dataframe() -> None:
    mock_session = Mock(spec=requests.Session)
    mock_session.get.return_value = _make_mock_response(json_data=[])

    df = get_sessions(year=1950, session=mock_session)

    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_fetch_openf1_json_uses_requests_get_when_session_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_get(url: str, *, params: Any = None, timeout: float = 0.0) -> Mock:
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        return _make_mock_response(json_data=[{"session_key": 1}])

    monkeypatch.setattr(requests, "get", fake_get)

    records = fetch_openf1_json("sessions", params={"year": 2024}, timeout=5.0)

    assert records == [{"session_key": 1}]
    assert captured == {
        "url": "https://api.openf1.org/v1/sessions",
        "params": {"year": 2024},
        "timeout": 5.0,
    }


@pytest.mark.parametrize("bad_timeout", [0, -1.5])
def test_fetch_openf1_json_rejects_non_positive_timeout(bad_timeout: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        fetch_openf1_json("sessions", timeout=bad_timeout)


@pytest.mark.parametrize(
    ("exc", "expected_fragment"),
    [
        (requests.Timeout("read timed out"), "timed out"),
        (requests.ConnectionError("dns failure"), "Connection error"),
        (requests.RequestException("generic failure"), "HTTP request failed"),
    ],
)
def test_fetch_openf1_json_wraps_request_exceptions(
    exc: requests.RequestException,
    expected_fragment: str,
) -> None:
    mock_session = Mock(spec=requests.Session)
    mock_session.get.side_effect = exc

    with pytest.raises(OpenF1APIError, match=expected_fragment):
        fetch_openf1_json("sessions", session=mock_session)


def test_fetch_openf1_json_raises_on_http_error_with_status_code() -> None:
    mock_session = Mock(spec=requests.Session)
    mock_session.get.return_value = _make_mock_response(
        status_code=429,
        text='{"detail": "Rate limit exceeded"}',
    )

    with pytest.raises(OpenF1APIError, match="HTTP 429") as exc_info:
        fetch_openf1_json("sessions", session=mock_session)

    assert exc_info.value.status_code == 429


def test_fetch_openf1_json_raises_on_invalid_json() -> None:
    mock_session = Mock(spec=requests.Session)
    mock_session.get.return_value = _make_mock_response(
        status_code=200,
        json_error=ValueError("Expecting value"),
    )

    with pytest.raises(OpenF1APIError, match="Invalid JSON response"):
        fetch_openf1_json("sessions", session=mock_session)


def test_fetch_openf1_json_raises_on_non_list_json_payload() -> None:
    mock_session = Mock(spec=requests.Session)
    mock_session.get.return_value = _make_mock_response(
        status_code=200,
        json_data={"unexpected": "object"},
    )

    with pytest.raises(OpenF1APIError, match="Expected a JSON array"):
        fetch_openf1_json("sessions", session=mock_session)


def test_records_to_dataframe_rejects_non_mapping_items() -> None:
    with pytest.raises(OpenF1APIError, match="JSON object"):
        records_to_dataframe(["not-a-dict"])  # type: ignore[list-item]
