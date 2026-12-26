"""Pinned simulator assets: a download the server turns away for now is retried."""

import io
import urllib.error

import pytest

from uzumaki.sim import assets


class _Body(io.BytesIO):
    def __enter__(self) -> "_Body":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def test_a_busy_server_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def urlopen(url: str, timeout: float) -> _Body:
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 503, "Backend.max_conn reached", {}, None)  # type: ignore[arg-type]
        return _Body(b"model")

    monkeypatch.setattr(assets.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(assets.time, "sleep", lambda _s: None)
    assert assets._download("https://example.invalid/model.xml") == b"model"
    assert len(calls) == 3


def test_a_missing_file_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def urlopen(url: str, timeout: float) -> _Body:
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(assets.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(assets.time, "sleep", lambda _s: None)
    with pytest.raises(urllib.error.HTTPError):
        assets._download("https://example.invalid/model.xml")
    assert len(calls) == 1
