import io
import zipfile

import pytest
import requests

from nova import download


@pytest.fixture
def server(monkeypatch):
    """Answer range requests from memory instead of the network."""
    files: dict[str, bytes] = {}

    def fake_get(url, headers, timeout):
        start, end = (int(part) for part in headers["Range"][6:].split("-"))
        response = requests.Response()
        response.status_code = 206
        response._content = files[url][start : end + 1]
        response.headers["Content-Range"] = f"bytes {start}-{end}/{len(files[url])}"
        return response

    monkeypatch.setattr(download.requests, "get", fake_get)
    return files


def test_news_is_cut_at_a_complete_line(server, tmp_path):
    server["news"] = b"header\nfirst row\nsecond row\n"
    path = download.download_news("news", 20, tmp_path / "news.csv")
    assert path.read_bytes() == b"header\nfirst row\n"


def test_prices_come_from_the_remote_archive(server, tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("full_history/AAA.csv", "one")
        archive.writestr("full_history/bbb.csv", "two")
        archive.writestr("__MACOSX/full_history/CCC.csv", "junk")
    server["zip"] = buffer.getvalue()
    assert download.download_prices("zip", ["AAA", "BBB", "CCC"], tmp_path) == ["CCC"]
    assert (tmp_path / "BBB.csv").read_text() == "two"


def test_a_server_without_range_support_is_an_error(monkeypatch):
    response = requests.Response()
    response.status_code = 200
    monkeypatch.setattr(download.requests, "get", lambda *a, **k: response)
    with pytest.raises(RuntimeError, match="ignored the range"):
        download.get_range("url", 0, 1)
