import hashlib
from io import BytesIO
from zipfile import ZipFile

import pytest

from bike_forecast import download


@pytest.fixture
def archive(monkeypatch):
    content = b"dteday,hr,cnt\n2011-01-01,0,0\n"
    archive = BytesIO()
    with ZipFile(archive, "w") as source:
        source.writestr("hour.csv", content)
        source.writestr("Readme.txt", "Source attribution")
        source.writestr("../unexpected.txt", "must not be extracted")
    data = archive.getvalue()
    monkeypatch.setattr(download, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(download, "HOUR_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(download, "urlopen", lambda *args, **kwargs: BytesIO(data))
    return data, content


def test_download_verifies_preserves_and_only_extracts_expected_files(tmp_path, archive):
    data, content = archive
    destination = tmp_path / "source"
    assert download.download_data(destination).read_bytes() == content
    assert (destination / "bike-sharing.zip").read_bytes() == data
    assert sorted(path.name for path in destination.iterdir()) == ["Readme.txt", "bike-sharing.zip", "hour.csv"]
    assert not (tmp_path / "unexpected.txt").exists()
    assert download.download_data(destination).read_bytes() == content
    (destination / "hour.csv").write_text("user modified source", encoding="utf-8")
    with pytest.raises(FileExistsError, match="modified source"):
        download.download_data(destination)
    assert (destination / "hour.csv").read_text() == "user modified source"


def test_download_rejects_unrecognized_archive_without_writing(tmp_path, archive, monkeypatch):
    monkeypatch.setattr(download, "urlopen", lambda *args, **kwargs: BytesIO(b"corrupt"))
    destination = tmp_path / "source"
    with pytest.raises(ValueError, match="archive checksum"):
        download.download_data(destination)
    assert not destination.exists()
