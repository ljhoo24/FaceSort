import zipfile

import pytest

from facesort.modelstore import DET_FILE, REC_FILE, ensure_models


def make_zip(path, names):
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(n, b"onnx-bytes")


def test_downloads_and_extracts(tmp_path):
    src = tmp_path / "buffalo_l.zip"
    make_zip(src, [f"buffalo_l/{DET_FILE}", f"buffalo_l/{REC_FILE}", "buffalo_l/genderage.onnx"])
    d = tmp_path / "models"
    det, rec = ensure_models(d, url=src.as_uri(), progress=lambda m: None)
    assert det == d / DET_FILE and rec == d / REC_FILE
    assert det.read_bytes() == b"onnx-bytes"
    assert not (d / "genderage.onnx").exists()
    assert not list(d.glob("*.part"))


def test_existing_files_skip_download(tmp_path):
    (tmp_path / DET_FILE).write_bytes(b"a")
    (tmp_path / REC_FILE).write_bytes(b"b")
    det, rec = ensure_models(tmp_path, url="http://invalid.invalid/x.zip", progress=lambda m: None)
    assert det.read_bytes() == b"a"


def test_archive_missing_files(tmp_path):
    src = tmp_path / "bad.zip"
    make_zip(src, ["other.onnx"])
    with pytest.raises(RuntimeError):
        ensure_models(tmp_path / "m", url=src.as_uri(), progress=lambda m: None)


def test_env_override(tmp_path, monkeypatch):
    from facesort.modelstore import default_model_dir
    monkeypatch.setenv("FACESORT_MODEL_DIR", str(tmp_path))
    assert default_model_dir() == tmp_path
