import json
from pathlib import Path

import pytest

from korsaat import runs
from korsaat.runs import Run


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    folder = tmp_path / "depo"
    monkeypatch.setattr(runs, "ROOT", folder)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "kullanici")
    return folder


def saved(run: Run) -> dict:
    return json.loads((run.folder / "run.json").read_text(encoding="utf-8"))


def test_record_has_the_fields_the_board_reads():
    with Run("deneme", gate="ilk-adim", params={"esik": 0.5}, seed=3) as run:
        run.log(score=0.7)
    record = saved(run)
    assert record["gate"] == "ilk-adim"
    assert record["metrics"] == {"score": 0.7}
    assert record["status"] == "ok"
    assert record["code"].keys() == {"commit", "dirty"}
    assert {"started_at", "seconds", "command", "python", "packages"} <= record.keys()


def test_failed_run_is_kept_and_the_error_is_not_swallowed():
    with pytest.raises(RuntimeError, match="veri yok"), Run("deneme") as run:
        raise RuntimeError("veri yok")
    assert saved(run)["status"] == "failed"
    assert saved(run)["error"] == "RuntimeError: veri yok"


def test_not_a_number_is_refused():
    with Run("deneme") as run, pytest.raises(ValueError, match="score"):
        run.log(score=float("nan"))


def test_two_runs_never_share_a_folder():
    with Run("deneme") as first, Run("deneme") as second:
        pass
    assert first.folder != second.folder


def test_input_is_identified_without_revealing_the_user_name(tmp_path):
    source = tmp_path / "kullanici" / "veri.csv"
    source.parent.mkdir()
    source.write_bytes(b"a,b\n")
    with Run("deneme") as run:
        run.add_input(source)
    (entry,) = saved(run)["inputs"]
    assert entry["path"] == "~/veri.csv"
    assert entry["bytes"] == 4
    assert len(entry["sha256"]) == 64


@pytest.mark.parametrize(
    "spell", [str, Path.as_posix, lambda path: str(path).lower(), lambda path: repr(str(path))]
)
def test_user_name_is_hidden_however_the_path_is_written(tmp_path, spell):
    path = spell(tmp_path / "kullanici" / "veri.csv")
    with pytest.raises(OSError, match="açılamadı"), Run("deneme") as run:
        raise OSError(f"{path} açılamadı")
    assert "kullanici" not in saved(run)["error"]
