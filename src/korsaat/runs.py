"""Ölçüm kayıtları.

`with Run(...)` bloğu bitince runs/<zaman>-<ad>/run.json yazılır. README'ye giren her sayı bu
dosyalardan birine dayanır: hangi kod, hangi ayar ve hangi veriyle çıktığı oradan okunur.
Ana depodaki ilerleme panosu da bu dosyaları okur; alan adı değişirse pano da güncellenmeli.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from types import TracebackType
from typing import Any, Self

ROOT = Path(__file__).resolve().parents[2]
TRACKED_PACKAGES = ("numpy", "scipy", "torch", "ultralytics", "onnxruntime", "transformers")


class Run:
    """Tek bir ölçüm. Büyük çıktılar `folder` içine yazılabilir; git'e yalnız run.json girer."""

    folder: Path

    def __init__(
        self,
        name: str,
        *,
        gate: str | None = None,
        params: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        self.record: dict[str, Any] = {
            "name": name,
            "gate": gate,
            "params": params or {},
            "seed": seed,
            "metrics": {},
            "inputs": [],
        }

    def log(self, **metrics: float) -> None:
        for name, value in metrics.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} geçerli bir sayı değil: {value}")
            self.record["metrics"][name] = float(value)

    def add_input(self, path: Path) -> None:
        """Ölçümün dayandığı dosyayı özetiyle kaydeder. Veri binlerce dosyaysa listesini ver."""
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        self.record["inputs"].append(
            {"path": _private(path), "bytes": path.stat().st_size, "sha256": digest}
        )

    def __enter__(self) -> Self:
        started = datetime.now(UTC)
        self.folder = _new_folder(f"{started:%Y%m%d-%H%M%S}-{self.record['name']}")
        self.record |= {
            "started_at": started.isoformat(timespec="seconds"),
            "command": _private(" ".join(sys.argv)),
            "code": _code_version(),
            "python": platform.python_version(),
            "packages": _package_versions(),
        }
        self._clock = time.perf_counter()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.record["seconds"] = round(time.perf_counter() - self._clock, 1)
        self.record["status"] = "ok" if error is None else "failed"
        if error is not None:
            self.record["error"] = _private(f"{type(error).__name__}: {error}")
        text = json.dumps(self.record, ensure_ascii=False, indent=2, default=str)
        (self.folder / "run.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def _new_folder(name: str) -> Path:
    """Aynı saniyede başlayan ölçümler birbirinin üzerine yazmasın diye gerekirse sayı ekler."""
    for attempt in range(1, 100):
        folder = ROOT / "runs" / (name if attempt == 1 else f"{name}-{attempt}")
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder
    raise FileExistsError(f"runs/{name} için boş klasör adı bulunamadı.")


def _private(value: Path | str) -> str:
    """Kayıtlar git'e girer; bilgisayardaki kullanıcı adı yola yazılmaz."""
    text = re.sub(r"\\+", "/", str(value))  # hata iletileri ters bölüyü çift yazar
    for folder, short in ((ROOT, "."), (Path.home(), "~")):
        text = re.sub(re.escape(folder.as_posix()), short, text, flags=re.IGNORECASE)
    return text


def _code_version() -> dict[str, Any]:
    """Commit kimliği ve kodda commit edilmemiş değişiklik olup olmadığı."""
    changes = _git("status", "--porcelain", "--", "src", "scripts", "pyproject.toml", "uv.lock")
    return {"commit": _git("rev-parse", "--short=12", "HEAD"), "dirty": bool(changes)}


def _git(*args: str) -> str | None:
    if shutil.which("git") is None:
        return None
    done = subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, encoding="utf-8"
    )
    return done.stdout.strip() if done.returncode == 0 else None


def _package_versions() -> dict[str, str]:
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions
