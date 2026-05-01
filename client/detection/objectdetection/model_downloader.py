"""
YOLO OpenVINO model bootstrap utilities.

Ensures the quantized YOLO model files exist locally before runtime tries to
load them via Ultralytics.

Behavior
--------
1. If all required files already exist, return True immediately.
2. If any file is missing and base_url is provided, download files.
3. If files are still missing, return False.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional

from app.core.config import PRETRAINED_MODEL_DIR
from app.utils.logger import debug_logger


_DEFAULT_MODEL_DIR: Path = (
    PRETRAINED_MODEL_DIR / "YOLO" / "yolo26s_int8_openvino_model"
)
_REQUIRED_FILES = ("yolo26s.xml", "yolo26s.bin", "metadata.yaml")


def _normalise_base_url(url: str) -> str:
    return url.rstrip("/")


def _all_present(model_dir: Path) -> bool:
    return all((model_dir / fname).exists() for fname in _REQUIRED_FILES)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    debug_logger.info("[YoloModelDownloader] Downloading %s", url)
    with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as fh:
        fh.write(resp.read())
    debug_logger.info("[YoloModelDownloader] Saved -> %s", dest)


def _download_missing_files(model_dir: Path, base_url: str) -> bool:
    ok = True
    for fname in _REQUIRED_FILES:
        dest = model_dir / fname
        if dest.exists():
            continue
        file_url = f"{base_url}/{fname}"
        try:
            _download_file(file_url, dest)
        except Exception as exc:
            ok = False
            debug_logger.error(
                "[YoloModelDownloader] Failed to download %s: %s", file_url, exc
            )
    return ok


def ensure_yolo_model(
    model_path: Optional[str] = None,
    base_url: Optional[str] = None,
) -> bool:
    """
    Ensure required YOLO OpenVINO files are present locally.

    Parameters
    ----------
    model_path:
        Optional absolute/relative path to the YOLO model directory.
        Defaults to ``pretrained_model/YOLO/yolo26s_int8_openvino_model``.
    base_url:
        Optional base URL that hosts the YOLO OpenVINO files.

    Returns
    -------
    bool
        True if all required files are present after bootstrap, else False.
    """
    target_dir = Path(model_path) if model_path else _DEFAULT_MODEL_DIR

    if _all_present(target_dir):
        debug_logger.info(
            "[YoloModelDownloader] YOLO model files already present. Skipping download."
        )
        return True

    target_dir.mkdir(parents=True, exist_ok=True)

    raw_base_url = (base_url or "").strip()
    if not raw_base_url:
        debug_logger.warning(
            "[YoloModelDownloader] Missing files in %s but YOLO model base URL is not configured.",
            target_dir,
        )
        return False

    base_url = _normalise_base_url(raw_base_url)
    debug_logger.info(
        "[YoloModelDownloader] Missing YOLO files detected. Downloading into %s ...",
        target_dir,
    )

    _download_missing_files(target_dir, base_url)

    if _all_present(target_dir):
        debug_logger.info("[YoloModelDownloader] YOLO model bootstrap complete.")
        return True

    debug_logger.warning(
        "[YoloModelDownloader] One or more YOLO model files are still missing in %s.",
        target_dir,
    )
    return False
