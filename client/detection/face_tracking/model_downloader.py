"""
Intel OpenVINO Model Downloader
================================
Downloads all five Intel Open Model Zoo IR models required by ``IntelDetectionClient``
into ``pretrained_model/intel/<model-name>/<precision>/`` the first time the
server starts with ``DETECTION_CLIENT=intel``.

Default precision is **mixed** for efficient inference:

- ``face-detection-adas-0001``, ``facial-landmarks-35-adas-0002``,
  ``head-pose-estimation-adas-0001``, ``gaze-estimation-adas-0002``
  → **FP16-INT8** (overridable via ``INTEL_PRECISION``).

- ``open-closed-eye-0001`` → **FP16** (overridable via ``INTEL_EYE_STATE_PRECISION``).

Models downloaded
-----------------
1. face-detection-adas-0001
2. facial-landmarks-35-adas-0002
3. head-pose-estimation-adas-0001
4. gaze-estimation-adas-0002
5. open-closed-eye-0001              — eye open/closed classifier (optional but recommended)

Download strategy
-----------------
1. Try ``omz_downloader`` CLI (ships with ``openvino-dev``).
2. If the CLI is missing fall back to direct HTTPS download from the
   official Intel Open Model Zoo GitHub release assets.

The folder layout after download matches what ``IntelDetectionClient`` and
the reference ``testing.py`` expect::

    intel/
    └─ face-detection-adas-0001/
       └─ FP16-INT8/
          ├─ face-detection-adas-0001.xml
          └─ face-detection-adas-0001.bin
    └─ facial-landmarks-35-adas-0002/
       └─ FP32/
          ├─ facial-landmarks-35-adas-0002.xml
          └─ facial-landmarks-35-adas-0002.bin
    ...

Environment variable overrides
-------------------------------
INTEL_MODELS_DIR   Absolute path where the ``intel/`` tree is rooted.
                   Defaults to the directory that contains this file.
INTEL_PRECISION            Precision for the four ADAS / gaze models.
                           Default: ``FP16-INT8``.
INTEL_EYE_STATE_PRECISION  Precision for ``open-closed-eye-0001``.
                           Default: ``FP16``.
INTEL_DEVICE       Inference device (CPU / GPU / AUTO).  Default: ``CPU``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, Optional

from app.core.config import PRETRAINED_MODEL_DIR
from app.utils.logger import debug_logger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Root directory that contains the ``intel/`` model tree.
# Default: <repo-root>/pretrained_model/  (see ``app.core.config.PRETRAINED_MODEL_DIR``)
#
# Resulting model layout:
#   pretrained_model/
#     intel/<model-name>/<precision>/{model}.xml|.bin
_DEFAULT_MODELS_ROOT: Path = PRETRAINED_MODEL_DIR

# OMZ base URL for direct HTTPS fallback (commit-pinned to a stable release).
_OMZ_BASE_URL = (
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/"
    "models_slides_demos/models/intel"
)

# Models and the files we need for each (xml + bin).
_MODELS: Dict[str, Dict] = {
    "face-detection-adas-0001": {
        "files": ["face-detection-adas-0001.xml", "face-detection-adas-0001.bin"],
    },
    "facial-landmarks-35-adas-0002": {
        "files": [
            "facial-landmarks-35-adas-0002.xml",
            "facial-landmarks-35-adas-0002.bin",
        ],
    },
    "head-pose-estimation-adas-0001": {
        "files": [
            "head-pose-estimation-adas-0001.xml",
            "head-pose-estimation-adas-0001.bin",
        ],
    },
    "gaze-estimation-adas-0002": {
        "files": ["gaze-estimation-adas-0002.xml", "gaze-estimation-adas-0002.bin"],
    },
    "open-closed-eye-0001": {
        "files": ["open-closed-eye-0001.xml", "open-closed-eye-0001.bin"],
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _models_root() -> Path:
    raw = (os.getenv("INTEL_MODELS_DIR") or "").strip()
    return Path(raw) if raw else _DEFAULT_MODELS_ROOT


def _precision_for(model_name: str) -> str:
    """IR precision directory name for OMZ-hosted layout (varies per model)."""
    if model_name == "open-closed-eye-0001":
        return (os.getenv("INTEL_EYE_STATE_PRECISION") or "FP16").strip()
    return (os.getenv("INTEL_PRECISION") or "FP16-INT8").strip()


def model_dir(model_name: str) -> Path:
    """Return the directory that should contain the model's .xml / .bin files."""
    return _models_root() / "intel" / model_name / _precision_for(model_name)


def model_xml(model_name: str) -> Path:
    return model_dir(model_name) / f"{model_name}.xml"


def _all_present() -> bool:
    """Return True if every expected .xml and .bin file already exists."""
    for name in _MODELS:
        d = model_dir(name)
        for fname in _MODELS[name]["files"]:
            if not (d / fname).exists():
                return False
    return True


# ---------------------------------------------------------------------------
# Download via omz_downloader CLI
# ---------------------------------------------------------------------------

def _omz_cli_available() -> bool:
    return shutil.which("omz_downloader") is not None


def _download_via_omz_cli(output_dir: Path) -> bool:
    """
    Use ``omz_downloader`` to fetch all OMZ-listed models into *output_dir*,
    each with ``_precision_for(name)``.
    Returns True on success, False on any failure.
    """
    for name in _MODELS:
        p = _precision_for(name)
        cmd = [
            "omz_downloader",
            "--name", name,
            "--precision", p,
            "--output_dir", str(output_dir),
            "--num_attempts", "3",
        ]
        debug_logger.info(f"[IntelModelDownloader] Running: {' '.join(cmd)}")
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode != 0:
                debug_logger.warning(
                    f"[IntelModelDownloader] omz_downloader failed for {name}:\n"
                    f"{result.stderr.strip()}"
                )
                return False
            debug_logger.info(
                f"[IntelModelDownloader] omz_downloader OK for {name}"
            )
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
            debug_logger.warning(
                f"[IntelModelDownloader] omz_downloader error for {name}: {exc}"
            )
            return False
    return True


# ---------------------------------------------------------------------------
# Direct HTTPS fallback
# ---------------------------------------------------------------------------

def _https_url(model_name: str, fname: str, precision: str) -> str:
    return f"{_OMZ_BASE_URL}/{model_name}/{precision}/{fname}"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    debug_logger.info(f"[IntelModelDownloader] Downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as fh:
            fh.write(resp.read())
        debug_logger.info(f"[IntelModelDownloader] Saved → {dest}")
    except Exception as exc:
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc


def _download_via_https() -> bool:
    """
    Directly download model files over HTTPS as a fallback.
    Returns True on success, False on any failure.
    """
    for name, info in _MODELS.items():
        dest_dir = model_dir(name)
        for fname in info["files"]:
            dest = dest_dir / fname
            if dest.exists():
                debug_logger.info(
                    f"[IntelModelDownloader] Already present, skipping: {dest}"
                )
                continue
            url = _https_url(name, fname, _precision_for(name))
            try:
                _download_file(url, dest)
            except RuntimeError as exc:
                debug_logger.error(str(exc))
                return False
    return True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ensure_intel_models() -> bool:
    """
    Ensure all five Intel OpenVINO IR models exist on disk.

    Called during server startup when ``DETECTION_CLIENT=intel``.

    Returns
    -------
    bool
        ``True``  — every model file is present (either pre-existing or
                    successfully downloaded).
        ``False`` — at least one file is missing after all attempts.

    The function is idempotent: if all files already exist it returns
    ``True`` immediately without any network calls.
    """
    if _all_present():
        debug_logger.info(
            "[IntelModelDownloader] All Intel models already present. "
            "Skipping download."
        )
        return True

    output_root = _models_root()
    output_root.mkdir(parents=True, exist_ok=True)
    debug_logger.info(
        "[IntelModelDownloader] One or more Intel models missing. "
        "Downloading mixed precision "
        f"(ADAS/gaze={_precision_for('face-detection-adas-0001')}, "
        f"eye={_precision_for('open-closed-eye-0001')}) "
        f"into {output_root / 'intel'} …"
    )

    # Attempt 1 — omz_downloader CLI (preferred; resolves transitive deps).
    if _omz_cli_available():
        debug_logger.info("[IntelModelDownloader] Using omz_downloader CLI …")
        if _download_via_omz_cli(output_root) and _all_present():
            debug_logger.info("[IntelModelDownloader] CLI download complete.")
            return True
        debug_logger.warning(
            "[IntelModelDownloader] CLI download incomplete. "
            "Falling back to direct HTTPS …"
        )

    # Attempt 2 — direct HTTPS.
    debug_logger.info("[IntelModelDownloader] Using direct HTTPS download …")
    if _download_via_https() and _all_present():
        debug_logger.info("[IntelModelDownloader] HTTPS download complete.")
        return True

    missing = [
        str(model_xml(n)) for n in _MODELS if not model_xml(n).exists()
    ]
    debug_logger.error(
        "[IntelModelDownloader] Download failed. Missing files:\n  "
        + "\n  ".join(missing)
        + "\n\nManual install:\n"
        + "  pip install openvino-dev\n"
        + f"  omz_downloader --name face-detection-adas-0001 "
        + f"--precision FP16-INT8 --output_dir {output_root}\n"
        + "  (repeat for landmarks, head-pose, gaze with FP16-INT8; "
        + "open-closed-eye-0001 with --precision FP16)"
    )
    return False


def get_model_paths() -> Optional[Dict[str, str]]:
    """
    Return a dict mapping model key → absolute .xml path for all five models,
    or ``None`` if any file is missing.

    Keys: ``face_det``, ``landmarks``, ``head_pose``, ``gaze``, ``eye_state``.
    """
    mapping = {
        "face_det":  "face-detection-adas-0001",
        "landmarks": "facial-landmarks-35-adas-0002",
        "head_pose": "head-pose-estimation-adas-0001",
        "gaze":      "gaze-estimation-adas-0002",
        "eye_state": "open-closed-eye-0001",
    }
    paths: Dict[str, str] = {}
    for key, name in mapping.items():
        xml = model_xml(name)
        if not xml.exists():
            debug_logger.error(
                f"[IntelModelDownloader] Model file missing: {xml}"
            )
            return None
        paths[key] = str(xml)
    return paths
