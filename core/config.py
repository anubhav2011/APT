"""
Configuration settings for the AI Proctoring application.
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union
from datetime import date
from dotenv import load_dotenv
import os

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]
# OpenVINO / other pretrained weights live here; `intel/` holds Intel OMZ models.
PRETRAINED_MODEL_DIR: Path = ROOT_DIR / "pretrained_model"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "y", "on")


@dataclass
class CORSConfig:
    ALLOW_ORIGINS: list = None
    ALLOW_CREDENTIALS: bool = True
    ALLOW_METHODS: list = None
    ALLOW_HEADERS: list = None

    def __post_init__(self):
        if self.ALLOW_ORIGINS is None:
            self.ALLOW_ORIGINS = ["*"]
        if self.ALLOW_METHODS is None:
            self.ALLOW_METHODS = ["*"]
        if self.ALLOW_HEADERS is None:
            self.ALLOW_HEADERS = ["*"]


@dataclass
class RateLimitConfig:
    """Rate Limiting Configuration settings"""
    REQUESTS_PER_MINUTE: int = 62
    WINDOW_SIZE_SECONDS: int = 60
    ENABLED: bool = True


@dataclass
class PathConfig:
    """Path Configuration settings (LOG_DIR follows LOG_FILE; see app.utils.logger)."""
    ROOT_DIR: str = ROOT_DIR

    @property
    def LOG_DIR(self) -> str:
        lf = (os.getenv("LOG_FILE") or "").strip()
        if lf:
            p = Path(lf)
            if not p.is_absolute():
                p = Path(str(self.ROOT_DIR)) / p
            return str(p.resolve().parent)
        return str((Path(str(self.ROOT_DIR)) / "debug_logs").resolve())

    @property
    def debug_logs_dir(self) -> str:
        return self.LOG_DIR

    @property
    def debug_logs_file(self) -> str:
        return str(Path(self.LOG_DIR) / "debug_logs_{}.log")


class ProctoringDatabaseConfig:
    """
    Database configuration for the AI Proctoring System.
    """

    @property
    def HOST(self) -> str:
        return os.getenv("MYSQL_HOST", "localhost")

    @property
    def PORT(self) -> int:
        return int(os.getenv("MYSQL_PORT", "3306") or "3306")

    @property
    def USER(self) -> str:
        return os.getenv("MYSQL_USER", "root")

    @property
    def PASSWORD(self) -> str:
        return os.getenv("MYSQL_PASSWORD", "").strip()

    @property
    def DATABASE(self) -> str:
        return os.getenv("MYSQL_DATABASE", "proctoring")

    @property
    def connection_url(self) -> str:
        return (
            f"mysql+pymysql://{self.USER}:{self.PASSWORD}"
            f"@{self.HOST}:{self.PORT}/{self.DATABASE}"
        )

    def as_dict(self) -> dict:
        return {
            "host": self.HOST,
            "port": self.PORT,
            "user": self.USER,
            "password": self.PASSWORD,
            "database": self.DATABASE,
        }


class S3Config:
    """S3 configuration for video evidence storage."""

    @property
    def BUCKET_NAME(self) -> str:
        return (
                os.getenv("S3_BUCKET_NAME")
                or os.getenv("AWS_STORAGE_BUCKET_NAME")
                or ""
        ).strip()

    @property
    def REGION_NAME(self) -> str:
        return (os.getenv("AWS_REGION") or "").strip()

    @property
    def ACCESS_KEY_ID(self) -> str:
        return (os.getenv("AWS_ACCESS_KEY_ID") or "").strip()

    @property
    def SECRET_ACCESS_KEY(self) -> str:
        return (os.getenv("AWS_SECRET_ACCESS_KEY") or "").strip()

    @property
    def SESSION_TOKEN(self) -> str:
        return (os.getenv("AWS_SESSION_TOKEN") or "").strip()

    @property
    def PREFIX_ROOT(self) -> str:
        default_prefix = "data/recording-assets/ai/beam"
        return (
                os.getenv("S3_PREFIX_ROOT")
                or os.getenv("AWS_STORAGE_PATH")
                or default_prefix
        ).strip().strip("/")


class BasicAuthConfig:
    """HTTP Basic auth credentials for protected routes."""

    @property
    def USERNAME(self) -> str:
        return (
            os.getenv("AUTH_USERNAME")
            or os.getenv("BASIC_AUTH_USERNAME")
            or "admin"
        ).strip()

    @property
    def PASSWORD(self) -> str:
        return (
            os.getenv("AUTH_PASSWORD")
            or os.getenv("BASIC_AUTH_PASSWORD")
            or "admin"
        ).strip()


@dataclass
class MediaPipeDetectionConfig:
    """MediaPipe-specific face detection, mesh indices, and gaze/head thresholds."""

    # ── Detection Confidence ──────────────────────────────────────────────
    MIN_DETECTION_CONFIDENCE: float = 0.70
    MIN_TRACKING_CONFIDENCE: float = 0.70

    # ── FaceMesh (468 landmarks) — indices & solvePnP head-pose model ───────
    FACE_MESH_LEFT_EYE_INDICES: Tuple[int, ...] = (
        33, 133, 160, 159, 158, 144, 145, 153,
    )
    FACE_MESH_RIGHT_EYE_INDICES: Tuple[int, ...] = (
        362, 263, 387, 386, 385, 373, 374, 380,
    )
    FACE_MESH_LEFT_IRIS_INDICES: Tuple[int, ...] = (474, 475, 476, 477)
    FACE_MESH_RIGHT_IRIS_INDICES: Tuple[int, ...] = (469, 470, 471, 472)
    FACE_MESH_LEFT_EYE_CORNER_INDICES: Tuple[int, ...] = (33, 133)
    FACE_MESH_RIGHT_EYE_CORNER_INDICES: Tuple[int, ...] = (362, 263)
    HEAD_POSE_LANDMARK_INDICES: Tuple[int, ...] = (1, 152, 33, 263, 61, 291)
    HEAD_POSE_MODEL_POINTS_MM: Tuple[Tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    )

    # ── Gaze & Head Pose (degrees) ────────────────────────────────────────
    GAZE_HORIZONTAL_THRESHOLD: float = 8.0
    GAZE_VERTICAL_THRESHOLD: float = 8.0
    HEAD_YAW_THRESHOLD: float = 28.0
    HEAD_PITCH_THRESHOLD: float = 28.0
    HEAD_ROLL_THRESHOLD: float = 18.0

    # ── Eye Aspect Ratio (EAR) ────────────────────────────────────────────
    EYE_ASPECT_RATIO_THRESHOLD: float = 0.18
    MIN_IRIS_VISIBILITY: float = 0.45
    BLINK_EAR_THRESHOLD: float = 0.14

    # ── Confidence Multipliers ────────────────────────────────────────────
    GAZE_CONFIDENCE_MULTIPLIER: float = 1.0
    POSE_CONFIDENCE_MULTIPLIER: float = 1.0

    # ── Frame Quality ─────────────────────────────────────────────────────
    MIN_CONFIDENCE_THRESHOLD: float = 0.45
    EYE_MIN_CONFIDENCE_THRESHOLD: float = 0.35

    # Same bands as IntelDetectionConfig; used by velocity labelling in detection_service.
    VELOCITY_SLOW_MAX: float = 8.0
    VELOCITY_MODERATE_MAX: float = 25.0


@dataclass
class IntelDetectionConfig:
    """
    Intel OpenVINO-specific detection thresholds and OMZ / runtime settings.

    Threshold rationale
    -------------------
    - gaze-estimation-adas-0002 has ~3-8° native angular error
      (IEEE TPAMI gaze survey; model card reports average angular error).
    - head-pose-estimation-adas-0001 error grows with pose magnitude;
      accuracy is lowest at the very extremes you most need to detect.
    - All primary thresholds sit comfortably above model noise floors.
    - Natural reading / thinking glances: yaw ±22°, pitch ±12° (measured
      in controlled studies with seated participants at normal desk distance).
    """

    # ── OpenVINO runtime ──────────────────────────────────────────────────────
    INTEL_DEVICE: str    = field(
        default_factory=lambda: (os.getenv("INTEL_DEVICE") or "CPU").strip()
    )
    INTEL_PRECISION: str = field(
        default_factory=lambda: (os.getenv("INTEL_PRECISION") or "FP16-INT8").strip()
    )
    INTEL_EYE_STATE_PRECISION: str = field(
        default_factory=lambda: (os.getenv("INTEL_EYE_STATE_PRECISION") or "FP16").strip()
    )
    INTEL_MODELS_DIR: str = field(
        default_factory=lambda: str(PRETRAINED_MODEL_DIR.resolve())
    )

    # ── Detection Confidence ──────────────────────────────────────────────────
    # Raised from 0.65 → 0.72 to suppress low-quality face detections
    # that produce noisy gaze/head vectors.
    MIN_DETECTION_CONFIDENCE: float  = 0.72
    MIN_TRACKING_CONFIDENCE: float   = 0.65

    # SSD face-detector score threshold (outputs confidence in [0, 1]).
    FACE_DETECTOR_CONFIDENCE_THRESHOLD: float = 0.6
    # open-closed-eye-0001: minimum P(open) to treat the eye as open.
    EYE_OPEN_PROB_THRESHOLD: float = 0.55

    # ── Gaze thresholds (degrees) ─────────────────────────────────────────────
    # Model noise floor ~3-5°; natural reading glance 8-12°.
    # Horizontal threshold at 13° gives safe margin above both noise and
    # normal reading behaviour without catching deliberate off-screen looks.
    GAZE_HORIZONTAL_THRESHOLD: float = 13.0
    # OpenVINO gaze-vector sign convention. Set to -1.0 if left/right appears
    # reversed due to camera mirroring.
    GAZE_HORIZONTAL_SIGN: float = field(
        default_factory=lambda: float((os.getenv("GAZE_HORIZONTAL_SIGN") or "-1.0").strip())
    )
 
    # Vertical: phone-reading pitch starts at ~10-14°.
    # 11° still catches the "eyes-only down" cheating pattern without
    # too many false fires from keyboard / touchpad glances.
    GAZE_VERTICAL_THRESHOLD: float   = 11.0
    # Set to -1.0 if up/down gaze appears reversed on this camera feed.
    GAZE_VERTICAL_SIGN: float = field(
        default_factory=lambda: float((os.getenv("GAZE_VERTICAL_SIGN") or "-1.0").strip())
    )

    # ── Head Pose thresholds (degrees) ────────────────────────────────────────
    # Side-glance to adjacent person begins ~22°; natural posture shift < 18°.
    HEAD_YAW_THRESHOLD: float   = 22.0
    # Set to -1.0 if head left/right appears reversed.
    HEAD_YAW_SIGN: float = field(
        default_factory=lambda: float((os.getenv("HEAD_YAW_SIGN") or "-1.0").strip())
    )
    # Phone / note reading pitch 18-25°; 20° balances sensitivity vs false rate.
    HEAD_PITCH_THRESHOLD: float = 20.0
    # Set to -1.0 if head up/down appears reversed.
    HEAD_PITCH_SIGN: float = field(
        default_factory=lambda: float((os.getenv("HEAD_PITCH_SIGN") or "-1.0").strip())
    )
    # Unnatural tilt; 15° is a clear anomaly.
    HEAD_ROLL_THRESHOLD: float  = 15.0

    # ── Eye Aspect Ratio (EAR) ────────────────────────────────────────────────
    # Raised from 0.16 → 0.18 to be consistent with MediaPipe client.
    EYE_ASPECT_RATIO_THRESHOLD: float = 0.18
    MIN_IRIS_VISIBILITY: float        = 0.42
    BLINK_EAR_THRESHOLD: float        = 0.13

    # ── Blink rate anomaly ────────────────────────────────────────────────────
    # Normal human blink rate: 10-20 blinks/min at rest.
    # Drops to 4-8 during focused reading (off-screen material).
    # Rises under stress / anxiety (deception indicator).
    BLINK_RATE_LOW_THRESHOLD: float  = 3.0    # blinks/min — too focused
    BLINK_RATE_HIGH_THRESHOLD: float = 35.0   # blinks/min — stress/anxiety

    # ── Confidence multipliers ────────────────────────────────────────────────
    GAZE_CONFIDENCE_MULTIPLIER: float = 1.0
    POSE_CONFIDENCE_MULTIPLIER: float = 1.0

    # ── Frame quality ─────────────────────────────────────────────────────────
    # Raised from 0.40 → 0.50 to raise quality bar for general events.
    MIN_CONFIDENCE_THRESHOLD: float    = 0.50
    # Raised from 0.30 → 0.40 to raise quality bar for eye events.
    EYE_MIN_CONFIDENCE_THRESHOLD: float = 0.40

    # ── Velocity classification bands (°/s) ──────────────────────────────────
    # ≤ VELOCITY_SLOW_MAX            → "slow"
    # VELOCITY_SLOW_MAX .. MOD_MAX   → "moderate"
    # > VELOCITY_MODERATE_MAX        → "rapid"
    VELOCITY_SLOW_MAX: float     = 8.0
    VELOCITY_MODERATE_MAX: float = 25.0

    # When True, loads open-closed-eye-0001 and suppresses gaze output when eyes read closed.
    # Default off so head/gaze tracks the models without blink gating.
    ENABLE_INTEL_EYE_OPEN_GAZE_GATE: bool = field(
        default_factory=lambda: (
            (os.getenv("INTEL_ENABLE_EYE_OPEN_GAZE_GATE") or "").strip().lower()
            in ("1", "true", "yes")
        ),
    )


@dataclass
class ObjectDetectionConfig:
    """YOLO object-detection thresholds and model tuning parameters."""

    YOLO_MODEL_PATH: str = str(
        (PRETRAINED_MODEL_DIR / "YOLO" / "yolo26s_int8_openvino_model").resolve()
    )
    # Keep model source URL in code config (not env files).
    # Update this value to your hosted directory that contains:
    # yolo26s.xml, yolo26s.bin, metadata.yaml
    YOLO_MODEL_BASE_URL: str = "https://drive.google.com/uc?export=download&id=1BGqmGnMf2mn3QDtpV2T2KVHsj8nBXh8-"
    YOLO_MODEL_CONF: float = 0.15
    YOLO_MODEL_IOU: float = 0.45
    YOLO_IMGSZ: int = 640
    YOLO_FRAME_STRIDE: int = 3

    YOLO_TARGET_CLASSES: Dict[int, str] = field(default_factory=lambda: {
        0: "person",
        63: "laptop",
        67: "cell phone",
        73: "book",
    })
    YOLO_MIN_CONF_BY_LABEL: Dict[str, float] = field(default_factory=lambda: {
        "cell phone": 0.22,
        "person": 0.55,
        "laptop": 0.30,
        "book": 0.45,
    })
    YOLO_MIN_CONF_LABEL_FALLBACK: float = 0.25

    YOLO_INIT_DURATION_SEC: float = 20.0
    YOLO_GRID_SIZE: int = 100
    YOLO_MOVE_THRESH: float = 80.0
    YOLO_PIXEL_TOL: float = 60.0
    YOLO_MISS_TOLERANCE_SEC: float = 2.0
    YOLO_STATIC_BACKGROUND_SUPPRESSION: bool = True

    YOLO_FLAG_THRESHOLDS: Dict[str, int] = field(default_factory=lambda: {
        "multi_person": 20,
        "cell_phone": 3,
        "laptop": 2,
        "book": 5,
    })

    YOLO_FACE_HEIGHT_RATIO: float = 0.28
    YOLO_FACE_TOP_OFFSET: float = 0.20
    YOLO_FACE_HALF_W_RATIO: float = 0.25
    YOLO_FACE_IOU_THRESH: float = 0.0
    YOLO_FACE_SENSITIVE_LABELS: Tuple[str, ...] = ("cell phone", "book")


@dataclass
class ProctoringConfig:
    # ── Video Processing ──────────────────────────────────────────────────
    MAX_FRAME_DIMENSION: int   = 1280
    TARGET_FPS: int            = 18
    WARMUP_SECONDS: float      = 3.0

    # ── Detection Client Selection ─────────────────────────────────────────
    DETECTION_CLIENT: str = os.getenv("DETECTION_CLIENT", "mediapipe").strip().lower()

    # ── Detection Config (auto-selected based on DETECTION_CLIENT) ────────
    _detection_config: Optional[Union[MediaPipeDetectionConfig, IntelDetectionConfig]] = None

    # ── Shared Temporal/Violation Thresholds (model-independent) ──────────
    BLINK_MIN_DURATION: float = 0.05
    BLINK_MAX_DURATION: float = 0.35
    NORMAL_BLINK_RATE_MIN: int = 5
    NORMAL_BLINK_RATE_MAX: int = 30
    ABNORMAL_BLINK_WINDOW: float = 60.0

    # ── Temporal Consistency ──────────────────────────────────────────────
    MIN_EVENT_DURATION: float = 1.0
    EYE_MIN_EVENT_DURATION: float = 1.0
    # Frames the same direction must persist before ViolationTracker starts an event (1 = off).
    VIOLATION_HYSTERESIS_FRAMES: int = 1
    EVENT_GAP_TOLERANCE: float = 0.55
    # Hysteresis: pitch direction stays latched until |pitch| drops this far below threshold.
    PITCH_DIRECTION_RELEASE_MARGIN_DEG: float = 2.0

    # ── Frame quality gate (_validate_frame) ─────────────────────────────────
    FRAME_VALIDATION_MIN_MEAN_GRAY: float = 1.0
    FRAME_VALIDATION_MIN_STD_GRAY: float = 1.0

    # ── Movement Velocity (Cheat Pattern Detection) ────────────────────────
    MIN_VELOCITY_THRESHOLD: float = 5.0
    SUSPICIOUS_VELOCITY_THRESHOLD: float = 25.0
    HIGH_RISK_VELOCITY_THRESHOLD: float = 50.0
    VELOCITY_HISTORY_SIZE: int = 10

    # ── Occlusion & Multi-Face ─────────────────────────────────────────────
    FACE_OCCLUSION_THRESHOLD: float = 0.35
    MIN_MULTIPLE_FACE_DURATION: float = 0.2

    # ── Face Missing ──────────────────────────────────────────────────────
    # Events shorter than this are dropped after a segment closes (noise filter).
    FACE_MISSING_MIN_DURATION: float = 4.0

    # ── High-risk Report Filter ───────────────────────────────────────────
    REPORT_ONLY_HIGH_RISK: bool = False
    MIN_HEAD_INTENSITY_HIGH_RISK: float = 28.0
    MIN_EYE_INTENSITY_HIGH_RISK: float = 8.0
    MIN_HEAD_DURATION_HIGH_RISK: float = 0.8

    # ── Evidence Storage ──────────────────────────────────────────────────
    STORE_EVIDENCE_FRAMES: bool = True
    MAX_EVIDENCE_FRAMES_PER_ALERT: int = 3

    # ── Processing Limits ─────────────────────────────────────────────────
    ENABLE_ASYNC_PROCESSING: bool  = True
    MAX_VIDEO_SIZE_MB: int         = 500
    ALLOWED_VIDEO_FORMATS: list    = None

    # ── Object Detection Runtime Switches ───────────────────────────────
    ENABLE_YOLO_OBJECT_DETECTION: bool = False
    OBJECT_DETECTION_CONFIG: ObjectDetectionConfig = field(
        default_factory=ObjectDetectionConfig
    )

    # ── Context-aware Proctoring ──────────────────────────────────────────
    SAFE_DOWN_MAX_VELOCITY_DEG_PER_S: float = 4.0
    SAFE_DOWN_MAX_DURATION_SEC: float = 2.5
    SAFE_DOWN_MAX_PITCH_DEG: float = 14.0
    MIN_HEAD_INTENSITY_HIGH_RISK_PITCH: float = 22.0

    # ── Parallel Video Processing ─────────────────────────────────────────
    ENABLE_PARALLEL_PROCESSING: bool = False

    # ── Burst Detection ───────────────────────────────────────────────────
    BURST_WINDOW_SEC: float = 20.0
    BURST_MIN_EVENTS: int = 4

    # ── Cheating Likeliness Scoring Weights ───────────────────────────────
    WEIGHT_HRD: float = 0.30
    WEIGHT_ERD: float = 0.40
    WEIGHT_RTR: float = 0.20
    WEIGHT_BF: float = 0.10
    HIGH_RISK_EVENT_MULTIPLIER: float = 2.0

    # ── Legacy Scoring ────────────────────────────────────────────────────
    SCORE_LINEAR_SCALE: float = 3.6
    SCORE_LINEAR_OFFSET: float = 1.0
    FACE_RATIO_PENALTY_THRESHOLD: float = 0.04
    FACE_RATIO_PENALTY_MULTIPLIER: float = 20.0

    # ── Risk Levels ───────────────────────────────────────────────────────
    RISK_LOW_MAX: int = 30
    RISK_MODERATE_MAX: int = 60
    RISK_SUSPICIOUS_MAX: int = 80

    WEIGHT_GAZE: float = 0.35
    WEIGHT_HEAD: float = 0.40
    WEIGHT_FACE: float = 0.25

    COUNT_WEIGHT_EYE_GAZE: float = 1.1
    COUNT_WEIGHT_MILD_HEAD: float = 0.6
    COUNT_WEIGHT_MAJOR_HEAD: float = 1.3
    COUNT_WEIGHT_FACE_MISSING: float = 4.0
    COUNT_WEIGHT_MULTIPLE_FACES: float = 6.0

    DURATION_WEIGHT_MILD: float = 0.2
    DURATION_WEIGHT_SUSPICIOUS: float = 0.5
    DURATION_WEIGHT_HIGH_RISK: float = 1.0

    INTENSITY_WEIGHT_SLIGHT: float = 0.3
    INTENSITY_WEIGHT_MODERATE: float = 0.7
    INTENSITY_WEIGHT_EXTREME: float = 1.4

    def __post_init__(self):
        if self.ALLOWED_VIDEO_FORMATS is None:
            self.ALLOWED_VIDEO_FORMATS = ['.mp4', '.avi', '.mov', '.webm', '.mkv']

        # Auto-select detection config based on DETECTION_CLIENT
        self._init_detection_config()

    def _init_detection_config(self) -> None:
        """Initialize the appropriate detection config based on DETECTION_CLIENT."""
        if self.DETECTION_CLIENT == "intel":
            self._detection_config = IntelDetectionConfig()
        else:
            self._detection_config = MediaPipeDetectionConfig()

    def get_detection_config(
        self,
    ) -> Union[MediaPipeDetectionConfig, IntelDetectionConfig]:
        """Active backend: :class:`MediaPipeDetectionConfig` or :class:`IntelDetectionConfig`."""
        if self._detection_config is None:
            self._init_detection_config()
        return self._detection_config

    def get_default_thresholds(self) -> Dict[str, float]:
        """Return thresholds for the active detection client."""
        cfg = self.get_detection_config()
        return {
            'eye_horizontal': cfg.GAZE_HORIZONTAL_THRESHOLD,
            'eye_vertical': cfg.GAZE_VERTICAL_THRESHOLD,
            'yaw': cfg.HEAD_YAW_THRESHOLD,
            'pitch': cfg.HEAD_PITCH_THRESHOLD,
            'roll': cfg.HEAD_ROLL_THRESHOLD,
            'min_event_duration': self.MIN_EVENT_DURATION,
            'pitch_release_margin_deg': self.PITCH_DIRECTION_RELEASE_MARGIN_DEG,
        }

    def get_object_detection_config(self) -> ObjectDetectionConfig:
        """Return object-detection tuning config."""
        return self.OBJECT_DETECTION_CONFIG

    def __getattr__(self, name: str):
        """Backwards-compatible access for existing YOLO_* lookups."""
        if name.startswith("YOLO_"):
            obj_cfg = object.__getattribute__(self, "OBJECT_DETECTION_CONFIG")
            if hasattr(obj_cfg, name):
                return getattr(obj_cfg, name)
        raise AttributeError(f"{self.__class__.__name__!s} has no attribute {name!r}")


class SchedulerConfig:
    """APScheduler settings for the proctoring background job."""
    MAX_RETRIES: int = 3

    @property
    def MIN_INTERVIEW_CREATED_DATE(self) -> Optional[str]:
        """
        Optional cutoff date (YYYY-MM-DD) used by the scheduler eligibility query.

        If set, the scheduler will only pick interviews whose `ai_interview_status.created`
        is on/after this date (date comparison).
        """
        raw = (os.getenv("SCHEDULER_MIN_INTERVIEW_CREATED_DATE") or "").strip()
        if not raw:
            return None
        # Validate format early so we fail fast on misconfiguration.
        date.fromisoformat(raw)  # raises ValueError if invalid
        return raw

    @property
    def INTERVAL_SECONDS(self) -> int:
        raw = os.getenv("SCHEDULER_INTERVAL_SECONDS", "3600") or "3600"
        return max(1, int(raw))

    @property
    def TIMEZONE(self) -> str:
        return (os.getenv("SCHEDULER_TIMEZONE", "UTC") or "UTC").strip()

    @property
    def JOB_COALESCE(self) -> bool:
        v = (os.getenv("SCHEDULER_JOB_COALESCE", "true") or "true").strip().lower()
        return v in ("1", "true", "yes", "y")

    @property
    def JOB_MAX_INSTANCES(self) -> int:
        raw = os.getenv("SCHEDULER_JOB_MAX_INSTANCES", "1") or "1"
        return max(1, int(raw))


# ── Singleton Instances ───────────────────────────────────────────────────────

PATH_CONFIG = PathConfig()
CORS_CONFIG = CORSConfig()
RATE_LIMIT_CONFIG = RateLimitConfig()
PROCTORING_CONFIG = ProctoringConfig()
S3_CONFIG = S3Config()
BASIC_AUTH_CONFIG = BasicAuthConfig()
PROCTORING_DB_CONFIG = ProctoringDatabaseConfig()
SCHEDULER_CONFIG     = SchedulerConfig()