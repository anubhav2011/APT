# object_detection_service.py
"""
YOLO-based object detection for proctoring (person, laptop, phone, book).
Runs on the same cropped frame as MediaPipe; stateful event aggregation per video.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, DefaultDict, Deque, Dict, FrozenSet, List, Optional, Set, Tuple

import cv2
import numpy as np

from app.client.detection.factory import get_object_detection_client

# Stored as proctoring_events_logs.event_type (only name + time + duration + confidence in DB)
INTERNAL_TO_GESTURE: Dict[str, str] = {
    "multi_person": "multi_person",
    "cell_phone": "cell_phone",
    "laptop": "laptop",
    "book": "book",
}

YOLO_DB_EVENT_TYPES: FrozenSet[str] = frozenset(INTERNAL_TO_GESTURE.values())


def _hhmmss_to_seconds(s: str) -> float:
    parts = (s or "").strip().split(":")
    if len(parts) == 3:
        try:
            h, m, sec = int(parts[0]), int(parts[1]), float(parts[2])
            return float(h * 3600 + m * 60 + sec)
        except (ValueError, TypeError):
            pass
    if len(parts) == 2:
        try:
            return float(int(parts[0]) * 60 + float(parts[1]))
        except (ValueError, TypeError):
            pass
    try:
        return max(0.0, float(s))
    except (ValueError, TypeError):
        return 0.0


def _format_hhmmss(seconds: float) -> str:
    t = int(max(0.0, seconds))
    return f"{t // 3600:02d}:{(t % 3600) // 60:02d}:{t % 60:02d}"


def _video_ts_from_seconds(total_seconds: float) -> str:
    """M:SS.ss for DB uniqueness vs pure integer seconds."""
    total_seconds = max(0.0, float(total_seconds))
    m = int(total_seconds // 60)
    s = total_seconds - m * 60
    return f"{m}:{s:05.2f}"


def _fast_overlap(box_a: List[int], box_b: List[int]) -> bool:
    return not (
        box_a[0] > box_b[2] or box_a[2] < box_b[0] or
        box_a[1] > box_b[3] or box_a[3] < box_b[1]
    )


def _get_iou(box_a: List[int], box_b: List[int]) -> float:
    if not _fast_overlap(box_a, box_b):
        return 0.0
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / float(area_a + area_b - inter)


def _filter_duplicate_persons(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    persons = [d for d in detections if d["label"] == "person"]
    others = [d for d in detections if d["label"] != "person"]
    final: List[Dict[str, Any]] = []
    for p in persons:
        duplicate = False
        for fp in final:
            if _get_iou(p["bbox"], fp["bbox"]) > 0.6:
                duplicate = True
                if p["conf"] > fp["conf"]:
                    fp.update(p)
                break
        if not duplicate:
            final.append(p)
    return final + others


def _get_face_box(
    person_bbox: List[int],
    frame_w: int,
    frame_h: int,
    face_height_ratio: float,
    face_top_offset: float,
    face_half_w_ratio: float,
) -> List[int]:
    x1, y1, x2, y2 = person_bbox
    pw = x2 - x1
    ph = y2 - y1
    top_offset = int(ph * face_top_offset)
    face_height = int(ph * face_height_ratio)
    fy1 = y1 + top_offset
    fy2 = fy1 + face_height
    cx = (x1 + x2) // 2
    face_half_w = int(pw * face_half_w_ratio)
    fx1 = max(0, cx - face_half_w)
    fx2 = min(frame_w, cx + face_half_w)
    fy2 = min(frame_h, fy2)
    return [fx1, fy1, fx2, fy2]


def _is_in_face_region(
    obj_bbox: List[int],
    face_boxes: List[List[int]],
    face_iou_thresh: float,
) -> bool:
    for fb in face_boxes:
        if not _fast_overlap(obj_bbox, fb):
            continue
        if _get_iou(obj_bbox, fb) > face_iou_thresh:
            return True
    return False


class ObjectDetectionSession:
    """
    Per-video session: run YOLO on selected frames and aggregate object events.
    """

    def __init__(self, config) -> None:
        self.config = config
        self._client = get_object_detection_client(config)

        self.object_history: DefaultDict[Any, Deque[Tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=5)
        )
        self.background_objects: Set[Any] = set()
        self.last_seen_time: Dict[str, float] = {}
        self.counters: DefaultDict[str, int] = defaultdict(int)

        self.event_log: List[Dict[str, Any]] = []
        self.event_active: Dict[str, bool] = {}
        self.event_start_time: Dict[str, float] = {}
        self.event_max_conf: Dict[str, float] = {}
        self.event_max_bbox: Dict[str, Optional[List[int]]] = {}

        odc = config.get_object_detection_config()
        ft = odc.YOLO_FLAG_THRESHOLDS
        self.flag_thresholds: Dict[str, int] = {str(k): int(v) for k, v in ft.items()}

        self.face_sensitive = set(odc.YOLO_FACE_SENSITIVE_LABELS)

    @property
    def enabled(self) -> bool:
        return self._client.enabled

    def _is_static(self, key: Any) -> bool:
        pts = self.object_history[key]
        if len(pts) < 4:
            return False

        pixel_tol = float(self.config.YOLO_PIXEL_TOL)
        move_thresh = float(self.config.YOLO_MOVE_THRESH)

        movement, valid = 0, 0
        for i in range(1, len(pts)):
            dx = pts[i][0] - pts[i - 1][0]
            dy = pts[i][1] - pts[i - 1][1]
            dist_sq = dx * dx + dy * dy
            if dist_sq < pixel_tol * pixel_tol:
                continue
            movement += dist_sq
            valid += 1

        if valid == 0:
            return True
        return (movement / valid) < (move_thresh * move_thresh)

    def _check_events(self, detections: List[Dict[str, Any]], video_time: float) -> None:
        labels = [d["label"] for d in detections]
        person_count = labels.count("person")

        events = {
            "multi_person": person_count > 1,
            "cell_phone": "cell phone" in labels,
            "book": "book" in labels,
            "laptop": "laptop" in labels,
        }

        def _bump(key: str, conf: float, bbox: List[int]) -> None:
            if conf > float(self.event_max_conf.get(key, 0.0)):
                self.event_max_conf[key] = float(conf)
                self.event_max_bbox[key] = list(bbox)

        for d in detections:
            lab = d["label"]
            if lab == "cell phone":
                _bump("cell_phone", float(d["conf"]), d["bbox"])
            elif lab in ("laptop", "book"):
                _bump(lab, float(d["conf"]), d["bbox"])

        if events["multi_person"]:
            persons = sorted(
                [x for x in detections if x["label"] == "person"],
                key=lambda x: x["conf"],
                reverse=True,
            )
            if len(persons) > 1:
                second = persons[1]
                if second["conf"] > self.event_max_conf.get("multi_person", 0.0):
                    self.event_max_conf["multi_person"] = float(second["conf"])
                    self.event_max_bbox["multi_person"] = list(second["bbox"])

        miss_tol = float(self.config.YOLO_MISS_TOLERANCE_SEC)

        for event, detected in events.items():
            if detected:
                self.counters[event] += 1
                self.last_seen_time[event] = video_time

            if not self.event_active.get(event, False):
                thresh = int(self.flag_thresholds.get(event, 999999))
                if self.counters[event] >= thresh:
                    self.event_active[event] = True
                    self.event_start_time[event] = video_time
                    self.event_max_conf.setdefault(event, 0.0)
                    self.event_max_bbox.setdefault(event, None)

            if self.event_active.get(event, False):
                last_seen = self.last_seen_time.get(event, video_time)
                if video_time - last_seen > miss_tol:
                    start = self.event_start_time[event]
                    duration = video_time - start
                    if duration > 0.5:
                        self.event_log.append({
                            "event": event,
                            "start": _format_hhmmss(start),
                            "duration": round(duration, 2),
                            "conf": float(self.event_max_conf.get(event, 0.0)),
                            "bbox": self.event_max_bbox.get(event),
                        })

                    self.event_active[event] = False
                    self.event_start_time.pop(event, None)
                    self.event_max_conf.pop(event, None)
                    self.event_max_bbox.pop(event, None)
                    self.counters[event] = 0

    def _flush_active_events(self, video_time: float) -> None:
        for event, active in list(self.event_active.items()):
            if not active:
                continue
            start = self.event_start_time.get(event, video_time)
            duration = video_time - start
            self.event_log.append({
                "event": event,
                "start": _format_hhmmss(start),
                "duration": round(duration, 2),
                "conf": float(self.event_max_conf.get(event, 0.0)),
                "bbox": self.event_max_bbox.get(event),
            })

    def process_frame(self, frame_bgr: np.ndarray, video_time_sec: float) -> None:
        if not self.enabled or frame_bgr is None or frame_bgr.size == 0:
            return

        detections = self._client.predict(frame_bgr)

        if not detections:
            return

        detections = _filter_duplicate_persons(detections)

        fh, fw = frame_bgr.shape[:2]
        face_boxes = [
            _get_face_box(
                d["bbox"],
                fw,
                fh,
                float(self.config.YOLO_FACE_HEIGHT_RATIO),
                float(self.config.YOLO_FACE_TOP_OFFSET),
                float(self.config.YOLO_FACE_HALF_W_RATIO),
            )
            for d in detections if d["label"] == "person"
        ]

        face_iou = float(self.config.YOLO_FACE_IOU_THRESH)
        detections = [
            d for d in detections
            if d["label"] == "person"
            or d["label"] not in self.face_sensitive
            or not _is_in_face_region(d["bbox"], face_boxes, face_iou)
        ]

        init_dur = float(self.config.YOLO_INIT_DURATION_SEC)
        grid = int(self.config.YOLO_GRID_SIZE)

        filtered: List[Dict[str, Any]] = []
        for d in detections:
            label = d["label"]
            cx, cy = d["center"]
            key = (label, int(cx / grid), int(cy / grid))
            self.object_history[key].append((cx, cy))

            if label == "person":
                filtered.append(d)
                continue

            if bool(self.config.YOLO_STATIC_BACKGROUND_SUPPRESSION):
                if self._is_static(key):
                    if video_time_sec < init_dur:
                        self.background_objects.add(key)
                    elif key in self.background_objects:
                        continue
                    else:
                        continue

            filtered.append(d)

        self._check_events(filtered, video_time_sec)

    def finalize(self, video_time_sec: float) -> None:
        """Flush open object events at end of video."""
        if not self.enabled:
            return
        self._flush_active_events(video_time_sec)

    def to_gesture_dicts(self) -> List[Dict[str, Any]]:
        """Convert internal event_log to analysis.gestures-style payloads."""
        grouped: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
        for entry in self.event_log:
            internal = str(entry.get("event", ""))
            gname = INTERNAL_TO_GESTURE.get(internal, internal)
            start_sec = _hhmmss_to_seconds(str(entry.get("start", "0:0:0")))
            conf_f = float(entry.get("conf") or 0.0)
            grouped[gname].append({
                "timestamp": _video_ts_from_seconds(start_sec),
                "duration": float(entry.get("duration") or 0.0),
                "confidence": conf_f,
            })
        return [{"name": k, "occurrence": v} for k, v in grouped.items() if v]

    def reset(self) -> None:
        self.object_history.clear()
        self.background_objects.clear()
        self.last_seen_time.clear()
        self.counters.clear()
        self.event_log.clear()
        self.event_active.clear()
        self.event_start_time.clear()
        self.event_max_conf.clear()
        self.event_max_bbox.clear()

    def cleanup(self) -> None:
        self._client.cleanup()
