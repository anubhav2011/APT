# detection_service.py
"""
Detection Service — Gaze detection, head pose estimation, violation tracking.

Architecture (v3.0 — pluggable detection clients):
  - Per-frame detection is fully delegated to a ``BaseDetectionClient``
    implementation selected at startup via the ``DETECTION_CLIENT`` env var.
  - Supported values: ``mediapipe`` (default), ``intel``.
  - All higher-level logic (ViolationTracker, TVT, velocity histories,
    hysteresis, gap-bridging, safe-look suppression) lives here unchanged.
  - Swapping backends requires only an env-var change; no code edits needed.
"""

import numpy as np
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from numpy.typing import NDArray

from .base_proctoring_processing_service import BaseService
from app.client.detection import get_detection_client
from app.client.detection.face_tracking.intel_client import classify_velocity


# ======================================================================
# DetectionService
# ======================================================================

class DetectionService(BaseService):
    """
    Orchestrates per-frame detection via a pluggable client and feeds
    results into the ViolationTracker state machine.

    The active detection backend is chosen by the ``DETECTION_CLIENT``
    environment variable (default: ``mediapipe``).
    """

    def __init__(self, config) -> None:
        super().__init__(config)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup(self) -> None:
        c = self.config

        # ── Detection client (pluggable backend) ──────────────────────
        self._detection_client = get_detection_client(c)

        # ── Motion history (velocity computation) ─────────────────────
        self.yaw_history = deque(maxlen=c.VELOCITY_HISTORY_SIZE)
        self.pitch_history = deque(maxlen=c.VELOCITY_HISTORY_SIZE)
        self.eye_angle_history = deque(maxlen=c.VELOCITY_HISTORY_SIZE)
        self.timestamp_history = deque(maxlen=c.VELOCITY_HISTORY_SIZE)

        # ── Violation tracker ─────────────────────────────────────────
        self.violation_tracker = ViolationTracker(self.config)

    # ------------------------------------------------------------------
    # Gaze detection — delegates to client
    # ------------------------------------------------------------------

    def detect_gaze(self, frame: NDArray[np.uint8]) -> Tuple[
        Optional[float], Optional[float], int,
        Optional[Tuple[float, float]], float, float,
    ]:
        return self._detection_client.detect_gaze(frame)

    # ------------------------------------------------------------------
    # Head pose detection — delegates to client
    # ------------------------------------------------------------------

    def detect_head_pose(
            self, frame: NDArray[np.uint8]
    ) -> Tuple[Optional[float], Optional[float], Optional[float], float]:
        return self._detection_client.detect_head_pose(frame)

    def detect_frame(
            self, frame: NDArray[np.uint8], timestamp: float,
    ) -> Dict[str, Any]:
        """Single-pass inference when backend supports ``detect_frame``; else merges gaze + head."""
        client = self._detection_client
        if hasattr(client, "detect_frame"):
            setattr(client, "_frame_timestamp", float(timestamp))
            return client.detect_frame(frame, float(timestamp))

        gaze_h, gaze_v, num_faces, _bbox, gaze_conf, occ = client.detect_gaze(frame)
        yaw, pitch, roll, head_conf = client.detect_head_pose(frame)
        return {
            "num_faces": num_faces,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "gaze_h": gaze_h,
            "gaze_v": gaze_v,
            "head_confidence": float(head_conf),
            "gaze_confidence": float(gaze_conf),
            "bbox_center": _bbox,
            "occlusion_ratio": float(occ),
        }

    # ------------------------------------------------------------------
    # Violation update
    # ------------------------------------------------------------------

    def update_violations_from_result(
            self,
            timestamp: float,
            frame_result: Dict[str, Any],
            thresholds: Dict[str, float],
    ) -> None:
        yaw = frame_result.get("yaw")
        pitch = frame_result.get("pitch")
        gaze_h = frame_result.get("gaze_h")
        gaze_v = frame_result.get("gaze_v")

        self.timestamp_history.append(timestamp)
        if yaw is not None:
            self.yaw_history.append(yaw)
        if pitch is not None:
            self.pitch_history.append(pitch)
        if gaze_h is not None and gaze_v is not None:
            self.eye_angle_history.append(np.sqrt(gaze_h ** 2 + gaze_v ** 2))

        self.violation_tracker.update(
            timestamp,
            frame_result,
            thresholds,
            self.yaw_history,
            self.pitch_history,
            self.eye_angle_history,
            self.timestamp_history,
        )

    def update_violations(
            self,
            timestamp: float,
            gaze_h: Optional[float],
            gaze_v: Optional[float],
            yaw: Optional[float],
            pitch: Optional[float],
            roll: Optional[float],
            num_faces: int,
            thresholds: Dict[str, float],
            gaze_confidence: float = 0.0,
            head_confidence: float = 0.0,
            occlusion_ratio: float = 0.0,
    ) -> None:
        frame_result = {
            "num_faces": num_faces,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "gaze_h": gaze_h,
            "gaze_v": gaze_v,
            "head_confidence": float(head_confidence),
            "gaze_confidence": float(gaze_confidence),
            "bbox_center": None,
            "occlusion_ratio": float(occlusion_ratio),
        }
        self.update_violations_from_result(timestamp, frame_result, thresholds)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_counts(self) -> Dict[str, int]:
        return self.violation_tracker.get_counts()

    def get_all_timestamps(self) -> Dict[str, List[float]]:
        return {k: self.violation_tracker.get_timestamps(k)
                for k in self.violation_tracker.counts}

    def get_all_max_intensities(self) -> Dict[str, float]:
        return self.violation_tracker.max_intensities.copy()

    def get_violation_events(self) -> List[Dict]:
        return self.violation_tracker.get_all_events()

    def cleanup(self) -> None:
        # Delegate native-resource cleanup to the active detection client
        client = getattr(self, "_detection_client", None)
        if client is not None:
            try:
                client.cleanup()
            except Exception:
                pass
        self.violation_tracker.finalize()


# ======================================================================
# ViolationTracker
# ======================================================================

class ViolationTracker:
    """
    Duration-based tracker with hysteresis and safe-look suppression.

    Priority per frame: face_missing first (when ``num_faces == 0`` from the
    detection client — Intel SSD / MediaPipe face counts), then head pose, then
    eye gaze (eye evaluation is skipped while head is above threshold this frame).

    Face-missing spans are continuous stretches of ``num_faces == 0``. The
    event starts on the first no-face sampled frame and ends on the timestamp
    of the first sampled frame where a face is present again.

    Older fixes retained:
      - _calculate_velocity avoids negative-index overflow on short histories.
      - _is_safe_down_look uses SAFE_DOWN_MAX_DURATION_SEC from config.
      - ``VIOLATION_HYSTERESIS_FRAMES`` gates how many frames a direction must persist
        before an axis state begins (1 = use thresholds immediately after one frame).
    """

    def __init__(self, config) -> None:
        self.config = config
        self._hysteresis_frames: int = max(
            1, int(getattr(config, "VIOLATION_HYSTERESIS_FRAMES", 1)),
        )
        self.counts: Dict[str, int] = {
            "gaze_left": 0, "gaze_right": 0, "gaze_up": 0, "gaze_down": 0,
            "head_left": 0, "head_right": 0, "head_up": 0, "head_down": 0,
            "face_missing": 0,
        }
        self.timestamps: Dict[str, List[float]] = {k: [] for k in self.counts}
        self.max_intensities: Dict[str, float] = {k: 0.0 for k in self.counts}
        self.violation_events: List[Dict] = []

        self.gap_tolerance = float(config.EVENT_GAP_TOLERANCE)
        self._target_fps = float(config.TARGET_FPS)
        self._last_active_yaw_time: float = -999.0

        self._hysteresis: Dict[str, int] = {"yaw": 0, "pitch": 0, "eye_h": 0, "eye_v": 0}
        self._hysteresis_dir: Dict[str, str] = {"yaw": "", "pitch": "", "eye_h": "", "eye_v": ""}

        _blank: Dict = {
            "active": False, "start_time": 0.0, "last_update_time": 0.0,
            "direction": "", "max_intensity": 0.0, "confidence": 0.0,
            "velocity": 0.0, "confidence_samples": [], "velocity_samples": [],
            "last_intensity": 0.0,
        }
        self.current_yaw_state = dict(_blank)
        self.current_pitch_state = dict(_blank)
        self.current_eye_h_state = dict(_blank)
        self.current_eye_v_state = dict(_blank)

        self.current_face_missing_state: Dict = {
            "active": False, "start_time": 0.0, "last_update_time": 0.0,
        }
        self.active_violations: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # Gap tolerance
    # ------------------------------------------------------------------

    def _effective_gap_tolerance(self) -> float:
        frame_gap = 1.0 / max(self._target_fps, 1.0)
        return max(self.gap_tolerance, frame_gap * 4)

    # ------------------------------------------------------------------
    # Velocity  (v2.4 fix: no negative-index overflow)
    # ------------------------------------------------------------------

    def _calculate_velocity(self, angle_history: deque, ts_history: deque) -> float:
        if len(angle_history) < 2 or len(ts_history) < 2:
            return 0.0
        try:
            angles = list(angle_history)
            times = list(ts_history)
            n = min(len(angles), len(times))
            velocities: List[float] = []
            # Forward absolute indexing — iterate from most-recent pair backwards
            for i in range(n - 1, max(n - 10, 0), -1):
                da = abs(angles[i] - angles[i - 1])
                if da > 180:
                    da = 360 - da
                dt = times[i] - times[i - 1]
                if dt > 0:
                    velocities.append(da / dt)
            return sum(velocities) / len(velocities) if velocities else 0.0
        except (IndexError, ZeroDivisionError):
            return 0.0

    # ------------------------------------------------------------------
    # Safe down-look suppression  (v2.4 fix: uses config value 2.5 s)
    # ------------------------------------------------------------------

    def _is_safe_down_look(
            self,
            direction: str,
            duration_sec: float,
            velocity_deg_per_s: float,
            max_pitch_deg: float,
    ) -> bool:
        if direction != "down":
            return False
        max_vel = float(self.config.SAFE_DOWN_MAX_VELOCITY_DEG_PER_S)
        max_dur = float(self.config.SAFE_DOWN_MAX_DURATION_SEC)
        return velocity_deg_per_s < max_vel and duration_sec < max_dur

    # ------------------------------------------------------------------
    # Direction helpers
    # ------------------------------------------------------------------

    def _get_yaw_direction(
            self, yaw: Optional[float], thresholds: Dict
    ) -> Tuple[str, float]:
        if yaw is None or abs(yaw) <= thresholds["yaw"]:
            return "", 0.0
        return ("right" if yaw > 0 else "left"), abs(yaw)

    def _get_pitch_direction(
            self, pitch: Optional[float], thresholds: Dict
    ) -> Tuple[str, float]:
        if pitch is None:
            return "", 0.0
        abs_pitch = abs(pitch)
        thresh = float(thresholds["pitch"])
        margin = float(thresholds["pitch_release_margin_deg"])
        release_thresh = max(thresh - margin, 0.0)

        if abs_pitch > thresh:
            return ("up" if pitch > 0 else "down"), abs_pitch
        if abs_pitch > release_thresh and self.current_pitch_state["active"]:
            return self.current_pitch_state["direction"], abs_pitch
        return "", 0.0

    def _get_eye_h_direction(
            self, gaze_h: Optional[float], thresholds: Dict
    ) -> Tuple[str, float]:
        if gaze_h is None or abs(gaze_h) <= thresholds["eye_horizontal"]:
            return "", 0.0
        return ("right" if gaze_h > 0 else "left"), abs(gaze_h)

    def _get_eye_v_direction(
            self, gaze_v: Optional[float], thresholds: Dict
    ) -> Tuple[str, float]:
        if gaze_v is None or abs(gaze_v) <= thresholds["eye_vertical"]:
            return "", 0.0
        return ("down" if gaze_v > 0 else "up"), abs(gaze_v)

    # ------------------------------------------------------------------
    # Hysteresis
    # ------------------------------------------------------------------

    def _advance_hysteresis(self, axis: str, direction: str) -> bool:
        if direction != self._hysteresis_dir[axis]:
            self._hysteresis[axis] = 0
            self._hysteresis_dir[axis] = direction
        self._hysteresis[axis] += 1
        return self._hysteresis[axis] >= self._hysteresis_frames

    def _reset_hysteresis(self, axis: str) -> None:
        self._hysteresis[axis] = 0
        self._hysteresis_dir[axis] = ""

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_head_event(
            self,
            start_time: float,
            end_time: float,
            direction: str,
            max_intensity: float,
            confidence: float,
            velocity: float,
    ) -> None:
        gap_compensation = self._effective_gap_tolerance() * 0.5
        corrected_end = end_time + gap_compensation
        duration = corrected_end - start_time
        raw_duration = end_time - start_time

        min_dur = float(self.config.MIN_EVENT_DURATION)
        min_conf = float(self.config.get_detection_config().MIN_CONFIDENCE_THRESHOLD)

        if duration < min_dur or not direction or confidence < min_conf:
            return

        if self._is_safe_down_look(direction, raw_duration, velocity, max_intensity):
            return

        vtype = f"head_{direction}"
        ts = round(start_time, 2)
        self.counts[vtype] = self.counts.get(vtype, 0) + 1
        self.timestamps[vtype].append(ts)
        cfg = self.config.get_detection_config()
        slow_max = float(cfg.VELOCITY_SLOW_MAX)
        moderate_max = float(cfg.VELOCITY_MODERATE_MAX)
        v_label = classify_velocity(velocity, slow_max=slow_max, moderate_max=moderate_max)
        self.violation_events.append({
            "type": vtype, "timestamp": ts,
            "duration": round(duration, 1), "intensity": max_intensity,
            "confidence": round(confidence, 2),
            # Backward-compatible DB field (string) + richer fields for analytics
            "velocity": v_label,
            "velocity_deg_s": round(float(velocity), 2),
            "velocity_label": v_label,
        })
        if max_intensity > self.max_intensities.get(vtype, 0.0):
            self.max_intensities[vtype] = max_intensity

    def _record_eye_event(
            self,
            start_time: float,
            end_time: float,
            direction: str,
            max_intensity: float,
            confidence: float,
            velocity: float,
    ) -> None:
        gap_compensation = self._effective_gap_tolerance() * 0.5
        corrected_end = end_time + gap_compensation
        duration = corrected_end - start_time

        min_dur = float(self.config.EYE_MIN_EVENT_DURATION)
        min_conf = float(self.config.get_detection_config().EYE_MIN_CONFIDENCE_THRESHOLD)

        if duration < min_dur or not direction or confidence < min_conf:
            return

        # NEW: suppress brief downward eye glances (keyboard/reading)
        if direction == "down":
            safe_max_dur = float(self.config.SAFE_DOWN_MAX_DURATION_SEC)
            safe_max_vel = float(self.config.SAFE_DOWN_MAX_VELOCITY_DEG_PER_S)
            if duration < safe_max_dur and velocity < safe_max_vel:
                return

        vtype = f"gaze_{direction}"
        ts = round(start_time, 2)
        self.counts[vtype] = self.counts.get(vtype, 0) + 1
        self.timestamps[vtype].append(ts)
        cfg = self.config.get_detection_config()
        slow_max = float(cfg.VELOCITY_SLOW_MAX)
        moderate_max = float(cfg.VELOCITY_MODERATE_MAX)
        v_label = classify_velocity(velocity, slow_max=slow_max, moderate_max=moderate_max)
        self.violation_events.append({
            "type": vtype, "timestamp": ts,
            "duration": round(duration, 1), "intensity": max_intensity,
            "confidence": round(confidence, 2),
            "velocity": v_label,
            "velocity_deg_s": round(float(velocity), 2),
            "velocity_label": v_label,
        })
        if max_intensity > self.max_intensities.get(vtype, 0.0):
            self.max_intensities[vtype] = max_intensity

    def _check_burst_pattern(self, timestamp: float) -> None:
        """
        Flag when >= BURST_MIN_EVENTS gaze direction events happen within
        BURST_WINDOW_SEC. Indicates rapid repeated attention switching.
        """
        window = float(self.config.BURST_WINDOW_SEC)
        min_ev = int(self.config.BURST_MIN_EVENTS)

        recent_ts: List[float] = []
        for k in ("gaze_left", "gaze_right", "gaze_up", "gaze_down"):
            recent_ts.extend(
                t for t in self.timestamps.get(k, [])
                if t >= (timestamp - window)
            )

        if len(recent_ts) < min_ev:
            return

        self.violation_events.append({
            "type": "burst_gaze_switching",
            "timestamp": round(timestamp - window, 2),
            "duration": round(window, 1),
            "count": len(recent_ts),
            "intensity": float(len(recent_ts)),
            "confidence": 0.85,
            "velocity": "rapid",
            "velocity_deg_s": 0.0,
            "velocity_label": "rapid",
        })

    def _record_face_missing_event(self, start_time: float, end_time: float) -> None:
        duration = end_time - start_time
        min_dur = float(self.config.FACE_MISSING_MIN_DURATION)
        if duration < min_dur:
            return
        ts = round(start_time, 2)
        self.counts["face_missing"] += 1
        self.timestamps["face_missing"].append(ts)
        self.violation_events.append({
            "type": "face_missing", "timestamp": ts,
            "duration": round(duration, 1), "intensity": 0.0,
            "confidence": 1.0, "velocity": 0.0,
        })

    # ------------------------------------------------------------------
    # Head-turn gap bridge
    # ------------------------------------------------------------------

    def _close_eye_event_if_open(self, state: Dict, axis_key: str, timestamp: float) -> None:
        """Immediately flush an in-progress eye event (e.g. head took priority)."""
        _ = timestamp
        if state["active"]:
            self._record_eye_event(
                state["start_time"], state["last_update_time"],
                state["direction"], state["max_intensity"],
                self._aggregate_event_confidence(state),
                self._aggregate_event_velocity(state),
            )
            state["active"] = False
        self._reset_hysteresis(axis_key)

    def _close_head_event_if_expired(
            self, state: Dict, axis_key: str, timestamp: float,
    ) -> None:
        """When head pose is inactive, close persisted head axes after gap tolerance."""
        self._reset_hysteresis(axis_key)
        if state["active"]:
            if timestamp - state["last_update_time"] > self._effective_gap_tolerance():
                self._record_head_event(
                    state["start_time"], state["last_update_time"],
                    state["direction"], state["max_intensity"],
                    self._aggregate_event_confidence(state),
                    self._aggregate_event_velocity(state),
                )
                state["active"] = False

    def _update_face_missing(self, timestamp: float) -> None:
        """Called when detection reports ``num_faces == 0`` (face-detector native count)."""
        state = self.current_face_missing_state
        if not state["active"]:
            state.update({
                "active": True,
                "start_time": timestamp,
                "last_update_time": timestamp,
            })
        else:
            state["last_update_time"] = timestamp

    def _close_face_missing(self, timestamp: float) -> None:
        """Called when detection reports ``num_faces >= 1``."""
        state = self.current_face_missing_state
        if state["active"]:
            self._record_face_missing_event(
                state["start_time"], timestamp,
            )
            state["active"] = False

    # ------------------------------------------------------------------
    # Per-frame update  (priority: face_missing > head > eye)
    # ------------------------------------------------------------------

    def update(
            self,
            timestamp: float,
            frame_result: Dict[str, Any],
            thresholds: Dict[str, float],
            yaw_history: Optional[deque] = None,
            pitch_history: Optional[deque] = None,
            eye_angle_history: Optional[deque] = None,
            timestamp_history: Optional[deque] = None,
    ) -> None:
        num_faces = int(frame_result.get("num_faces", 0) or 0)
        yaw = frame_result.get("yaw")
        pitch = frame_result.get("pitch")
        gaze_h = frame_result.get("gaze_h")
        gaze_v = frame_result.get("gaze_v")
        head_conf = float(frame_result.get("head_confidence", 0.0) or 0.0)
        gaze_conf = float(frame_result.get("gaze_confidence", 0.0) or 0.0)

        head_velocity = 0.0
        if yaw_history and pitch_history and timestamp_history:
            head_velocity = float(max(
                self._calculate_velocity(yaw_history, timestamp_history),
                self._calculate_velocity(pitch_history, timestamp_history),
            ))

        eye_velocity = 0.0
        if eye_angle_history and timestamp_history:
            eye_velocity = float(
                self._calculate_velocity(eye_angle_history, timestamp_history)
            )

        yaw_dir, yaw_int = self._get_yaw_direction(yaw, thresholds)
        pitch_dir, pitch_int = self._get_pitch_direction(pitch, thresholds)

        head_conf_clip = float(np.clip(head_conf, 0.0, 1.0))
        gaze_conf_clip = float(np.clip(gaze_conf, 0.0, 1.0))

        if num_faces == 0:
            self._update_face_missing(timestamp)
            self._check_burst_pattern(timestamp)
            return

        self._close_face_missing(timestamp)

        head_active_this_frame = bool(yaw_dir or pitch_dir)

        if head_active_this_frame:
            self._update_head_axis_state(
                self.current_yaw_state, "yaw", timestamp,
                yaw_dir, yaw_int,
                head_conf_clip,
                head_velocity, is_yaw=True,
            )
            self._update_head_axis_state(
                self.current_pitch_state, "pitch", timestamp,
                pitch_dir, pitch_int,
                head_conf_clip,
                head_velocity,
            )
            self._close_eye_event_if_open(self.current_eye_h_state, "eye_h", timestamp)
            self._close_eye_event_if_open(self.current_eye_v_state, "eye_v", timestamp)
            self._check_burst_pattern(timestamp)
            return

        self._close_head_event_if_expired(self.current_yaw_state, "yaw", timestamp)
        self._close_head_event_if_expired(self.current_pitch_state, "pitch", timestamp)

        eye_h_dir, eye_h_int = self._get_eye_h_direction(gaze_h, thresholds)
        eye_v_dir, eye_v_int = self._get_eye_v_direction(gaze_v, thresholds)

        self._update_eye_axis_state(
            self.current_eye_h_state, "eye_h", timestamp,
            eye_h_dir, eye_h_int,
            gaze_conf_clip,
            eye_velocity,
        )
        self._update_eye_axis_state(
            self.current_eye_v_state, "eye_v", timestamp,
            eye_v_dir, eye_v_int,
            gaze_conf_clip,
            eye_velocity,
        )
        self._check_burst_pattern(timestamp)

    # ------------------------------------------------------------------
    # Axis state machines
    # ------------------------------------------------------------------

    def _update_head_axis_state(
            self,
            state: Dict,
            axis_key: str,
            timestamp: float,
            direction: str,
            intensity: float,
            confidence: float,
            velocity: float,
            is_yaw: bool = False,
    ) -> None:
        eff_gap = self._effective_gap_tolerance()

        if direction:
            if is_yaw:
                self._last_active_yaw_time = timestamp
            ready = self._advance_hysteresis(axis_key, direction)

            if not state["active"]:
                if ready:
                    state.update({
                        "active": True, "start_time": timestamp,
                        "last_update_time": timestamp, "direction": direction,
                        "max_intensity": intensity, "confidence": confidence,
                        "velocity": velocity,
                        "confidence_samples": [float(confidence)],
                        "velocity_samples": [], "last_intensity": float(intensity),
                    })
            else:
                if direction != state["direction"]:
                    self._record_head_event(
                        state["start_time"], state["last_update_time"],
                        state["direction"], state["max_intensity"],
                        self._aggregate_event_confidence(state),
                        self._aggregate_event_velocity(state),
                    )
                    self._reset_hysteresis(axis_key)
                    ready = self._advance_hysteresis(axis_key, direction)
                    if ready:
                        state.update({
                            "active": True, "start_time": timestamp,
                            "last_update_time": timestamp, "direction": direction,
                            "max_intensity": intensity, "confidence": confidence,
                            "velocity": velocity,
                            "confidence_samples": [float(confidence)],
                            "velocity_samples": [], "last_intensity": float(intensity),
                        })
                    else:
                        state["active"] = False
                else:
                    # Extend existing event
                    dt = float(timestamp - state["last_update_time"])
                    if dt > 0:
                        inst_v = abs(float(intensity) - float(state.get("last_intensity", intensity))) / dt
                        if np.isfinite(inst_v):
                            vs = state.get("velocity_samples") or []
                            if len(vs) < 300:
                                vs.append(float(inst_v))
                            state["velocity_samples"] = vs
                    cs = state.get("confidence_samples") or []
                    if len(cs) < 300:
                        cs.append(float(confidence))
                    state["confidence_samples"] = cs
                    state["max_intensity"] = max(state["max_intensity"], intensity)
                    state["last_update_time"] = timestamp
                    state["confidence"] = max(state["confidence"], confidence)
                    state["velocity"] = max(float(state.get("velocity", 0.0)), float(velocity))
                    state["last_intensity"] = float(intensity)
        else:
            self._reset_hysteresis(axis_key)
            if state["active"]:
                if timestamp - state["last_update_time"] > eff_gap:
                    self._record_head_event(
                        state["start_time"], state["last_update_time"],
                        state["direction"], state["max_intensity"],
                        self._aggregate_event_confidence(state),
                        self._aggregate_event_velocity(state),
                    )
                    state["active"] = False

    def _update_eye_axis_state(
            self,
            state: Dict,
            axis_key: str,
            timestamp: float,
            direction: str,
            intensity: float,
            confidence: float,
            velocity: float,
    ) -> None:
        eff_gap = self._effective_gap_tolerance()

        if direction:
            ready = self._advance_hysteresis(axis_key, direction)
            if not state["active"]:
                if ready:
                    state.update({
                        "active": True, "start_time": timestamp,
                        "last_update_time": timestamp, "direction": direction,
                        "max_intensity": intensity, "confidence": confidence,
                        "velocity": velocity,
                        "confidence_samples": [float(confidence)],
                        "velocity_samples": [], "last_intensity": float(intensity),
                    })
            else:
                if direction != state["direction"]:
                    self._record_eye_event(
                        state["start_time"], state["last_update_time"],
                        state["direction"], state["max_intensity"],
                        self._aggregate_event_confidence(state),
                        self._aggregate_event_velocity(state),
                    )
                    self._reset_hysteresis(axis_key)
                    ready = self._advance_hysteresis(axis_key, direction)
                    if ready:
                        state.update({
                            "active": True, "start_time": timestamp,
                            "last_update_time": timestamp, "direction": direction,
                            "max_intensity": intensity, "confidence": confidence,
                            "velocity": velocity,
                            "confidence_samples": [float(confidence)],
                            "velocity_samples": [], "last_intensity": float(intensity),
                        })
                    else:
                        state["active"] = False
                else:
                    dt = float(timestamp - state["last_update_time"])
                    if dt > 0:
                        inst_v = abs(float(intensity) - float(state.get("last_intensity", intensity))) / dt
                        if np.isfinite(inst_v):
                            vs = state.get("velocity_samples") or []
                            if len(vs) < 300:
                                vs.append(float(inst_v))
                            state["velocity_samples"] = vs
                    cs = state.get("confidence_samples") or []
                    if len(cs) < 300:
                        cs.append(float(confidence))
                    state["confidence_samples"] = cs
                    state["max_intensity"] = max(state["max_intensity"], intensity)
                    state["last_update_time"] = timestamp
                    state["confidence"] = max(state["confidence"], confidence)
                    state["velocity"] = max(float(state.get("velocity", 0.0)), float(velocity))
                    state["last_intensity"] = float(intensity)
        else:
            self._reset_hysteresis(axis_key)
            if state["active"]:
                if timestamp - state["last_update_time"] > eff_gap:
                    self._record_eye_event(
                        state["start_time"], state["last_update_time"],
                        state["direction"], state["max_intensity"],
                        self._aggregate_event_confidence(state),
                        self._aggregate_event_velocity(state),
                    )
                    state["active"] = False

    # ------------------------------------------------------------------
    # Aggregation helpers
    # ------------------------------------------------------------------

    def _aggregate_event_confidence(self, state: Dict) -> float:
        samples = state.get("confidence_samples") or []
        if not samples:
            return float(state.get("confidence", 0.0) or 0.0)
        arr = np.array(samples, dtype=np.float64)
        return float(np.clip(np.percentile(arr, 75), 0.0, 1.0))

    def _aggregate_event_velocity(self, state: Dict) -> float:
        samples = state.get("velocity_samples") or []
        if not samples:
            return float(state.get("velocity", 0.0) or 0.0)
        arr = np.array(samples, dtype=np.float64)
        v = float(np.percentile(arr, 90))
        return max(0.0, v) if np.isfinite(v) else float(state.get("velocity", 0.0) or 0.0)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_counts(self) -> Dict[str, int]:
        return self.counts.copy()

    def get_timestamps(self, violation_type: str) -> List[float]:
        return self.timestamps.get(violation_type, [])

    def get_all_events(self) -> List[Dict]:
        return sorted(self.violation_events, key=lambda x: x["timestamp"])

    # ------------------------------------------------------------------
    # Finalize — flush all open states at end of video
    # ------------------------------------------------------------------

    def finalize(self) -> None:
        """
        Flush every active state at end-of-stream.
        Passes last_update_time directly so _record_* methods apply
        their own single gap_compensation — no double-adding.
        """
        for state, recorder in (
                (self.current_yaw_state, self._record_head_event),
                (self.current_pitch_state, self._record_head_event),
        ):
            if state["active"]:
                recorder(
                    state["start_time"], state["last_update_time"],
                    state["direction"], state["max_intensity"],
                    self._aggregate_event_confidence(state),
                    self._aggregate_event_velocity(state),
                )
                state["active"] = False

        for state, recorder in (
                (self.current_eye_h_state, self._record_eye_event),
                (self.current_eye_v_state, self._record_eye_event),
        ):
            if state["active"]:
                recorder(
                    state["start_time"], state["last_update_time"],
                    state["direction"], state["max_intensity"],
                    self._aggregate_event_confidence(state),
                    self._aggregate_event_velocity(state),
                )
                state["active"] = False

        if self.current_face_missing_state["active"]:
            self._record_face_missing_event(
                self.current_face_missing_state["start_time"],
                self.current_face_missing_state["last_update_time"],
            )
            self.current_face_missing_state["active"] = False

        # No additional finalize action needed for removed face-count event.
