from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from app.client.detection.objectdetection.base import BaseObjectDetectionClient
from app.utils.logger import debug_logger


class YoloObjectDetectionClient(BaseObjectDetectionClient):
    def _setup(self) -> None:
        self._model = None
        self._disabled = True
        self._load_error: Optional[str] = None

        odc = self.config.get_object_detection_config()
        self.target_classes = dict(odc.YOLO_TARGET_CLASSES)
        self.min_conf = dict(odc.YOLO_MIN_CONF_BY_LABEL)
        self._yolo_odc = odc

        if not self.config.ENABLE_YOLO_OBJECT_DETECTION:
            return

        path = os.fspath(odc.YOLO_MODEL_PATH).strip()
        if not path:
            debug_logger.warning(
                "ENABLE_YOLO_OBJECT_DETECTION is True but YOLO_MODEL_PATH is empty; "
                "object detection skipped."
            )
            return

        try:
            from ultralytics import YOLO  # type: ignore[import-untyped]

            self._model = YOLO(path)
            self._disabled = False
            debug_logger.debug("YOLO model loaded from %s", path)
        except Exception as e:
            self._load_error = str(e)
            debug_logger.error(
                "Failed to load YOLO model from %s: %s", path, e, exc_info=True
            )

    @property
    def enabled(self) -> bool:
        return not self._disabled and self._model is not None

    def predict(self, frame_bgr: NDArray[np.uint8]) -> List[Dict[str, Any]]:
        if not self.enabled or frame_bgr is None or frame_bgr.size == 0:
            return []

        odc = self._yolo_odc
        conf_thr = float(odc.YOLO_MODEL_CONF)
        iou_thr = float(odc.YOLO_MODEL_IOU)
        imgsz = int(odc.YOLO_IMGSZ)
        label_fallback = float(odc.YOLO_MIN_CONF_LABEL_FALLBACK)

        try:
            results = self._model.predict(  # type: ignore[union-attr]
                frame_bgr,
                classes=list(self.target_classes.keys()),
                conf=conf_thr,
                iou=iou_thr,
                imgsz=imgsz,
                verbose=False,
            )
        except Exception as e:
            debug_logger.debug("YOLO predict skipped: %s", e)
            return []

        detections: List[Dict[str, Any]] = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id not in self.target_classes:
                continue
            label = self.target_classes[cls_id]
            conf = float(box.conf[0])
            min_c = float(self.min_conf.get(label, label_fallback))
            if conf < min_c:
                continue
            bbox = list(map(int, box.xyxy[0].tolist()))
            x1, y1, x2, y2 = bbox
            detections.append(
                {
                    "label": label,
                    "conf": conf,
                    "bbox": bbox,
                    "center": ((x1 + x2) // 2, (y1 + y2) // 2),
                }
            )

        return detections

    def cleanup(self) -> None:
        self._model = None
