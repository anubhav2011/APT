from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np
from numpy.typing import NDArray


class BaseObjectDetectionClient(ABC):
    """Contract for pluggable object detection backends."""

    def __init__(self, config) -> None:
        self.config = config
        self._setup()

    @abstractmethod
    def _setup(self) -> None:
        """Initialize detector resources (models, runtime, etc.)."""

    @property
    @abstractmethod
    def enabled(self) -> bool:
        """True when detector is ready for inference."""

    @abstractmethod
    def predict(self, frame_bgr: NDArray[np.uint8]) -> List[Dict[str, Any]]:
        """
        Run detection and return normalized detections:
        [{"label": str, "conf": float, "bbox": [x1,y1,x2,y2], "center": (cx,cy)}]
        """

    @abstractmethod
    def cleanup(self) -> None:
        """Release resources; method must be safe to call multiple times."""

    @property
    def client_name(self) -> str:
        return self.__class__.__name__
