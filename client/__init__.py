"""External service clients (S3, detection, etc.)."""

from app.client.s3_client import S3ClientFactory
from app.client.detection import (
    BaseDetectionClient,
    BaseObjectDetectionClient,
    get_detection_client,
    get_object_detection_client,
)

__all__ = [
    "S3ClientFactory",
    "BaseDetectionClient",
    "BaseObjectDetectionClient",
    "get_detection_client",
    "get_object_detection_client",
]
