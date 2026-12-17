import os
import time
from typing import Iterable, Optional

import cv2
from ultralytics import YOLO

from src.utils import DEFAULT_CLASSES, class_ids, count_objects, fps


class WebcamDetector:
    def __init__(self, model_path: str = "yolov8n.pt", target_classes: Optional[Iterable[str]] = DEFAULT_CLASSES):
        self.model = YOLO(model_path)
        self.classes = class_ids(self.model.names, target_classes or [])

    def run(self, camera_index: int = 0, record_path: Optional[str] = "outputs/output.mp4"):
        """Live detection in an OpenCV window. Press ESC to quit."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}")

        writer = None
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                start = time.perf_counter()
                result = self.model(frame, classes=self.classes, verbose=False)[0]
                annotated = result.plot()
                current_fps = fps(time.perf_counter() - start)

                y = 30
                for label, count in count_objects(result).items():
                    cv2.putText(annotated, f"{label}: {count}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    y += 30
                cv2.putText(annotated, f"FPS: {current_fps:.0f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                if record_path:
                    if writer is None:  # size taken from the real frame, not hard-coded
                        os.makedirs(os.path.dirname(record_path) or ".", exist_ok=True)
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(record_path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
                    writer.write(annotated)

                cv2.imshow("YOLO Detection (ESC to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
                print(f"Recording saved: {record_path}")
            cv2.destroyAllWindows()
