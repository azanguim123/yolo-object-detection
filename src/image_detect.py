import os
from typing import Iterable, Optional

import cv2
from ultralytics import YOLO

from src.utils import DEFAULT_CLASSES, class_ids, count_objects


class ImageDetector:
    def __init__(self, model_path: str = "yolov8n.pt", target_classes: Optional[Iterable[str]] = DEFAULT_CLASSES):
        self.model = YOLO(model_path)
        self.classes = class_ids(self.model.names, target_classes or [])

    def detect(self, image_path: str, save_output: bool = True, output_dir: str = "outputs"):
        result = self.model(image_path, classes=self.classes, verbose=False)[0]
        annotated = result.plot()
        counts = count_objects(result)

        if save_output:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, "result.jpg")
            cv2.imwrite(output_path, annotated)
            print(f"Saved annotated image: {output_path}")
        print(f"Detected: {counts or 'nothing'}")
        return annotated, counts
