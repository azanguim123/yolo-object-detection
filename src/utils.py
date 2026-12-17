"""Helpers shared by the CLI and the Streamlit app (no dependency on ultralytics)."""
from typing import Dict, Iterable, List, Mapping, Optional

DEFAULT_CLASSES = ("person", "car")


def class_ids(names: Mapping[int, str], wanted: Iterable[str]) -> Optional[List[int]]:
    """Translate class names to the model's class ids.

    Returns None when nothing is selected, which YOLO interprets as "all classes".
    Unknown names raise a ValueError instead of being silently ignored.
    """
    wanted = list(wanted)
    if not wanted:
        return None
    lookup = {name: idx for idx, name in names.items()}
    unknown = [w for w in wanted if w not in lookup]
    if unknown:
        raise ValueError(f"Unknown class name(s): {unknown}. Valid names come from model.names.")
    return sorted(lookup[w] for w in wanted)


def count_objects(result) -> Dict[str, int]:
    """Count the detected objects per class in one ultralytics Result."""
    counts: Dict[str, int] = {}
    if result.boxes is None:
        return counts
    for cls in result.boxes.cls.tolist():
        label = result.names[int(cls)]
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def fps(elapsed_seconds: float) -> float:
    return 1.0 / elapsed_seconds if elapsed_seconds > 0 else 0.0
