"""Shared dataset and video-frame helpers for vision-language evaluation."""

import ast
import os

import cv2
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = {"text", "abusive", "video_path"}


def parse_binary_label(value):
    """Convert MuBeA's scalar, text, or two-element label to 0/1."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            value = ast.literal_eval(normalized)
        except (ValueError, SyntaxError):
            if normalized in {"abusive", "1", "1.0", "true"}:
                return 1
            if normalized in {"non-abusive", "non abusive", "nonabusive", "0", "0.0", "false"}:
                return 0
            raise ValueError(f"Unsupported abusive label: {value!r}")

    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"Expected a two-element one-hot label, got {value!r}")
        return int(max(range(2), key=lambda index: float(value[index])))

    if value in (0, 0.0, False):
        return 0
    if value in (1, 1.0, True):
        return 1
    raise ValueError(f"Unsupported abusive label: {value!r}")


def load_evaluation_data(csv_path, split="test", test_size=0.1, seed=28703, limit=None):
    """Load a manifest and optionally select the held-out test partition."""
    dataframe = pd.read_csv(csv_path)
    missing_columns = REQUIRED_COLUMNS.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"CSV is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    dataframe = dataframe.copy()
    dataframe["_true_label"] = dataframe["abusive"].apply(parse_binary_label)

    if split == "test":
        _, dataframe = train_test_split(
            dataframe,
            test_size=test_size,
            random_state=seed,
            stratify=dataframe["_true_label"],
        )
    elif split != "all":
        raise ValueError("split must be either 'test' or 'all'")

    if limit is not None:
        dataframe = dataframe.head(limit)
    return dataframe.reset_index(drop=True)


def remap_video_path(path, video_dir=None):
    """Use a local video directory while preserving the manifest's filenames."""
    if not video_dir:
        return os.fspath(path)
    return os.path.join(video_dir, os.path.basename(os.fspath(path)))


def extract_middle_frame(video_path):
    """Read and return the middle video frame as an RGB PIL image."""
    capture = cv2.VideoCapture(os.fspath(video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video: {video_path}")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise OSError(f"Video contains no readable frames: {video_path}")

        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
        success, frame = capture.read()
        if not success or frame is None:
            raise OSError(f"Could not decode middle frame: {video_path}")

        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()