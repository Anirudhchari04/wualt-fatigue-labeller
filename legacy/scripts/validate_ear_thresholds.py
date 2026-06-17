"""Validate the EAR < 0.20 eye-closure threshold against the CEW dataset.

The EAR_CLOSED_THRESHOLD = 0.20 in ``labeller/face_features.py`` is the single
most important signal-processing constant in the whole pipeline (it defines
PERCLOS, blinks and long closures). This script checks that number against a
real, labelled public dataset of open/closed eyes instead of trusting the
literature default blindly.

Dataset: Closed Eyes in the Wild (CEW)
Paper: Song et al., "Eyes Closeness Detection from Still Images
        with Multi-scale Histograms of Principal Oriented Gradients"
Download: http://parnec.nuaa.edu.cn/datasets/CEW/CEWdataset.zip
Place unzipped folder at: data/cew/
Structure expected: data/cew/closedLeftEyes/ data/cew/openLeftEyes/

Run
---
    python scripts/validate_ear_thresholds.py
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

# Allow running as a plain script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labeller.face_features import (  # noqa: E402
    LEFT_EYE_IDX,
    RIGHT_EYE_IDX,
    eye_aspect_ratio,
)

DEFAULT_DATA_DIR: str = os.path.join("data", "cew")
DEFAULT_THRESHOLD: float = 0.20
_IMG_EXTS: tuple[str, ...] = ("*.jpg", "*.jpeg", "*.png", "*.bmp")

# One shared static-image FaceMesh, created lazily (heavy native import).
_FACE_MESH = None


def _get_face_mesh():
    """Lazily build a static-image MediaPipe FaceMesh (478-point model)."""
    global _FACE_MESH
    if _FACE_MESH is None:
        import mediapipe as mp

        _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )
    return _FACE_MESH


def compute_ear_from_image(image_path: str) -> float | None:
    """Compute the mean EAR for a single still image, or None if no face found.

    Uses the SAME landmark indices and EAR formula as ``face_features.py`` so the
    validation is faithful to what the pipeline actually computes.
    """
    import cv2

    frame = cv2.imread(image_path)
    if frame is None or frame.size == 0:
        return None

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = _get_face_mesh().process(rgb)
    if not result.multi_face_landmarks:
        return None

    landmarks = result.multi_face_landmarks[0].landmark

    def pt(idx: int) -> np.ndarray:
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h], dtype=float)

    left_eye = np.array([pt(i) for i in LEFT_EYE_IDX])
    right_eye = np.array([pt(i) for i in RIGHT_EYE_IDX])
    return 0.5 * (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye))


def _list_images(folder: str) -> list[str]:
    """Return all image paths in a folder (common extensions)."""
    paths: list[str] = []
    for ext in _IMG_EXTS:
        paths.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(paths)


def _collect_ears(folder: str) -> list[float]:
    """Compute EAR for every detectable face in a folder."""
    ears: list[float] = []
    for path in _list_images(folder):
        ear = compute_ear_from_image(path)
        if ear is not None:
            ears.append(ear)
    return ears


def _accuracy_at(closed: np.ndarray, open_: np.ndarray, thr: float) -> float:
    """Overall accuracy if EAR < thr => closed, EAR >= thr => open."""
    n = closed.size + open_.size
    if n == 0:
        return 0.0
    tp = int(np.sum(closed < thr))      # closed correctly called closed
    tn = int(np.sum(open_ >= thr))      # open correctly called open
    return (tp + tn) / n


def validate_threshold(
    data_dir: str = DEFAULT_DATA_DIR, threshold: float = DEFAULT_THRESHOLD
) -> dict:
    """Validate the EAR threshold against CEW open/closed eye images.

    Returns a results dict with TPR, TNR, accuracy, the accuracy-optimal
    threshold, detection counts, and the raw EAR distributions (means).
    """
    closed_dir = os.path.join(data_dir, "closedLeftEyes")
    open_dir = os.path.join(data_dir, "openLeftEyes")
    if not os.path.isdir(closed_dir) or not os.path.isdir(open_dir):
        raise FileNotFoundError(
            f"CEW folders not found. Expected {closed_dir} and {open_dir}. "
            f"Download http://parnec.nuaa.edu.cn/datasets/CEW/CEWdataset.zip "
            f"and unzip into {data_dir}/."
        )

    closed_imgs = _list_images(closed_dir)
    open_imgs = _list_images(open_dir)

    closed_ears = np.array(_collect_ears(closed_dir), dtype=float)
    open_ears = np.array(_collect_ears(open_dir), dtype=float)

    n_closed_detected = int(closed_ears.size)
    n_open_detected = int(open_ears.size)

    tpr = float(np.mean(closed_ears < threshold)) if n_closed_detected else 0.0
    tnr = float(np.mean(open_ears >= threshold)) if n_open_detected else 0.0
    accuracy = _accuracy_at(closed_ears, open_ears, threshold)

    # Optimal threshold = the value in [0.10, 0.40] maximizing overall accuracy.
    sweep = np.round(np.arange(0.10, 0.4001, 0.01), 2)
    accs = [_accuracy_at(closed_ears, open_ears, t) for t in sweep]
    optimal_threshold = float(sweep[int(np.argmax(accs))]) if len(accs) else threshold

    return {
        "threshold": threshold,
        "true_positive_rate": tpr,
        "true_negative_rate": tnr,
        "accuracy": accuracy,
        "optimal_threshold": optimal_threshold,
        "optimal_accuracy": float(max(accs)) if accs else 0.0,
        "n_closed_images": len(closed_imgs),
        "n_open_images": len(open_imgs),
        "n_closed_detected": n_closed_detected,
        "n_open_detected": n_open_detected,
        "detection_rate": (
            (n_closed_detected + n_open_detected)
            / max(1, len(closed_imgs) + len(open_imgs))
        ),
        "closed_ear_mean": float(np.mean(closed_ears)) if n_closed_detected else None,
        "open_ear_mean": float(np.mean(open_ears)) if n_open_detected else None,
        "sweep_thresholds": sweep.tolist(),
        "sweep_accuracy": [float(a) for a in accs],
        # Stored for the ROC-style plot (kept compact).
        "closed_ears": closed_ears.tolist(),
        "open_ears": open_ears.tolist(),
    }


def _make_plot(results: dict, out_path: str) -> None:
    """Save a TPR-vs-threshold curve marking the chosen 0.20 threshold."""
    import matplotlib

    matplotlib.use("Agg")  # headless: write a file, never open a window
    import matplotlib.pyplot as plt

    closed = np.array(results.get("closed_ears", []), dtype=float)
    open_ = np.array(results.get("open_ears", []), dtype=float)
    thresholds = np.round(np.arange(0.10, 0.4001, 0.01), 2)

    tpr = [float(np.mean(closed < t)) if closed.size else 0.0 for t in thresholds]
    tnr = [float(np.mean(open_ >= t)) if open_.size else 0.0 for t in thresholds]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thresholds, tpr, label="Closed-eye TPR (EAR < thr)", color="#c0392b")
    ax.plot(thresholds, tnr, label="Open-eye TNR (EAR >= thr)", color="#2980b9")
    ax.axvline(
        results.get("threshold", DEFAULT_THRESHOLD),
        color="black", linestyle="--",
        label=f"chosen threshold = {results.get('threshold', DEFAULT_THRESHOLD):.2f}",
    )
    opt = results.get("optimal_threshold")
    if opt is not None:
        ax.axvline(opt, color="green", linestyle=":", label=f"optimal = {opt:.2f}")
    ax.set_xlabel("EAR threshold")
    ax.set_ylabel("Rate")
    ax.set_title("EAR threshold validation on CEW")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower center", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> int:
    """Run the CEW validation, print a report, save JSON + plot."""
    data_dir = DEFAULT_DATA_DIR
    try:
        results = validate_threshold(data_dir, DEFAULT_THRESHOLD)
    except FileNotFoundError as exc:
        print(f"\u26a0\ufe0f  {exc}")
        return 1

    print("EAR Threshold Validation on CEW Dataset")
    print("=" * 50)
    print(f"Threshold: {results['threshold']:.2f}")
    print(
        f"Closed eye TPR: {results['true_positive_rate'] * 100:.1f}%  "
        f"(N={results['n_closed_detected']} images)"
    )
    print(
        f"Open eye TNR:   {results['true_negative_rate'] * 100:.1f}%  "
        f"(N={results['n_open_detected']} images)"
    )
    print(f"Overall accuracy: {results['accuracy'] * 100:.1f}%")
    print(
        f"Optimal threshold: {results['optimal_threshold']:.2f} "
        f"(maximizes accuracy at {results['optimal_accuracy'] * 100:.1f}%)"
    )
    print(f"MediaPipe detection rate: {results['detection_rate'] * 100:.1f}% of images")

    # Persist results (drop the big raw arrays from the JSON to keep it small).
    os.makedirs(data_dir, exist_ok=True)
    json_path = os.path.join(data_dir, "validation_results.json")
    compact = {k: v for k, v in results.items() if k not in ("closed_ears", "open_ears")}
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(compact, fh, indent=2)
    print(f"\nSaved results to: {json_path}")

    plot_path = os.path.join(data_dir, "ear_threshold_plot.png")
    _make_plot(results, plot_path)
    print(f"Saved plot to:    {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
