"""Interactive desktop app — explainable driver fatigue labeller.

Enhanced UI features:
  • Sample Video Library  — 6 curated SUST-DDD clips, one click to analyse
  • Upload your own video — arbitrary file support retained
  • Live Analysis tab     — video overlay + per-window reasoning
  • Run Summary tab       — dashboard, evidence panel, final label, outcome report
  • Human Review tab      — flagged windows with reason / failure modes
  • Assignment Demo tab   — architecture diagram + live stats

Run:
    python -m scripts.gui
"""

from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
import tkinter.messagebox
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.config import FatigueConfig
from src.coverage import summarize
from src.eye_metrics import LEFT_EYE_IDX, RIGHT_EYE_IDX
from src.feature_extractor import FaceMeshExtractor, FrameSignals, aggregate_window
from src.head_pose import POSE_LANDMARK_IDX
from src.label_generator import FatigueLabel, LabelGenerator
from src.mouth_metrics import MOUTH_IDX
from src.reasoning import explain
from src.utils import seconds_to_timestamp

_STAGE_HEX = {
    0: "#4caf50", 1: "#b4c83c", 2: "#ffc800", 3: "#ff8c00", 4: "#e63c3c",
    "unknown": "#969696",
}
_DISPLAY_W = 440  # video panel width (height scales to aspect ratio)

# ── sample video library ─────────────────────────────────────────────────────
# The demo pulls its clips from the SUST-DDD dataset:
#   • 3 fixed clips from the "not drowsiness" (alert) folder (same every launch)
#   • 4 curated clips spanning the drowsiness severity range
def _resolve_dataset_dir(*subfolders: str) -> Path:
    """Locate a SUST-DDD subfolder, checking workspace copies then the dataset."""
    bases = [
        Path(__file__).parent.parent / "data" / "sust_ddd",
        Path(__file__).parent.parent / "data",
        Path.home() / "OneDrive - Microsoft" / "Desktop" / "sust-ddd"
        / "SUST Driver Drowsiness Dataset",
    ]
    for base in bases:
        for sub in subfolders:
            cand = base / sub if sub else base
            if cand.is_dir():
                return cand
    return bases[0] / (subfolders[0] if subfolders else "")


_ALERT_DIR = _resolve_dataset_dir("not drowsiness")
_DROWSY_DIR = _resolve_dataset_dir("drowsiness", "")

# Fixed alert clips always shown (same every launch — no random replacing).
_ALERT_PIN = ["n_1015", "n_499", "n_801"]

# Curated drowsy clips — a clear Mild → Moderate → Severe → Microsleep progression.
# n_49 lives in the "not drowsiness" folder but is used here as a Severe example.
_DROWSY_PICKS = [
    {"name": "d_1",  "label": "Mild Drowsy",      "detail": "PERCLOS 8%  |  1 yawn  |  Stage 1",          "stage": 1},
    {"name": "d_12", "label": "Moderate Drowsy",  "detail": "PERCLOS ~30%  |  Stage 2",                   "stage": 2},
    {"name": "n_49", "label": "Severe Drowsy",    "detail": "sustained eye-closure  |  Stage 3",          "stage": 3},
    {"name": "d_15", "label": "Microsleep Risk",  "detail": "PERCLOS 77%  |  2 microsleeps  |  Stage 4",  "stage": 4},
]

# A clip with no detectable face → pipeline emits 'unknown' (data too poor).
_UNKNOWN_PICK = {
    "name": "unknown_no_face",
    "label": "Unknown — no face",
    "detail": "no detectable face  |  data too poor → Unknown",
    "stage": "unknown",
    "path": str(Path(__file__).parent.parent / "sample_videos" / "unknown_no_face.mp4"),
}


def _build_sample_library() -> List[Dict]:
    """Assemble the demo button list: fixed alert clips + curated drowsy clips."""
    samples: List[Dict] = []

    # Fixed alert clips from the "not drowsiness" folder (same every launch).
    for name in _ALERT_PIN:
        samples.append({
            "name": name,
            "label": f"Alert — {name}",
            "detail": f"{name}  |  SUST-DDD 'not drowsiness'  |  Stage 0",
            "stage": 0,
            "path": str(_ALERT_DIR / f"{name}.mp4"),
        })

    # Curated drowsy clips. n_49 comes from the alert folder, the rest from drowsy.
    for d in _DROWSY_PICKS:
        src = _ALERT_DIR if d["name"].startswith("n_") else _DROWSY_DIR
        samples.append({**d, "path": str(src / f"{d['name']}.mp4")})

    # An 'unknown' example — face not detectable, so the pipeline declines to label.
    samples.append(dict(_UNKNOWN_PICK))

    return samples


_SAMPLES: List[Dict] = _build_sample_library()


@dataclass
class WindowResult:
    index: int
    start: float
    label: FatigueLabel
    label_dict: dict
    bullets: List[str]


class FatigueApp:
    """Tkinter application wrapping the offline fatigue pipeline."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Driver Fatigue Labeller — Explainable Demo")
        self.root.geometry("1240x820")
        self.root.minsize(1100, 700)

        self.config = FatigueConfig(window_size_minutes=1)
        self.generator = LabelGenerator(self.config)
        self.window_seconds = tk.DoubleVar(value=5.0)
        self.target_fps = 15.0

        self._queue: queue.Queue = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._photo: Optional[ImageTk.PhotoImage] = None

        self._all_labels: List[FatigueLabel] = []
        self._all_results: List[WindowResult] = []
        self._current_video: str = ""
        self._export_labels: List[dict] = []
        self._export_review: List[dict] = []
        self._export_coverage: dict = {}

        self._build_ui()
        self.root.after(30, self._drain_queue)

    # ------------------------------------------------------------------ #
    # UI construction                                                    #
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        # ── top control bar ──────────────────────────────────────────────
        ctrl = ttk.Frame(self.root, padding=(6, 4))
        ctrl.pack(side=tk.TOP, fill=tk.X)

        # Sample library
        sample_frame = ttk.LabelFrame(ctrl, text="Try Sample Videos", padding=4)
        sample_frame.pack(side=tk.LEFT, padx=(0, 8))
        for s in _SAMPLES:
            col = _STAGE_HEX[s["stage"]]
            exists = Path(s["path"]).exists()
            tk.Button(
                sample_frame, text=s["label"],
                bg=col if exists else "#cccccc", fg="white",
                relief=tk.FLAT, padx=7, pady=3,
                font=("Segoe UI", 9),
                state=tk.NORMAL if exists else tk.DISABLED,
                command=lambda pth=s["path"]: self._load_sample(pth),
            ).pack(side=tk.LEFT, padx=2)

        ttk.Separator(ctrl, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Button(ctrl, text="Upload Video…", command=self._choose_video).pack(side=tk.LEFT)
        ttk.Label(ctrl, text="  Window (s):").pack(side=tk.LEFT)
        ttk.Spinbox(ctrl, from_=2, to=300, increment=1, width=5,
                    textvariable=self.window_seconds).pack(side=tk.LEFT)
        self.stop_btn = ttk.Button(ctrl, text="■ Stop", command=self._stop_worker,
                                   state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=6)
        self.path_lbl = ttk.Label(ctrl, text="No video selected", foreground="#666")
        self.path_lbl.pack(side=tk.LEFT, padx=6)

        # Export buttons (right side)
        exp = ttk.LabelFrame(ctrl, text="Export Outputs", padding=4)
        exp.pack(side=tk.RIGHT, padx=4)
        for label, kind in (
            ("labels.json", "labels"),
            ("review_queue.json", "review"),
            ("coverage_report.json", "coverage"),
        ):
            ttk.Button(exp, text=label,
                       command=lambda k=kind: self._export(k)).pack(side=tk.LEFT, padx=2)

        # ── notebook ─────────────────────────────────────────────────────
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=6, pady=(2, 6))

        t1, t2, t3, t4 = (ttk.Frame(self.nb) for _ in range(4))
        self.nb.add(t1, text="   Live Analysis   ")
        self.nb.add(t2, text="   Run Summary   ")
        self.nb.add(t3, text="   Human Review   ")
        self.nb.add(t4, text="   Assignment Demo   ")

        self._build_live_tab(t1)
        self._build_summary_tab(t2)
        self._build_review_tab(t3)
        self._build_demo_tab(t4)

    # ── Tab 1: Live Analysis ─────────────────────────────────────────────
    def _build_live_tab(self, p: ttk.Frame) -> None:
        body = ttk.Frame(p)
        body.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.Y)
        self.video_lbl = ttk.Label(left, background="#111")
        self.video_lbl.pack()
        self.metric_lbl = ttk.Label(left, text="EAR --  |  MAR --  |  Pitch --",
                                    font=("Consolas", 11))
        self.metric_lbl.pack(pady=4)
        self.banner = tk.Label(left, text="Pick a video to begin",
                               font=("Segoe UI", 15, "bold"),
                               bg="#969696", fg="white", height=2, width=34)
        self.banner.pack(fill=tk.X, pady=4)

        right = ttk.Frame(body)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0))

        ttk.Label(right, text="Reasoning — current window",
                  font=("Segoe UI", 11, "bold")).pack(anchor=tk.W)
        self.reason_txt = tk.Text(right, height=11, wrap=tk.WORD, font=("Segoe UI", 10))
        self.reason_txt.pack(fill=tk.BOTH, expand=False)
        self.reason_txt.configure(state=tk.DISABLED)

        ttk.Label(right, text="All windows this run",
                  font=("Segoe UI", 11, "bold")).pack(anchor=tk.W, pady=(8, 2))

        cols = ("win", "time", "stage", "score", "conf", "review")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=9)
        for c, w in zip(cols, (50, 100, 225, 70, 70, 70)):
            self.tree.heading(c, text=c.capitalize())
            self.tree.column(c, width=w, anchor=tk.W)
        sb = ttk.Scrollbar(right, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscroll=sb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.LEFT, fill=tk.Y)

    # ── Tab 2: Run Summary ───────────────────────────────────────────────
    def _build_summary_tab(self, p: ttk.Frame) -> None:
        p.columnconfigure(0, weight=1)
        p.columnconfigure(1, weight=1)

        # Dashboard cards
        cards = ttk.LabelFrame(p, text="Run Dashboard", padding=8)
        cards.grid(row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=6)

        self._summary_vars: Dict[str, tk.StringVar] = {}
        for key, label in [
            ("videos_processed", "Videos Processed"),
            ("total_windows",    "Total Windows"),
            ("coverage_pct",     "Coverage %"),
            ("mean_conf",        "Mean Confidence"),
            ("unknown_count",    "Unknown"),
            ("review_count",     "Review Required"),
        ]:
            v = tk.StringVar(value="—")
            self._summary_vars[key] = v
            card = ttk.LabelFrame(cards, text=label, padding=6)
            card.pack(side=tk.LEFT, padx=6, pady=2, fill=tk.Y)
            tk.Label(card, textvariable=v, font=("Segoe UI", 22, "bold"),
                     width=9, anchor=tk.CENTER).pack()

        # Stage distribution
        stage_f = ttk.LabelFrame(p, text="Stage Distribution", padding=8)
        stage_f.grid(row=1, column=0, sticky="nsew", padx=(10, 5), pady=4)

        self._stage_vars: Dict[str, tk.StringVar] = {}
        _stage_colours = {
            "alert": "#4caf50", "mild_drowsiness": "#b4c83c",
            "moderate_vigilance_decline": "#ffc800", "severe_drowsiness": "#ff8c00",
            "microsleep_risk": "#e63c3c", "unknown": "#969696",
        }
        for sname in ["Alert", "Mild Drowsiness", "Moderate Vigilance Decline",
                      "Severe Drowsiness", "Microsleep Risk", "Unknown"]:
            row = ttk.Frame(stage_f)
            row.pack(fill=tk.X, pady=2)
            key = sname.lower().replace(" ", "_")
            v = tk.StringVar(value="0")
            self._stage_vars[key] = v
            tk.Label(row, text="  ", bg=_stage_colours.get(key, "#666"),
                     width=2, relief=tk.FLAT).pack(side=tk.LEFT, padx=(0, 6))
            ttk.Label(row, text=f"{sname}:", width=28, anchor=tk.W).pack(side=tk.LEFT)
            ttk.Label(row, textvariable=v, font=("Segoe UI", 13, "bold"),
                      width=5).pack(side=tk.LEFT)

        # Evidence summary
        ev_f = ttk.LabelFrame(p, text="Aggregated Evidence (all labelled windows)", padding=8)
        ev_f.grid(row=1, column=1, sticky="nsew", padx=(5, 10), pady=4)

        self._ev_vars: Dict[str, tk.StringVar] = {}
        for field, label in [
            ("eye_closure_pct",   "Eye Closure % (mean PERCLOS)"),
            ("yawn_count",        "Total Yawns"),
            ("head_nods",         "Total Head Nods"),
            ("microsleep_count",  "Total Microsleeps"),
            ("max_eye_closure",   "Longest Eye Closure"),
        ]:
            row = ttk.Frame(ev_f)
            row.pack(fill=tk.X, pady=3)
            v = tk.StringVar(value="—")
            self._ev_vars[field] = v
            ttk.Label(row, text=f"{label}:", width=30, anchor=tk.W).pack(side=tk.LEFT)
            ttk.Label(row, textvariable=v, font=("Segoe UI", 13, "bold")).pack(side=tk.LEFT)

        # Final label table
        final_f = ttk.LabelFrame(p, text="Final Label Summary (per video)", padding=8)
        final_f.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=10, pady=4)
        cols = ("video", "final_stage", "score", "mean_conf", "coverage", "review_req")
        self.final_tree = ttk.Treeview(final_f, columns=cols, show="headings", height=4)
        for c, w in zip(cols, (180, 230, 80, 100, 90, 100)):
            self.final_tree.heading(c, text=c.replace("_", " ").capitalize())
            self.final_tree.column(c, width=w, anchor=tk.W)
        self.final_tree.pack(fill=tk.BOTH, expand=True)

        # Outcome report
        outcome_f = ttk.LabelFrame(p, text="Overall Outcome Report", padding=8)
        outcome_f.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=10, pady=4)
        self.outcome_txt = tk.Text(outcome_f, height=7, wrap=tk.WORD,
                                   font=("Consolas", 10), state=tk.DISABLED)
        sb2 = ttk.Scrollbar(outcome_f, orient=tk.VERTICAL, command=self.outcome_txt.yview)
        self.outcome_txt.configure(yscroll=sb2.set)
        self.outcome_txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb2.pack(side=tk.LEFT, fill=tk.Y)

        for r in range(4):
            p.rowconfigure(r, weight=1)

    # ── Tab 3: Human Review Queue ────────────────────────────────────────
    def _build_review_tab(self, p: ttk.Frame) -> None:
        hdr = ttk.Frame(p, padding=(10, 8, 10, 2))
        hdr.pack(fill=tk.X)
        ttk.Label(hdr, text="Flagged Windows — require human review",
                  font=("Segoe UI", 12, "bold")).pack(anchor=tk.W)
        ttk.Label(
            hdr,
            text=("Escalated when:  stage = Unknown  OR  confidence < 0.60"
                  "  OR  ≥ 2 soft quality failure modes are present."),
            font=("Segoe UI", 9), foreground="#555",
        ).pack(anchor=tk.W, pady=(2, 0))

        tree_f = ttk.Frame(p)
        tree_f.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        cols = ("video", "window", "stage", "conf", "reason", "failure_modes")
        self.review_tree = ttk.Treeview(tree_f, columns=cols, show="headings", height=14)
        for c, w in zip(cols, (140, 140, 200, 70, 180, 240)):
            self.review_tree.heading(c, text=c.replace("_", " ").capitalize())
            self.review_tree.column(c, width=w, anchor=tk.W)
        sb = ttk.Scrollbar(tree_f, orient=tk.VERTICAL, command=self.review_tree.yview)
        self.review_tree.configure(yscroll=sb.set)
        self.review_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.LEFT, fill=tk.Y)

        self.review_count_lbl = ttk.Label(p, text="Run an analysis to see the review queue.",
                                          font=("Segoe UI", 10), foreground="#888")
        self.review_count_lbl.pack(anchor=tk.W, padx=10, pady=4)

    # ── Tab 4: Assignment Demo ───────────────────────────────────────────
    def _build_demo_tab(self, p: ttk.Frame) -> None:
        body = ttk.Frame(p, padding=12)
        body.pack(fill=tk.BOTH, expand=True)

        # Left: pipeline diagram
        arch_f = ttk.LabelFrame(body, text="Pipeline Architecture", padding=10)
        arch_f.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 14))
        arch_text = (
            "  Video File\n"
            "      │\n"
            "  ┌──────────────────────┐\n"
            "  │  MediaPipe FaceMesh  │\n"
            "  │  478 landmarks       │\n"
            "  │  (frozen / offline)  │\n"
            "  └──────────────────────┘\n"
            "      │\n"
            "  ┌──────────────────────┐\n"
            "  │  Feature Extraction  │\n"
            "  │  EAR  · PERCLOS      │\n"
            "  │  MAR  · Yawn count   │\n"
            "  │  Pitch / Nod count   │\n"
            "  │  Microsleep events   │\n"
            "  └──────────────────────┘\n"
            "      │   per-minute rates\n"
            "  ┌──────────────────────┐\n"
            "  │  Mamdani Fuzzy FIS   │\n"
            "  │  4 inputs · 24 rules │\n"
            "  │  centroid defuzz.    │\n"
            "  └──────────────────────┘\n"
            "      │   score 0–100\n"
            "  ┌──────────────────────┐\n"
            "  │  Label Generator     │\n"
            "  │  Stage 0–4 + Unknown │\n"
            "  │  confidence + reason │\n"
            "  └──────────────────────┘\n"
            "      │\n"
            "  ┌──────────────────────┐\n"
            "  │  labels.json         │\n"
            "  │  review_queue.json   │\n"
            "  │  coverage_report.json│\n"
            "  └──────────────────────┘\n"
        )
        tk.Label(arch_f, text=arch_text, font=("Consolas", 9), justify=tk.LEFT,
                 anchor=tk.NW, bg="#f8f8f8", relief=tk.SUNKEN, padx=8, pady=6).pack()

        # Right: decisions + live stats + sample library
        right = ttk.Frame(body)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        design_f = ttk.LabelFrame(right, text="Key Design Decisions", padding=10)
        design_f.pack(fill=tk.X, pady=(0, 8))
        for title, desc in [
            ("No ML training",          "Only frozen FaceMesh for landmark localisation — fully offline."),
            ("Transparent rules",       "24 Mamdani fuzzy rules, each auditable and explainable."),
            ("Unknown gating",          "Data-poor windows never receive a forced label."),
            ("Window-length invariant", "Counts normalised to per-minute rates; 1-min floor."),
            ("Three output artifacts",  "labels.json  +  review_queue.json  +  coverage_report.json."),
            ("Full audit trail",        "Every label: reasoning bullets, top fuzzy rule, evidence block."),
            ("Human review escalation", "Low confidence / quality failure modes → review queue."),
        ]:
            row = ttk.Frame(design_f)
            row.pack(fill=tk.X, pady=1)
            tk.Label(row, text=f"✔  {title}:", font=("Segoe UI", 9, "bold"),
                     anchor=tk.W, width=24).pack(side=tk.LEFT)
            ttk.Label(row, text=desc, font=("Segoe UI", 9), anchor=tk.W).pack(side=tk.LEFT)

        live_f = ttk.LabelFrame(right, text="Live Run Statistics", padding=10)
        live_f.pack(fill=tk.X, pady=(0, 8))
        self._demo_vars: Dict[str, tk.StringVar] = {}
        for key, label in [
            ("coverage",  "Coverage %"),
            ("review_q",  "Review Queue"),
            ("unknown",   "Unknown Windows"),
            ("mean_conf", "Mean Confidence"),
        ]:
            row = ttk.Frame(live_f)
            row.pack(fill=tk.X, pady=2)
            v = tk.StringVar(value="—")
            self._demo_vars[key] = v
            ttk.Label(row, text=f"{label}:", width=20, anchor=tk.W).pack(side=tk.LEFT)
            ttk.Label(row, textvariable=v, font=("Segoe UI", 16, "bold")).pack(side=tk.LEFT)

        lib_f = ttk.LabelFrame(right, text="Sample Video Library", padding=10)
        lib_f.pack(fill=tk.X)
        tk.Label(lib_f, text=f"  {'Status':<9}{'File':<16}{'Description'}",
                 font=("Consolas", 9, "bold"), justify=tk.LEFT, anchor=tk.NW).pack(anchor=tk.W)
        for s in _SAMPLES:
            exists = Path(s["path"]).exists()
            status = "✓ ready" if exists else "✗ missing"
            col = "#27ae60" if exists else "#c0392b"
            row = ttk.Frame(lib_f)
            row.pack(fill=tk.X)
            tk.Label(row, text=f"  {status}", font=("Consolas", 9),
                     fg=col, width=10, anchor=tk.W).pack(side=tk.LEFT)
            ttk.Label(row, text=f"  {s['name']}.mp4   {s['detail']}",
                      font=("Consolas", 9), anchor=tk.W).pack(side=tk.LEFT)

    # ------------------------------------------------------------------ #
    # Actions                                                            #
    # ------------------------------------------------------------------ #
    def _load_sample(self, video_path: str) -> None:
        path = Path(video_path)
        if not path.exists():
            tk.messagebox.showerror(
                "Sample not found",
                f"{path.name} is missing from the dataset:\n{path.parent}",
            )
            return
        self._start_analysis(str(path))

    def _choose_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a driver-facing video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if path:
            self._start_analysis(path)

    def _start_analysis(self, path: str) -> None:
        self._stop_worker()
        self._current_video = Path(path).name
        self.path_lbl.config(text=self._current_video)
        for row in self.tree.get_children():
            self.tree.delete(row)
        self._all_labels.clear()
        self._all_results.clear()
        self._set_reason(["Analysing…  landmark overlay will appear on the video."])
        self._stop.clear()
        self.stop_btn.config(state=tk.NORMAL)
        self.nb.select(0)
        self._worker = threading.Thread(target=self._process, args=(path,), daemon=True)
        self._worker.start()

    def _stop_worker(self) -> None:
        self._stop.set()
        self.stop_btn.config(state=tk.DISABLED)

    def _export(self, kind: str) -> None:
        data_map = {
            "labels":   (self._export_labels,   "labels.json"),
            "review":   (self._export_review,    "review_queue.json"),
            "coverage": (self._export_coverage,  "coverage_report.json"),
        }
        data, default_name = data_map[kind]
        if not data:
            tk.messagebox.showinfo("No data", "Run an analysis first, then export.")
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".json", initialfile=default_name,
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if save_path:
            Path(save_path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ #
    # Worker thread                                                      #
    # ------------------------------------------------------------------ #
    def _process(self, path: str) -> None:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self._queue.put(("error", f"Cannot open {path}"))
            return
        src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        eff_fps = self.target_fps if 0 < self.target_fps < src_fps else src_fps
        step = max(1, int(round(src_fps / eff_fps)))
        win_secs = float(self.window_seconds.get())
        win_frames = max(1, int(round(win_secs * eff_fps)))

        buffer: List[FrameSignals] = []
        win_index = 0
        raw = -1
        delay = 1.0 / eff_fps

        with FaceMeshExtractor(self.config) as extractor:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                raw += 1
                if raw % step != 0:
                    continue
                signals, pts = extractor.process_frame_detailed(frame)
                buffer.append(signals)
                annotated = self._annotate(frame, signals, pts)
                self._queue.put(("frame", annotated, signals))

                if len(buffer) >= win_frames:
                    start = win_index * win_secs
                    feats = aggregate_window(
                        buffer, win_index, start, start + win_secs, eff_fps, self.config)
                    label = self.generator.generate(feats)
                    bullets = explain(feats, label, self.config)
                    self._queue.put((
                        "window",
                        WindowResult(win_index, start, label, label.to_dict(), bullets),
                    ))
                    buffer = []
                    win_index += 1
                threading.Event().wait(delay)

        if buffer and not self._stop.is_set():
            start = win_index * win_secs
            feats = aggregate_window(
                buffer, win_index, start,
                start + len(buffer) / eff_fps, eff_fps, self.config)
            label = self.generator.generate(feats)
            bullets = explain(feats, label, self.config)
            self._queue.put((
                "window",
                WindowResult(win_index, start, label, label.to_dict(), bullets),
            ))
        cap.release()
        self._queue.put(("done",))

    def _annotate(self, frame: np.ndarray, signals: FrameSignals,
                  pts: Optional[np.ndarray]) -> np.ndarray:
        if pts is not None:
            for grp, col in (
                (LEFT_EYE_IDX, (0, 255, 0)), (RIGHT_EYE_IDX, (0, 255, 0)),
                (MOUTH_IDX, (255, 200, 0)), (POSE_LANDMARK_IDX, (255, 0, 255)),
            ):
                for i in grp:
                    cv2.circle(frame, (int(pts[i][0]), int(pts[i][1])), 2, col, -1)
        h, w = frame.shape[:2]
        scale = _DISPLAY_W / w
        return cv2.resize(frame, (_DISPLAY_W, int(h * scale)))

    # ------------------------------------------------------------------ #
    # Main-thread queue drain                                            #
    # ------------------------------------------------------------------ #
    def _drain_queue(self) -> None:
        try:
            while True:
                msg = self._queue.get_nowait()
                kind = msg[0]
                if kind == "frame":
                    self._show_frame(msg[1], msg[2])
                elif kind == "window":
                    self._show_window(msg[1])
                elif kind == "error":
                    self._set_reason([f"⚠  Error: {msg[1]}"])
                    self.stop_btn.config(state=tk.DISABLED)
                elif kind == "done":
                    self.stop_btn.config(state=tk.DISABLED)
                    self._finalise_run()
        except queue.Empty:
            pass
        self.root.after(30, self._drain_queue)

    def _show_frame(self, bgr: np.ndarray, signals: FrameSignals) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_lbl.config(image=self._photo)
        ear   = f"{signals.ear:.3f}"         if signals.ear   is not None else "--"
        mar   = f"{signals.mar:.3f}"         if signals.mar   is not None else "--"
        pitch = f"{signals.pose.pitch:+.1f}°" if signals.pose else "--"
        face  = "" if signals.face_detected else "   [NO FACE]"
        self.metric_lbl.config(text=f"EAR {ear}  |  MAR {mar}  |  Pitch {pitch}{face}")

    def _show_window(self, res: WindowResult) -> None:
        self._all_labels.append(res.label)
        self._all_results.append(res)
        ld    = res.label_dict
        stage = ld["fatigue_stage"]
        colour = _STAGE_HEX.get(stage, "#969696")
        if stage == "unknown":
            title = f"UNKNOWN\n{ld.get('reason', 'data quality')}"
        else:
            title = (f"STAGE {stage}:  {ld['stage_name']}\n"
                     f"score {ld['fatigue_score']}  ·  conf {ld['confidence']}")
        self.banner.config(text=title, bg=colour)
        self._set_reason(res.bullets)
        review_flag = "⚠ Yes" if ld.get("needs_review") else "No"
        self.tree.insert("", tk.END, values=(
            res.index,
            seconds_to_timestamp(res.start),
            ld["stage_name"] if stage != "unknown" else "Unknown",
            ld.get("fatigue_score", "—"),
            ld.get("confidence",    "—"),
            review_flag,
        ))

    # ------------------------------------------------------------------ #
    # Run finalisation — populate summary, review, demo tabs             #
    # ------------------------------------------------------------------ #
    def _finalise_run(self) -> None:
        if not self._all_labels:
            return
        coverage = summarize(self._all_labels, self.config)

        # Build export payloads
        self._export_labels   = [r.label_dict for r in self._all_results]
        self._export_coverage = coverage.to_dict()
        review_items = [r for r in self._all_results if r.label_dict.get("needs_review")]
        self._export_review = [
            {
                "video":               self._current_video,
                "window_start":        r.label_dict["window_start"],
                "window_end":          r.label_dict["window_end"],
                "stage_name":          r.label_dict["stage_name"],
                "confidence":          r.label_dict.get("confidence"),
                "review_reason":       r.label_dict.get("review_reason"),
                "active_failure_modes": r.label.active_failure_modes,
                "reasoning":           r.label_dict.get("reasoning", []),
            }
            for r in review_items
        ]

        # ── Summary tab: dashboard cards ──────────────────────────────
        cov_pct = coverage.coverage_percentage
        self._summary_vars["videos_processed"].set("1")
        self._summary_vars["total_windows"].set(str(coverage.total_windows))
        self._summary_vars["coverage_pct"].set(f"{cov_pct:.1f}%")
        self._summary_vars["mean_conf"].set(f"{coverage.mean_confidence:.3f}")
        self._summary_vars["unknown_count"].set(str(coverage.unknown_windows))
        self._summary_vars["review_count"].set(str(coverage.review_windows))

        for key in self._stage_vars:
            self._stage_vars[key].set("0")
        for sname, count in coverage.stage_distribution.items():
            key = sname.lower().replace(" ", "_")
            if key in self._stage_vars:
                self._stage_vars[key].set(str(count))

        # Evidence aggregation
        all_ev = [
            r.label_dict.get("evidence", {})
            for r in self._all_results
            if r.label_dict.get("fatigue_stage") != "unknown"
        ]
        if all_ev:
            def _avg(f: str) -> float:
                v = [e.get(f, 0) for e in all_ev if e.get(f) is not None]
                return sum(v) / len(v) if v else 0.0
            def _total(f: str) -> int:
                return sum(int(e.get(f, 0)) for e in all_ev)
            def _max_f(f: str) -> float:
                v = [float(e.get(f, 0)) for e in all_ev]
                return max(v) if v else 0.0
            self._ev_vars["eye_closure_pct"].set(f"{_avg('eye_closure_pct'):.1f}%")
            self._ev_vars["yawn_count"].set(str(_total("yawn_count")))
            self._ev_vars["head_nods"].set(str(_total("head_nods")))
            self._ev_vars["microsleep_count"].set(str(_total("microsleep_count")))
            self._ev_vars["max_eye_closure"].set(f"{_max_f('max_eye_closure_sec'):.2f} s")

        # Final label table
        for row in self.final_tree.get_children():
            self.final_tree.delete(row)
        valid = [r for r in self._all_results
                 if r.label_dict.get("fatigue_stage") != "unknown"]
        if valid:
            worst = max(valid, key=lambda r: r.label_dict.get("fatigue_score") or 0)
            ld = worst.label_dict
            confs = [r.label_dict.get("confidence", 0) for r in valid
                     if r.label_dict.get("confidence") is not None]
            mean_conf = sum(confs) / max(len(confs), 1)
            self.final_tree.insert("", tk.END, values=(
                self._current_video, ld["stage_name"],
                ld.get("fatigue_score", "—"), f"{mean_conf:.3f}",
                f"{cov_pct:.0f}%",
                "Yes" if coverage.review_windows > 0 else "No",
            ))

        # Outcome report
        indicators = self._compute_indicators(all_ev)
        meets_str = ("✓ MEETS target (≥ 60%)" if coverage.meets_60pct_target
                     else "✗ BELOW 60% target")
        dist_str = "  ".join(f"{k}: {v}" for k, v in coverage.stage_distribution.items())
        report = (
            f"OVERALL OUTCOME — {self._current_video}\n"
            f"{'─' * 60}\n"
            f"Stage Distribution:   {dist_str}\n"
            f"Coverage:             {cov_pct:.1f}%   {meets_str}\n"
            f"Mean Confidence:      {coverage.mean_confidence:.3f}\n"
            f"Review Queue Size:    {coverage.review_windows}\n"
            f"Unknown Windows:      {coverage.unknown_windows}\n"
            f"{'─' * 60}\n"
            f"Most Common Fatigue Indicators:\n"
            + "\n".join(f"  • {ind}" for ind in indicators)
        )
        self.outcome_txt.configure(state=tk.NORMAL)
        self.outcome_txt.delete("1.0", tk.END)
        self.outcome_txt.insert(tk.END, report)
        self.outcome_txt.configure(state=tk.DISABLED)

        # ── Review tab ──────────────────────────────────────────────
        for row in self.review_tree.get_children():
            self.review_tree.delete(row)
        for item in self._export_review:
            fm = ", ".join(item.get("active_failure_modes") or []) or "—"
            self.review_tree.insert("", tk.END, values=(
                item["video"],
                f"{item['window_start']} – {item['window_end']}",
                item["stage_name"],
                item.get("confidence") if item.get("confidence") is not None else "—",
                item.get("review_reason") or "—",
                fm,
            ))
        n = len(self._export_review)
        self.review_count_lbl.config(
            text=(f"⚠  {n} window(s) flagged for human review." if n
                  else "✓  No windows flagged — clean run."),
            foreground="#c0392b" if n else "#27ae60",
        )

        # ── Demo tab ────────────────────────────────────────────────
        self._demo_vars["coverage"].set(f"{cov_pct:.1f}%")
        self._demo_vars["review_q"].set(str(coverage.review_windows))
        self._demo_vars["unknown"].set(str(coverage.unknown_windows))
        self._demo_vars["mean_conf"].set(f"{coverage.mean_confidence:.3f}")

    def _compute_indicators(self, evidence_list: List[dict]) -> List[str]:
        if not evidence_list:
            return ["No labelled data available."]
        avg_eye   = sum(e.get("eye_closure_pct", 0) for e in evidence_list) / len(evidence_list)
        total_y   = sum(int(e.get("yawn_count", 0)) for e in evidence_list)
        total_n   = sum(int(e.get("head_nods", 0)) for e in evidence_list)
        total_ms  = sum(int(e.get("microsleep_count", 0)) for e in evidence_list)
        max_close = max((float(e.get("max_eye_closure_sec", 0)) for e in evidence_list), default=0.0)

        indicators = []
        if avg_eye >= 40:
            indicators.append(f"Very elevated eye closure (mean PERCLOS {avg_eye:.0f}%)")
        elif avg_eye >= 15:
            indicators.append(f"Elevated eye closure (mean PERCLOS {avg_eye:.0f}%)")
        else:
            indicators.append(f"Normal eye openness (mean PERCLOS {avg_eye:.0f}%)")

        indicators.append(
            f"Frequent yawning ({total_y} yawn(s) detected)" if total_y >= 5
            else f"Occasional yawning ({total_y} yawn(s) detected)" if total_y
            else "No yawns detected"
        )
        indicators.append(
            f"Repeated head nodding ({total_n} nod(s))" if total_n >= 3
            else f"Occasional head nodding ({total_n} nod(s))" if total_n
            else "No head nods detected"
        )
        indicators.append(
            f"Microsleep events detected ({total_ms} occurrence(s); longest {max_close:.1f} s)"
            if total_ms else "No microsleep events"
        )
        return indicators

    def _set_reason(self, bullets: List[str]) -> None:
        self.reason_txt.configure(state=tk.NORMAL)
        self.reason_txt.delete("1.0", tk.END)
        for b in bullets:
            self.reason_txt.insert(tk.END, f"•  {b}\n\n")
        self.reason_txt.configure(state=tk.DISABLED)


def main() -> int:
    root = tk.Tk()
    FatigueApp(root)
    # Bring the window to the foreground — on Windows the Tk window often
    # opens behind the terminal/editor, making it look like nothing happened.
    root.update_idletasks()
    root.deiconify()
    root.lift()
    root.attributes("-topmost", True)
    root.after(200, lambda: root.attributes("-topmost", False))
    root.focus_force()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
