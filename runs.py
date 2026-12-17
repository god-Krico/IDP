"""Run archiving and download bundling.

The processors write their artifacts to flat paths inside output/ (for example
output/progress_report.json), so each new analysis overwrites the last. This
module snapshots those artifacts into output/runs/<run_id>/ right after a run
finishes, so every analysis is kept and can be browsed or downloaded later.

Layout:
    output/runs/<run_id>/manifest.json   run metadata (video, analysis, timing)
    output/runs/<run_id>/<artifacts>     copies of the processor outputs
    output/runs/<run_id>/*.csv           flattened tables for spreadsheet use
"""

import csv
import datetime
import io
import json
import os
import re
import shutil
import zipfile

OUTPUT_DIR = "output"
RUNS_DIR = os.path.join(OUTPUT_DIR, "runs")

# Artifacts each analysis produces, relative to OUTPUT_DIR. Missing files are
# skipped silently — safety images only exist when an incident was captured.
ARTIFACTS = {
    "progress": [
        "progress_report.json",
    ],
    "productivity": [
        "productivity_report.json",
        "productivity_heatmap.png",
        "productivity_spaghetti.png",
    ],
    "safety": [
        "safety_report.json",
        "safety_best_frame.jpg",
        "safety_zone_boundary.jpg",
        "safety_no_ppe_frame.jpg",
        "safety_caution_frame.jpg",
    ],
}

ANALYSIS_LABELS = {
    "progress": "Progress Tracking",
    "productivity": "Productivity Analytics",
    "safety": "Safety Monitoring",
}


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(text))[:60]


def make_run_id(video_path: str, analysis: str) -> str:
    """Build a sortable, unique-per-second run id."""
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_{_slug(os.path.splitext(os.path.basename(video_path))[0])}_{analysis}"


# ── CSV flattening ────────────────────────────────────────────────────────────

def _write_progress_csv(report: dict, dest: str) -> None:
    """Flatten the per-mould stage timelines into one time-cycle sheet."""
    rows = []
    for mould_name, stages in (report.get("timelines") or {}).items():
        for stage in stages:
            rows.append({
                "Mould": mould_name,
                "Stage": stage.get("stage", ""),
                "Start": stage.get("start", ""),
                "End": stage.get("end", ""),
                "Duration": stage.get("duration", ""),
            })
    if not rows:
        return
    with open(dest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_productivity_csv(report: dict, dest: str) -> None:
    """Flatten per-mould timeline history into one row per recorded state."""
    rows = []
    for mould_id, states in (report.get("timeline_history") or {}).items():
        for entry in states:
            if isinstance(entry, dict):
                row = {"Mould": mould_id}
                row.update(entry)
                rows.append(row)
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    with open(dest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_safety_csv(report: dict, dest: str) -> None:
    """Flatten the safety event log into one row per event."""
    events = report.get("event_log") or report.get("events") or []
    rows = [e for e in events if isinstance(e, dict)]
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    with open(dest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


_CSV_WRITERS = {
    "progress": ("time_cycle_sheet.csv", _write_progress_csv),
    "productivity": ("productivity_timeline.csv", _write_productivity_csv),
    "safety": ("safety_events.csv", _write_safety_csv),
}


# ── Archiving ─────────────────────────────────────────────────────────────────

def archive_run(analysis: str, video_path: str, extra: dict | None = None,
                display_name: str | None = None) -> str | None:
    """Snapshot the current output/ artifacts for `analysis` into a new run dir.

    video_path may be a local path or a streaming URL; display_name carries the
    readable label used in the run id and manifest.

    Returns the run_id, or None if the analysis produced no artifacts at all.
    """
    names = ARTIFACTS.get(analysis, [])
    present = [n for n in names if os.path.exists(os.path.join(OUTPUT_DIR, n))]
    if not present:
        return None

    label = display_name or os.path.basename(str(video_path))
    run_id = make_run_id(label, analysis)
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)

    for name in present:
        shutil.copy2(os.path.join(OUTPUT_DIR, name), os.path.join(run_dir, name))

    # Derive a spreadsheet-friendly CSV from the primary JSON report.
    json_name = next((n for n in present if n.endswith(".json")), None)
    if json_name and analysis in _CSV_WRITERS:
        csv_name, writer = _CSV_WRITERS[analysis]
        try:
            with open(os.path.join(run_dir, json_name), encoding="utf-8") as f:
                report = json.load(f)
            writer(report, os.path.join(run_dir, csv_name))
        except (json.JSONDecodeError, OSError, KeyError, TypeError):
            # A malformed report should not lose the run; the JSON is archived.
            pass

    manifest = {
        "run_id": run_id,
        "analysis": analysis,
        "analysis_label": ANALYSIS_LABELS.get(analysis, analysis),
        "video": label,
        "video_path": str(video_path),
        "streamed": str(video_path).startswith(("http://", "https://")),
        "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "files": sorted(os.listdir(run_dir)),
    }
    if extra:
        manifest["settings"] = extra
    with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return run_id


def list_runs() -> list[dict]:
    """Return every archived run's manifest, newest first."""
    if not os.path.isdir(RUNS_DIR):
        return []
    manifests = []
    for run_id in os.listdir(RUNS_DIR):
        path = os.path.join(RUNS_DIR, run_id, "manifest.json")
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                manifests.append(json.load(f))
        except (json.JSONDecodeError, OSError):
            continue
    return sorted(manifests, key=lambda m: m.get("run_id", ""), reverse=True)


def run_dir(run_id: str) -> str:
    return os.path.join(RUNS_DIR, run_id)


def delete_run(run_id: str) -> None:
    shutil.rmtree(run_dir(run_id), ignore_errors=True)


def bundle_zip(run_ids: list[str]) -> bytes:
    """Zip the given runs into an in-memory archive for st.download_button."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for run_id in run_ids:
            directory = run_dir(run_id)
            if not os.path.isdir(directory):
                continue
            for root, _, files in os.walk(directory):
                for name in files:
                    full = os.path.join(root, name)
                    arcname = os.path.join(run_id, os.path.relpath(full, directory))
                    zf.write(full, arcname)
    return buffer.getvalue()
