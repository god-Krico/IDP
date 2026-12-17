"""Sequential analysis queue for the dashboard.

Videos are queued as jobs; each job names one or more analyses to run. The
queue advances one analysis per Streamlit rerun, which keeps every existing
live-preview code path in dashboard.py working unchanged — the queue simply
decides which video and which analysis the current rerun should execute.

Flow per rerun:
    current_task()      -> ("progress", job) or None
    ... dashboard runs that analysis, rendering live as it always has ...
    task_finished(run_id)  -> advance; reruns until the queue drains
"""

import datetime
import os
import uuid

import streamlit as st

ANALYSES = ["progress", "productivity", "safety"]

ANALYSIS_LABELS = {
    "progress": "📊 Progress",
    "productivity": "⚡ Productivity",
    "safety": "🦺 Safety",
}


def init_state() -> None:
    """Create queue keys in session state. Safe to call on every rerun."""
    st.session_state.setdefault("jq_jobs", [])       # pending jobs
    st.session_state.setdefault("jq_current", None)  # job being processed
    st.session_state.setdefault("jq_running", False)
    st.session_state.setdefault("jq_log", [])        # completed-task records


def add_job(video_path: str, analyses: list[str], settings: dict | None = None,
            boundary_points: list | None = None, video_name: str | None = None) -> str:
    """Append a job. `analyses` is a subset of ANALYSES, run in that order.

    video_path may be a local path or a streaming URL; video_name carries the
    human-readable label, since a URL has no useful basename.
    """
    ordered = [a for a in ANALYSES if a in analyses]
    if not ordered:
        raise ValueError("A queued job must include at least one analysis.")

    job = {
        "id": uuid.uuid4().hex[:8],
        "video_path": str(video_path),
        "video_name": video_name or os.path.basename(str(video_path)),
        "analyses": ordered,
        "settings": settings or {},
        "boundary_points": boundary_points or [],
        "queued_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "step": 0,
    }
    st.session_state.jq_jobs.append(job)
    return job["id"]


def remove_job(job_id: str) -> None:
    st.session_state.jq_jobs = [j for j in st.session_state.jq_jobs if j["id"] != job_id]


def move_job(job_id: str, delta: int) -> None:
    """Shift a pending job earlier (-1) or later (+1) in the queue."""
    jobs = st.session_state.jq_jobs
    index = next((i for i, j in enumerate(jobs) if j["id"] == job_id), None)
    if index is None:
        return
    target = index + delta
    if not 0 <= target < len(jobs):
        return
    jobs[index], jobs[target] = jobs[target], jobs[index]


def clear_pending() -> None:
    st.session_state.jq_jobs = []


def start() -> None:
    """Begin processing. The next rerun picks up the first task."""
    if st.session_state.jq_jobs or st.session_state.jq_current:
        st.session_state.jq_running = True


def stop() -> None:
    """Halt after the current analysis finishes; the rest stays queued."""
    st.session_state.jq_running = False
    current = st.session_state.jq_current
    if current:
        # Return the partially-processed job to the front so nothing is lost.
        st.session_state.jq_jobs.insert(0, current)
        st.session_state.jq_current = None


def is_running() -> bool:
    return bool(st.session_state.get("jq_running"))


def pending_count() -> int:
    return len(st.session_state.get("jq_jobs", []))


def remaining_tasks() -> int:
    """Total analyses still to run, including the in-flight job's remainder."""
    total = sum(len(j["analyses"]) for j in st.session_state.get("jq_jobs", []))
    current = st.session_state.get("jq_current")
    if current:
        total += len(current["analyses"]) - current["step"]
    return total


def current_task():
    """Return (analysis, job) for this rerun, or None when idle or drained.

    Promotes the next pending job when the previous one is exhausted, and
    switches the queue off once nothing is left.
    """
    if not st.session_state.get("jq_running"):
        return None

    current = st.session_state.get("jq_current")
    if current is None or current["step"] >= len(current["analyses"]):
        if not st.session_state.jq_jobs:
            st.session_state.jq_running = False
            st.session_state.jq_current = None
            return None
        current = st.session_state.jq_jobs.pop(0)
        current["step"] = 0
        st.session_state.jq_current = current

    return current["analyses"][current["step"]], current


def task_finished(run_id: str | None = None, error: str | None = None) -> None:
    """Record the outcome of the current analysis and advance one step."""
    current = st.session_state.get("jq_current")
    if not current:
        return

    analysis = current["analyses"][current["step"]]
    st.session_state.jq_log.append({
        "video": current["video_name"],
        "analysis": analysis,
        "run_id": run_id,
        "error": error,
        "finished_at": datetime.datetime.now().strftime("%H:%M:%S"),
    })

    current["step"] += 1
    if current["step"] >= len(current["analyses"]):
        st.session_state.jq_current = None
        if not st.session_state.jq_jobs:
            st.session_state.jq_running = False
