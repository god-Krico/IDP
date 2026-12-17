"""Registry of video sources the dashboard can analyse.

A source is either a local file or a remote URL that is **streamed in place**.
`cv2.VideoCapture` accepts a URL wherever it accepts a path, and both hosts
below serve HTTP byte ranges, so the processors never need to know which.

Two remote hosts are supported:

  huggingface  Recommended. Served from a CDN with no anonymous download
               quota, so a large file stays reachable indefinitely. Requires
               the repo to be public for streaming (a private repo would need
               an auth header on every range request, which FFmpeg cannot be
               given reliably — download those instead).

  gdrive       Convenient for ad-hoc links, but Google enforces a daily
               download cap per publicly shared file. Multi-GB files exhaust
               it quickly, after which the file is unreachable for everyone
               for ~24 hours. Fine for short clips; risky for a live demo.

Why streaming rather than downloading: this footage is timelapse, so the
camera cannot exploit temporal redundancy and writes an enormous file for a
short runtime (~70 Mbps). Downloading it in full is slow and needs the disk;
streaming reads only the bytes the decoder actually consumes.
"""

import json
import os

import gdrive

VIDEO_DIR = "video"
SOURCES_FILE = os.path.join(VIDEO_DIR, "sources.json")

HF_ENDPOINT = "https://huggingface.co"

# Public casting-yard footage, hosted so anyone can stream it without a quota.
SAMPLE_HF_REPO = "god-Krico/idp-footage"
SAMPLE_HF_REPO_TYPE = "dataset"
SAMPLE_HF_FILES = [f"TLC{i}.MP4" for i in range(1, 8)]

# The featured demo recording — preselected in the sidebar and named on the
# showcase site, so a first-time visitor lands on a known-good video.
DEMO_FILE = "TLC1.MP4"


def demo_url() -> str:
    return hf_url(SAMPLE_HF_REPO, DEMO_FILE, repo_type=SAMPLE_HF_REPO_TYPE)


def is_demo(target) -> bool:
    return str(target) == demo_url()


# ── Registry persistence ──────────────────────────────────────────────────────

def _load() -> list[dict]:
    if not os.path.exists(SOURCES_FILE):
        return []
    try:
        with open(SOURCES_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save(sources: list[dict]) -> None:
    os.makedirs(VIDEO_DIR, exist_ok=True)
    with open(SOURCES_FILE, "w", encoding="utf-8") as f:
        json.dump(sources, f, indent=2)


def list_sources() -> list[dict]:
    return _load()


def remove(source_id: str) -> None:
    _save([s for s in _load() if s.get("id") != source_id])


def _register(record: dict) -> dict:
    sources = _load()
    for existing in sources:
        if existing.get("id") == record["id"]:
            return existing
    sources.append(record)
    _save(sources)
    return record


# ── Hugging Face ──────────────────────────────────────────────────────────────

def hf_url(repo_id: str, filename: str, revision: str = "main",
           repo_type: str = "dataset") -> str:
    """Direct, range-capable URL for a file in a public HF repo."""
    prefix = "" if repo_type == "model" else f"{repo_type}s/"
    return f"{HF_ENDPOINT}/{prefix}{repo_id}/resolve/{revision}/{filename}"


def add_huggingface(repo_id: str, filename: str, revision: str = "main",
                    repo_type: str = "dataset") -> dict:
    """Register a public HF-hosted video for streaming.

    Verifies the URL is publicly reachable and range-capable before accepting
    it, so a private or misnamed file fails here rather than mid-analysis.
    """
    import requests

    repo_id = repo_id.strip().strip("/")
    filename = filename.strip().lstrip("/")
    if not repo_id or not filename:
        raise ValueError("Both a repo id and a filename are required.")

    url = hf_url(repo_id, filename, revision, repo_type)
    try:
        resp = requests.get(url, headers={"Range": "bytes=0-1023"},
                            stream=True, timeout=60, allow_redirects=True)
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach Hugging Face: {exc}") from exc

    with resp:
        if resp.status_code in (401, 403):
            raise RuntimeError(
                "Hugging Face refused anonymous access. Streaming needs the "
                "repo to be public — make it public, or download the file "
                "instead of streaming it."
            )
        if resp.status_code == 404:
            raise RuntimeError(
                f"Not found: {repo_id}/{filename} (repo_type={repo_type}, "
                f"revision={revision}). Check the repo id, the file path "
                "inside the repo, and whether it is a dataset or model repo."
            )
        if resp.status_code not in (200, 206):
            raise RuntimeError(f"Hugging Face returned HTTP {resp.status_code}.")

        total = 0
        content_range = resp.headers.get("content-range", "")
        if "/" in content_range:
            try:
                total = int(content_range.rsplit("/", 1)[1])
            except ValueError:
                total = 0

    return _register({
        "id": f"hf:{repo_type}:{repo_id}:{revision}:{filename}",
        "kind": "huggingface",
        "name": os.path.basename(filename),
        "url": url,
        "size_bytes": total,
        "detail": f"{repo_id} · {filename}",
    })


VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


def list_hf_videos(repo_id: str = SAMPLE_HF_REPO,
                   repo_type: str = SAMPLE_HF_REPO_TYPE) -> list[dict]:
    """List the video files in a public HF repo, with sizes.

    Reads the repo listing rather than a hardcoded filename list, so footage
    added later shows up without a code change.
    """
    from huggingface_hub import HfApi

    info = HfApi().repo_info(repo_id, repo_type=repo_type, files_metadata=True)
    videos = [
        {"filename": s.rfilename, "size_bytes": s.size or 0}
        for s in info.siblings
        if s.rfilename.lower().endswith(VIDEO_EXTENSIONS)
    ]
    return sorted(videos, key=lambda v: v["filename"])


def add_sample_footage(repo_id: str = SAMPLE_HF_REPO,
                       repo_type: str = SAMPLE_HF_REPO_TYPE) -> list[dict]:
    """Register every video in the public sample repo. Returns what was added.

    Individual failures are collected rather than raised, so one bad file does
    not block the rest; only a total failure raises.
    """
    try:
        videos = list_hf_videos(repo_id, repo_type)
    except Exception as exc:
        raise RuntimeError(
            f"Could not list {repo_id}: {exc}"
        ) from exc

    if not videos:
        raise RuntimeError(f"No video files found in {repo_id}.")

    added, errors = [], []
    for video in videos:
        try:
            added.append(add_huggingface(
                repo_id, video["filename"], repo_type=repo_type))
        except RuntimeError as exc:
            errors.append(f"{video['filename']}: {exc}")

    if not added:
        raise RuntimeError("No sample footage could be reached. "
                           + " | ".join(errors))
    return added


# ── Google Drive ──────────────────────────────────────────────────────────────

def add_gdrive(link: str) -> dict:
    """Register a public Drive link for streaming, verifying it is usable now."""
    info = gdrive.probe(link)

    streamable, reason = gdrive.check_streamable(info["file_id"])
    if not streamable:
        raise RuntimeError(reason)

    return _register({
        "id": f"gdrive:{info['file_id']}",
        "kind": "gdrive",
        "name": info["filename"],
        "url": gdrive.direct_url(info["file_id"]),
        "size_bytes": info["size_bytes"],
        "detail": "Google Drive",
    })


# ── Shared helpers ────────────────────────────────────────────────────────────

def is_remote(target) -> bool:
    return str(target).startswith(("http://", "https://"))


def display_name(target) -> str:
    """Readable label — a streaming URL has no useful basename."""
    if not target:
        return "—"
    if is_remote(target):
        for src in _load():
            if src.get("url") == target:
                return src.get("name", "streamed video")
        return "streamed video"
    return os.path.basename(str(target))


def available(target) -> bool:
    """Local sources must exist; remote ones were validated at registration."""
    if not target:
        return False
    return True if is_remote(target) else os.path.exists(target)


def recheck(target) -> tuple[bool, str]:
    """Confirm a remote source is still servable right now.

    Drive in particular can pass registration and later refuse under its daily
    quota, so this is worth calling immediately before a long analysis.
    """
    if not is_remote(target):
        return (True, "") if os.path.exists(target) else (False, "File not found on disk.")

    record = next((s for s in _load() if s.get("url") == target), None)
    if record and record.get("kind") == "gdrive":
        file_id = record["id"].split(":", 1)[1]
        return gdrive.check_streamable(file_id)

    import requests
    try:
        with requests.get(target, headers={"Range": "bytes=0-1023"}, stream=True,
                          timeout=60, allow_redirects=True) as resp:
            if resp.status_code in (200, 206):
                return True, ""
            return False, f"Host returned HTTP {resp.status_code}."
    except requests.RequestException as exc:
        return False, f"Could not reach the host: {exc}"
