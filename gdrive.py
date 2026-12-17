"""Resolve, stream and (optionally) download videos from public Drive links.

Yard footage runs to several GB, so the default is to **stream**: Drive serves
these files over HTTP with byte-range support, and the Brinno camera writes the
MP4 `moov` atom at the front of the file, so FFmpeg can open the URL directly
and decode without ever holding the whole video on disk. `cv2.VideoCapture`
accepts the URL in place of a path, so the processors need no changes.

Downloading is still offered as an explicit choice — it makes repeat runs and
random seeks faster, at the cost of the disk space and the initial wait.

The dashboard lets an operator paste any public Drive URL instead of relying on
the hardcoded IDs in model_loader.py. Accepted forms:

    https://drive.google.com/file/d/<ID>/view?usp=sharing
    https://drive.google.com/open?id=<ID>
    https://drive.google.com/uc?id=<ID>&export=download
    https://drive.usercontent.google.com/download?id=<ID>
    <ID>                                   (bare 25-45 char file id)

Downloads go through the usercontent endpoint, which serves the bytes directly
instead of the "can't scan for viruses" interstitial that the /uc endpoint
returns for large files.
"""

import os
import re
import requests

VIDEO_DIR = "video"

# A long analysis holds one HTTP connection open for a long time. Ask FFmpeg to
# reconnect rather than abort if the host drops or throttles the stream. OpenCV
# reads this env var when it opens a capture, so it must be set on import.
# Only options verified against this FFmpeg build are listed.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "reconnect;1|reconnect_streamed;1|reconnect_delay_max;10",
)

# A public casting-yard clip anyone can paste in to see the pipeline run.
SAMPLE_VIDEO_LINK = (
    "https://drive.google.com/file/d/1TkrxFC1u7BtiuhyclQZMJo2_ESRhbFK1/view?usp=sharing"
)

# Drive file ids are base64url-ish and typically 25-45 chars.
_ID_RE = re.compile(r"[A-Za-z0-9_-]{25,64}")

_URL_PATTERNS = [
    re.compile(r"/file/d/([A-Za-z0-9_-]{10,64})"),
    re.compile(r"/folders/([A-Za-z0-9_-]{10,64})"),
    re.compile(r"[?&]id=([A-Za-z0-9_-]{10,64})"),
]


class DriveError(RuntimeError):
    """Raised when a Drive link cannot be resolved or downloaded."""


def extract_file_id(link: str) -> str:
    """Pull the file id out of any supported Drive URL form.

    Raises DriveError if nothing that looks like an id is present.
    """
    link = (link or "").strip()
    if not link:
        raise DriveError("No link provided.")

    if "/folders/" in link:
        raise DriveError(
            "That is a folder link. Share the individual video file instead "
            "(right-click the file → Share → Anyone with the link)."
        )

    for pattern in _URL_PATTERNS:
        match = pattern.search(link)
        if match:
            return match.group(1)

    # Bare id pasted directly
    if "/" not in link and _ID_RE.fullmatch(link):
        return link

    raise DriveError(
        "Could not find a file id in that link. Paste the full share URL, "
        "e.g. https://drive.google.com/file/d/FILE_ID/view?usp=sharing"
    )


def direct_url(file_id: str) -> str:
    """The byte-range-capable endpoint FFmpeg/OpenCV can open directly."""
    return (
        f"https://drive.usercontent.google.com/download"
        f"?id={file_id}&export=download&authuser=0&confirm=t"
    )


def _filename_from_headers(resp, fallback: str) -> str:
    """Recover the original filename from Content-Disposition, if present."""
    disposition = resp.headers.get("content-disposition", "")
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', disposition)
    if not match:
        return fallback
    name = os.path.basename(match.group(1).strip())
    # Keep only safe characters so the name is usable as a path component.
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name or fallback


def check_streamable(file_id: str) -> tuple[bool, str]:
    """Verify FFmpeg will actually be able to open this file right now.

    This is deliberately a *plain GET with no Range header*, because that is
    the first request FFmpeg issues. Drive is inconsistent under quota: it
    keeps serving ranged requests real bytes while answering un-ranged ones
    with a "Quota exceeded" HTML page. Probing with a Range header therefore
    reports a healthy link for a file that streaming cannot open at all.
    """
    url = direct_url(file_id)
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            content_type = resp.headers.get("content-type", "")
            if "text/html" not in content_type:
                return True, ""
            body = next(resp.iter_content(4096), b"").decode("utf-8", "replace")
    except requests.RequestException as exc:
        return False, f"Could not reach Google Drive: {exc}"

    return False, _diagnose_html(body)


def _diagnose_html(body: str) -> str:
    """Turn Drive's HTML interstitial into a message that says what to do."""
    if "quota" in body.lower():
        return (
            "Google Drive is refusing this file with “Quota exceeded”. "
            "Drive caps how much a publicly shared file can be downloaded per "
            "day, and large files burn through that cap quickly. It usually "
            "resets within 24 hours. For a demo that has to stay up, host the "
            "video somewhere without an anonymous download quota, or use a "
            "much shorter clip."
        )
    return (
        "Drive returned a web page instead of video data — the file is "
        "probably not shared publicly. Set sharing to 'Anyone with the link'."
    )


def probe(link: str) -> dict:
    """Check a link without downloading the whole file.

    Returns {"file_id", "filename", "size_bytes"}. size_bytes is 0 when Drive
    does not report a length. Raises DriveError if the file is not public.
    """
    file_id = extract_file_id(link)
    url = (
        f"https://drive.usercontent.google.com/download"
        f"?id={file_id}&export=download&authuser=0&confirm=t"
    )
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            if "text/html" in content_type:
                body = next(resp.iter_content(4096), b"").decode("utf-8", "replace")
                raise DriveError(_diagnose_html(body))
            return {
                "file_id": file_id,
                "filename": _filename_from_headers(resp, f"{file_id}.mp4"),
                "size_bytes": int(resp.headers.get("content-length") or 0),
            }
    except requests.RequestException as exc:
        raise DriveError(f"Could not reach Google Drive: {exc}") from exc


def download(link: str, dest_dir: str = VIDEO_DIR, progress_callback=None) -> str:
    """Download a public Drive video into dest_dir. Returns the local path.

    progress_callback, if given, is called as callback(bytes_done, bytes_total)
    where bytes_total may be 0 when Drive does not report a length.

    A file that already exists locally is reused rather than re-downloaded.
    """
    info = probe(link)
    file_id, filename = info["file_id"], info["filename"]

    if not os.path.splitext(filename)[1]:
        filename += ".mp4"
    # Namespace by id so two videos sharing a name do not collide.
    local_name = f"{os.path.splitext(filename)[0]}_{file_id[:8]}{os.path.splitext(filename)[1]}"

    os.makedirs(dest_dir, exist_ok=True)
    local_path = os.path.join(dest_dir, local_name)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 1024 * 1024:
        return local_path

    url = (
        f"https://drive.usercontent.google.com/download"
        f"?id={file_id}&export=download&authuser=0&confirm=t"
    )
    partial_path = local_path + ".part"
    total = info["size_bytes"]
    done = 0
    try:
        with requests.get(url, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(partial_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    done += len(chunk)
                    if progress_callback:
                        progress_callback(done, total)
    except requests.RequestException as exc:
        if os.path.exists(partial_path):
            os.remove(partial_path)
        raise DriveError(f"Download failed: {exc}") from exc

    # A tiny result is almost always Drive's HTML error page, not a video.
    if os.path.getsize(partial_path) < 1024 * 1024:
        os.remove(partial_path)
        raise DriveError(
            "The downloaded file is under 1 MB, which means Drive served an "
            "error page rather than the video. Confirm the file is shared as "
            "'Anyone with the link'."
        )

    os.replace(partial_path, local_path)
    return local_path
