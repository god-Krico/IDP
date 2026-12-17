"""Upload a video to a public Hugging Face repo and print its streaming URL.

Why Hugging Face rather than Google Drive: Drive enforces a daily download cap
per publicly shared file. Timelapse footage is enormous for its runtime (the
camera cannot exploit temporal redundancy, so a 7-minute clip runs to several
GB), which exhausts that cap almost immediately and takes the file offline for
everyone for ~24 hours. Hugging Face serves from a CDN with no anonymous
download quota and supports HTTP byte ranges, so the dashboard can stream the
whole file without downloading it.

Usage:
    python upload_video.py TLC1.MP4 --repo your-org/casting-yard-videos

    # private repos can be uploaded to, but cannot be *streamed* anonymously
    python upload_video.py TLC1.MP4 --repo your-org/videos --private

The token is read from --token, then $HF_TOKEN, then .streamlit/secrets.toml.
"""

import argparse
import os
import sys


def _read_token(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    for var in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    # Fall back to the same secrets file the dashboard uses for model weights.
    secrets = os.path.join(".streamlit", "secrets.toml")
    if os.path.exists(secrets):
        try:
            import tomllib
            with open(secrets, "rb") as f:
                return tomllib.load(f).get("models", {}).get("HF_TOKEN")
        except Exception:
            return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload a video to Hugging Face and print its streaming URL.",
    )
    parser.add_argument("video", help="Path to the local video file")
    parser.add_argument("--repo", required=True, help="Target repo, e.g. org/name")
    parser.add_argument("--repo-type", default="dataset",
                        choices=["dataset", "model"],
                        help="Datasets are the usual home for media (default: dataset)")
    parser.add_argument("--path-in-repo", default=None,
                        help="Destination filename inside the repo "
                             "(default: the video's basename)")
    parser.add_argument("--token", default=None, help="HF write token")
    parser.add_argument("--private", action="store_true",
                        help="Create the repo private. Note: private repos "
                             "cannot be streamed anonymously.")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"error: no such file: {args.video}", file=sys.stderr)
        return 1

    token = _read_token(args.token)
    if not token:
        print(
            "error: no Hugging Face token found. Pass --token, set $HF_TOKEN, "
            "or add [models] HF_TOKEN to .streamlit/secrets.toml.",
            file=sys.stderr,
        )
        return 1

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("error: pip install huggingface_hub", file=sys.stderr)
        return 1

    dest = args.path_in_repo or os.path.basename(args.video)
    size_gb = os.path.getsize(args.video) / 1e9

    api = HfApi(token=token)
    print(f"Creating {args.repo_type} repo {args.repo} (if it does not exist)…")
    api.create_repo(repo_id=args.repo, repo_type=args.repo_type,
                    private=args.private, exist_ok=True)

    print(f"Uploading {args.video} ({size_gb:.2f} GB) → {dest}")
    print("Large files go through LFS; this takes a while and resumes on retry.")
    api.upload_file(
        path_or_fileobj=args.video,
        path_in_repo=dest,
        repo_id=args.repo,
        repo_type=args.repo_type,
    )

    import video_sources
    url = video_sources.hf_url(args.repo, dest, repo_type=args.repo_type)

    print("\nDone.")
    if args.private:
        print(
            "\nThis repo is PRIVATE, so the dashboard cannot stream it "
            "anonymously. Make it public to enable streaming."
        )
    else:
        print("\nStreaming URL:")
        print(f"  {url}")
        print("\nIn the dashboard sidebar → Add video from Google Drive → "
              "Host: Hugging Face, then enter:")
        print(f"  Repo id          {args.repo}")
        print(f"  File path        {dest}")
        print(f"  Repo type        {args.repo_type}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
