"""Run the three pipelines once on a demo video and save the raw results.

The static demo page (site/demo/) is built from these results by
tools/export_demo.py, so visitors see real pipeline output instantly without
any server doing inference.

Usage (from the repo root, GPU recommended):
    python tools/run_demo_analysis.py <video> progress|productivity|safety
Results are pickled to demo_raw/<analysis>.pkl (git-ignored).
"""

import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RAW_DIR = "demo_raw"


def main():
    video, analysis = sys.argv[1], sys.argv[2]
    os.makedirs(RAW_DIR, exist_ok=True)
    t0 = time.time()
    last = [0.0]
    calls = [0]

    # Keep ~TARGET annotated frames, evenly spread, for the demo clip.
    import cv2
    TARGET = 720
    frames_dir = os.path.join(RAW_DIR, f"{analysis}_frames")
    os.makedirs(frames_dir, exist_ok=True)
    step = {"progress": 1, "productivity": 6, "safety": 5}.get(analysis, 1)

    def progress_cb(info):
        calls[0] += 1
        total = max(int(info.get("total_frames") or 1), 1)
        every = max(1, total // step // TARGET)
        frame = info.get("annotated_frame")
        if frame is not None and calls[0] % every == 0:
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (1280, int(h * 1280 / w)))
            cv2.imwrite(os.path.join(frames_dir, f"{calls[0]:06d}.jpg"), small,
                        [cv2.IMWRITE_JPEG_QUALITY, 82])
        if time.time() - last[0] > 30:
            last[0] = time.time()
            print(f"  {analysis}: frame {info.get('frame_idx')}/{total}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    if analysis == "progress":
        from video_processor import process_video
        result = process_video(video, frame_callback=progress_cb)
    elif analysis == "productivity":
        from productivity_processor import process_productivity
        result = process_productivity(video, boundary_points=None, frame_skip=6,
                                      timelapse_interval=5, frame_callback=progress_cb)
    elif analysis == "safety":
        from safety_processor import process_safety
        result = process_safety(video, frame_skip=5, frame_callback=progress_cb)
    else:
        raise SystemExit(f"unknown analysis {analysis!r}")

    with open(os.path.join(RAW_DIR, f"{analysis}.pkl"), "wb") as f:
        pickle.dump({"video": os.path.basename(video), "result": result,
                     "seconds": time.time() - t0}, f)
    print(f"{analysis}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
