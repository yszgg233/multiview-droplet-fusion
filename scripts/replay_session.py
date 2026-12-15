# -*- coding: utf-8 -*-
"""replay_session.py — 会话回放/导出（P2.1）。

用法:
    python scripts/replay_session.py data/raw/<session_id> [--max-frames 100]
        [--video outputs/videos/<name>.avi] [--fps 15]

- 校验会话文件并输出每路帧数/时间范围；
- --video: 双路上下拼接导出 AVI（MJPG，离线回放用，不是原始数据）；
- 配不上的拍以下半幅灰字标注"该路无帧"，不拿旧帧顶替。
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from mvf.replay import load_session, read_raw_frame, sync_pairs  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="会话回放/视频导出")
    ap.add_argument("session_dir")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--fps", type=float, default=15.0)
    args = ap.parse_args(argv)

    session = load_session(args.session_dir)
    print(f"会话 {session.meta.session_id}: "
          + ", ".join(f"{c}×{len(session.frames_of(c))}"
                      for c in session.camera_ids))
    for c in session.camera_ids:
        fr = session.frames_of(c)
        print(f"  {c}: 帧 {fr[0].frame_index}–{fr[-1].frame_index}, "
              f"时间 [{fr[0].timestamp_ns}, {fr[-1].timestamp_ns}]")

    if not args.video:
        return

    out_path = PROJECT_ROOT / args.video
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    n_written = 0
    for anchor, apkt, group in sync_pairs(session, tol_ms=50.0):
        if args.max_frames and n_written >= args.max_frames:
            break
        tiles = []
        for c in session.camera_ids:
            pkt = group.get(c)
            if pkt is None:
                tile = np.full((480, 640, 3), 60, dtype=np.uint8)
                cv2.putText(tile, f"{c}: NO FRAME THIS TICK",
                            (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (200, 200, 200), 2)
            else:
                tile = read_raw_frame(pkt, session.session_dir)
                h, w = tile.shape[:2]
                scale = min(640 / w, 480 / h)
                tile = cv2.resize(tile, (int(w * scale), int(h * scale)))
                canvas = np.full((480, 640, 3), 30, dtype=np.uint8)
                canvas[:tile.shape[0], :tile.shape[1]] = tile
                cv2.putText(canvas, f"{c} f{pkt.frame_index}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)
                tile = canvas
            tiles.append(tile)
        frame = np.vstack(tiles)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out_path),
                                     cv2.VideoWriter_fourcc(*"MJPG"),
                                     args.fps, (w, h))
        writer.write(frame)
        n_written += 1
    if writer is not None:
        writer.release()
    print(f"视频已导出: {out_path}（{n_written} 拍）")


if __name__ == "__main__":
    main()
