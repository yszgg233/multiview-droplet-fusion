# -*- coding: utf-8 -*-
"""analyze_offsets.py — 会话时间质量报告（Step 4 通过标准的量化）。

用法:
    python scripts/analyze_offsets.py data/raw/<session_id> [--max-dt-ms 200]

输出: 每路帧间隔统计 + 双路最近邻偏移估计（JSON 到 stdout，--out 可存文件）。
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mvf.replay import load_session  # noqa: E402
from mvf.timecheck import session_time_report  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="双路时间偏移/抖动/丢帧分析")
    ap.add_argument("session_dir")
    ap.add_argument("--max-dt-ms", type=float, default=200.0)
    ap.add_argument("--out", default=None, help="结果另存 JSON 路径")
    args = ap.parse_args(argv)

    session = load_session(args.session_dir)
    packets = {c: [p.to_dict() for p in session.frames_of(c)]
               for c in session.camera_ids}
    report = session_time_report(packets, max_dt_ms=args.max_dt_ms)
    report["session_id"] = session.meta.session_id

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"已保存: {args.out}", file=sys.stderr)

    # Step 4 通过标准提示：时间差 < 半帧周期（15fps ≈ 33ms）
    for key, rep in report["pairwise_offset"].items():
        if rep is None:
            print(f"⚠ {key}: 容差内无可配对帧——检查采集是否同时进行",
                  file=sys.stderr)
        else:
            half_frame_ms = 1000.0 / 15.0 / 2
            verdict = "OK" if abs(rep["offset_median_ms"]) < half_frame_ms \
                else "超半帧周期，需评估硬件同步"
            print(f"{key}: 中位偏移 {rep['offset_median_ms']}ms, "
                  f"抖动 σ={rep['jitter_std_ms']}ms → {verdict}",
                  file=sys.stderr)


if __name__ == "__main__":
    main()
