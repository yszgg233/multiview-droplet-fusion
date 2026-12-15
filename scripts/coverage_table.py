# -*- coding: utf-8 -*-
"""coverage_table.py — 条件覆盖表（Step 3 产出的"区域×遮挡×可用视角"工具化）。

用法:
    python scripts/coverage_table.py data/processed/<session_id>/annotations.jsonl

按标注（camera_id="*" 的会话级判断）统计每个 (region, occlusion, motion)
槽位的帧数与可用视角分布，输出 Markdown 表。空槽位显式列出 0——
缺口一目了然，不做全组合的假覆盖。
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mvf.schema import parse_slot  # noqa: E402

REGIONS = ("open", "closed")
OCCLUSIONS = ("none", "top_partial", "top_full_aux_ok", "side_blocked",
              "all_blocked")
MOTIONS = ("static", "moving")


def main(argv=None):
    ap = argparse.ArgumentParser(description="条件覆盖表")
    ap.add_argument("annotations")
    args = ap.parse_args(argv)

    slot_count = Counter()
    slot_cams = defaultdict(Counter)
    with open(args.annotations, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            a = json.loads(line)
            if a.get("camera_id") != "*":
                continue
            if a.get("target_key") is not None:
                continue          # 逐目标标注不进覆盖表（会翻倍计数）
            region = a.get("region") or "unknown"
            occ = a.get("occlusion") or "unknown"
            motion = a.get("motion") or "unknown"
            slot_count[(region, occ, motion)] += 1
            vis = sorted(a.get("visible_cameras") or [])
            slot_cams[(region, occ, motion)]["+".join(vis) if vis
                                                  else "无（全遮挡）"] += 1

    print("| 区域 | 遮挡 | 运动 | 帧数 | 可用视角分布 |")
    print("|---|---|---|---|---|")
    for region in REGIONS:
        for occ in OCCLUSIONS:
            for motion in MOTIONS:
                n = slot_count.get((region, occ, motion), 0)
                cams = (", ".join(f"{k}×{v}" for k, v in
                                  slot_cams[(region, occ, motion)].most_common())
                        if n else "—")
                print(f"| {region} | {occ} | {motion} | {n} | {cams} |")
    other = {k: v for k, v in slot_count.items()
             if k not in {(r, o, m) for r in REGIONS
                          for o in OCCLUSIONS for m in MOTIONS}}
    for (region, occ, motion), n in sorted(other.items()):
        print(f"| {region} | {occ} | {motion} | {n} | (非正式槽位) |")


if __name__ == "__main__":
    main()
