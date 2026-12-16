from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_local_core_has_no_mvs_dependency():
    offenders = []
    for path in (ROOT / "src" / "mvf").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "MvImport" in text or "mvf.hik_camera" in text:
            offenders.append(path.name)
    assert offenders == []


@pytest.mark.skipif(
    not ((ROOT / "models" / "yolo11n_lm_drop.onnx").is_file()
         and (ROOT / "models" / "manifest.md").is_file()),
    reason="检测模型权重与 manifest.md 不随仓库分发；用户自备 models/yolo11n_lm_drop.onnx"
           " 与 models/manifest.md 后此测试生效",
)
def test_model_hash_matches_local_manifest():
    import hashlib
    import re
    model = ROOT / "models" / "yolo11n_lm_drop.onnx"
    manifest = (ROOT / "models" / "manifest.md").read_text(encoding="utf-8")
    match = re.search(r"sha256：`([0-9a-f]{64})`", manifest)
    assert model.is_file()
    assert match is not None
    assert hashlib.sha256(model.read_bytes()).hexdigest() == match.group(1)
