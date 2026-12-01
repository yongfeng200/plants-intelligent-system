# -*- coding: utf-8 -*-
"""验证：两张失败样本 + 正常葡萄叶片在最终判定下各自的结果。

运行：
    D:\\WorkSpace\\MiniConda\\envs\\myenv\\python.exe tests\\verify_grape_ood.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "py"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import ood_detection as ood  # noqa: E402
import model_registry as mr  # noqa: E402

UPLOAD = ROOT / "uploads/grape/2026-11-30"
TARGET = "grape_disease"
SUFFIXES = {".jpg", ".jpeg", ".png"}


def classify(path: Path):
    return mr.run_classification(TARGET, Image.open(path))


def main() -> int:
    profile = ood.load_profile(TARGET)
    print(f"档案版本 v{profile.version} · maha_reject={profile.maha_reject:.2f}")
    print("先验边界: " + ", ".join(
        f"{k}[{lo:.2f},{hi:.2f}]" for k, lo, hi in
        zip(ood.IMAGE_STAT_KEYS, profile.stat_lo, profile.stat_hi)))

    print(f"\n{'样本':<22}{'状态':<10}{'预测':<12}{'越界项'}")
    cases = [
        ("芒果果实(失败样本)", UPLOAD / "e6868d650a7c4e9f81f58c60222d86b6.jpg"),
        ("动漫插画(失败样本)", UPLOAD / "59d6f84354164d2f8b029f9676ca70ab.jpg"),
    ]
    grape_files = sorted(f for f in (ROOT / "Grape Disease Dataset/test").rglob("*")
                         if f.suffix.lower() in SUFFIXES)
    for cls in sorted(p for p in (ROOT / "Grape Disease Dataset/test").iterdir() if p.is_dir()):
        found = sorted(f for f in cls.rglob("*") if f.suffix.lower() in SUFFIXES)
        if found:
            cases.append((f"葡萄叶片:{cls.name}", found[0]))

    for name, path in cases:
        r = classify(path)
        o = r["ood"]
        stats = ood.image_stats_from_path(path)
        hits = []
        if stats is not None:
            hits = [ood.IMAGE_STAT_KEYS[i] for i in range(len(stats))
                    if stats[i] < profile.stat_lo[i] or stats[i] > profile.stat_hi[i]]
        print(f"{name[:20]:<22}{o['status']:<10}{o.get('predict') or r['predict_cn']:<12}"
              f"{len(hits)} {hits}")

    # 正常葡萄叶片批量误拒率
    sample = grape_files[::6]
    rejected = 0
    for p in sample:
        if classify(p)["ood"]["status"] == ood.STATUS_REJECTED:
            rejected += 1
    print(f"\n葡萄叶片抽样 {len(sample)} 张，误拒 {rejected} 张（{rejected / len(sample):.2%}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
