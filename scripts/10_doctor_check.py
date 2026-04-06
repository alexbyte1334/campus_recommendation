#!/usr/bin/env python3
"""
答辩前一键体检脚本（本地可运行，不依赖网络）。

检查项：
1) 关键文件是否存在（deploy artifacts / samples / 指标）
2) 核心脚本是否可执行（08_test_inference）
3) Flask API 是否可响应（health / metrics / predict）
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ok(msg: str) -> None:
    print(f"[OK] {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")


def require_file(path: Path) -> bool:
    if path.is_file():
        ok(f"found {path.relative_to(ROOT)}")
        return True
    fail(f"missing {path.relative_to(ROOT)}")
    return False


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    out = (p.stdout or "") + (p.stderr or "")
    return p.returncode, out.strip()


def main() -> None:
    print("=== Doctor Check ===")
    good = True

    files = [
        ROOT / "README.md",
        ROOT / "requirements.txt",
        ROOT / "deploy" / "artifacts" / "final_twotower_cl.pt",
        ROOT / "deploy" / "artifacts" / "final_preprocess.pkl",
        ROOT / "deploy" / "artifacts" / "item_embeddings.npy",
        ROOT / "deploy" / "artifacts" / "feature_schema.json",
        ROOT / "deploy" / "artifacts" / "category_mapping.json",
        ROOT / "deploy" / "artifacts" / "model_meta.json",
        ROOT / "deploy" / "artifacts" / "metrics_summary.json",
        ROOT / "deploy" / "samples" / "sample_users.json",
        ROOT / "output" / "metrics" / "all_models_comparison.json",
    ]
    for f in files:
        good &= require_file(f)

    # 离线推理脚本检查
    code, out = run([sys.executable, "scripts/08_test_inference.py", "--sample-index", "0"])
    if code == 0:
        ok("08_test_inference.py runs")
    else:
        fail("08_test_inference.py failed")
        print(out[-1200:])
        good = False

    # Flask API 本地快速检查
    try:
        sys.path.insert(0, str(ROOT))
        from app import app

        c = app.test_client()
        r1 = c.get("/api/health")
        r2 = c.get("/api/metrics/deploy")
        payload = {
            "age": 23,
            "gender": "Female",
            "year_in_school": "Senior",
            "major": "Computer Science",
            "monthly_income": 617,
            "financial_aid": 265,
            "preferred_payment_method": "Mobile Payment App",
            "total_spend_all": 6665,
            "rigid_spend": 5587,
            "rec_spend": 1078,
            "rigid_ratio": 0.8382595648912228,
            "aid_income_ratio": 0.42949756888168555,
            "k": 3,
        }
        r3 = c.post("/api/predict", json=payload)
        if r1.status_code == 200:
            ok("GET /api/health")
        else:
            fail(f"GET /api/health -> {r1.status_code}")
            good = False
        if r2.status_code == 200:
            ok("GET /api/metrics/deploy")
        else:
            warn(f"GET /api/metrics/deploy -> {r2.status_code}")
        if r3.status_code == 200 and isinstance(r3.json, dict) and r3.json.get("topk"):
            ok("POST /api/predict")
        else:
            fail(f"POST /api/predict -> {r3.status_code}")
            good = False
    except Exception as e:
        fail(f"Flask self-check exception: {e}")
        good = False

    print("\n=== Result ===")
    if good:
        print("PASS: project is ready for demo check.")
        sys.exit(0)
    print("FAIL: please fix the failed items above.")
    sys.exit(1)


if __name__ == "__main__":
    main()

