"""Deploy VoC-Insight v4.4 to a Hugging Face Docker Space without Git LFS headaches.

Usage:
    $env:HF_TOKEN="hf_xxx"
    python webapp/deploy_hf_space.py --repo-id <hf-username>/voc-insight
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

# Avoid Windows hf_xet upload stalls on large .pkl artifacts
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[1]

# Only ship files required to build and run the Docker container on HF Spaces.
ALLOW_PATTERNS = [
    "Dockerfile",
    ".dockerignore",
    "requirements-web.txt",
    "src/*.py",
    "webapp/backend/app/*.py",
    "webapp/frontend/index.html",
    "webapp/frontend/package.json",
    "webapp/frontend/package-lock.json",
    "webapp/frontend/tsconfig.json",
    "webapp/frontend/vite.config.ts",
    "webapp/frontend/public/*",
    "webapp/frontend/src/*",
    "models/tfidf_vectorizer.pkl",
    "models/baseline_absa_5x4.pkl",
    "models/lr_sentiment.pkl",
    "models/model_metadata.json",
    "models/phobert_ml_absa_v4.pkl",
    "models/phobert_ml_absa_v44_accurate.pkl",
    "data/samples_messy/*",
    "data/processed/actionable_insights.csv",
    "reports/figures/*.png",
]

IGNORE_PATTERNS = [
    "**/__pycache__/**",
    "**/*.pyc",
    "webapp/frontend/node_modules/**",
    "webapp/frontend/dist/**",
    "webapp/data/**",
]

SPACE_README = """---
title: VoC-Insight v4.4
emoji: "\U0001F4F1"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# VoC-Insight v4.4

Hệ thống phân tích đánh giá điện thoại tiếng Việt theo khía cạnh (True ABSA 5x4) và phát hiện khiếu nại ngầm (Trường Đại học Sài Gòn).
"""


def collect_runtime_files() -> list[Path]:
    matched: set[Path] = set()
    for pat in ALLOW_PATTERNS:
        for p in REPO_ROOT.glob(pat):
            if p.is_file() and "__pycache__" not in p.parts:
                matched.add(p)
    return sorted(matched)


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload VoC-Insight v4.4 to a Hugging Face Docker Space.")
    parser.add_argument("--repo-id", required=True, help="Target Space ID, e.g. MaGiaVy/voc-insight")
    parser.add_argument("--dry-run", action="store_true", help="List files that would be uploaded and exit.")
    args = parser.parse_args()

    files = collect_runtime_files()
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    print(f"Found {len(files)} runtime files ({total_mb:.2f} MB total).")
    if args.dry_run:
        for p in files:
            print(f"  {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
        return

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("Thieu bien moi truong HF_TOKEN. Chay: $env:HF_TOKEN='hf_...'")

    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        space_sdk="docker",
        exist_ok=True,
    )

    # Write Space-only README.md (with YAML frontmatter) without touching GitHub README.md
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".md", delete=False) as tmp:
        tmp.write(SPACE_README)
        tmp_readme = Path(tmp.name)

    try:
        api.upload_file(
            path_or_fileobj=str(tmp_readme),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="space",
            commit_message="Configure Hugging Face Docker Space metadata",
        )
        api.upload_folder(
            folder_path=str(REPO_ROOT),
            repo_id=args.repo_id,
            repo_type="space",
            allow_patterns=ALLOW_PATTERNS,
            ignore_patterns=IGNORE_PATTERNS,
            commit_message="Deploy VoC-Insight v4.4 web app",
        )
    finally:
        tmp_readme.unlink(missing_ok=True)

    space_url = f"https://huggingface.co/spaces/{args.repo_id}"
    print(f"Upload xong! Theo doi qua trinh build Docker tai: {space_url}")


if __name__ == "__main__":
    main()
