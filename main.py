"""Vercel Python Serverless (Fluid Compute) ASGI entrypoint for VisionLens V1."""

from __future__ import annotations

import os

# Route all runtime caches strictly to /tmp (Vercel deployment root is read-only)
os.environ.setdefault("TMPDIR", "/tmp")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")

from app.main import app  # noqa: E402, F401
