#!/usr/bin/env python3
"""Capture signed bare-metal CPU and storage measurement evidence (gcp-capture-measurements.py's
workflow with ``provider=bare-metal``)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_capture_module():
    path = Path(__file__).with_name("gcp-capture-measurements.py")
    spec = importlib.util.spec_from_file_location("_tee_capture_measurements", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load shared capture implementation {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    raise SystemExit(_load_capture_module().main(sys.argv, provider="bare-metal"))
