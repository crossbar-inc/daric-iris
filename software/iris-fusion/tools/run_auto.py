"""Development runner for the Auto pipeline. Usage: uv run python tools/run_auto.py <movie> <out_dir> [budget]"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from iris_core.evidence import portable_path, source_state  # noqa: E402
from iris_core.orchestrator import run_auto  # noqa: E402

t0 = time.time()


def progress(stage, done=None, total=None):
    print(f"[{time.time() - t0:7.1f}s] {stage} {'' if done is None else done}/{'' if total is None else total}", flush=True)


budget = sys.argv[3] if len(sys.argv) > 3 else "standard"
res = run_auto(sys.argv[1], sys.argv[2], {"budget": budget}, progress=progress, debug_dir=sys.argv[4] if len(sys.argv) > 4 else None)
print(json.dumps({"path": portable_path(res.path, {"<output>": sys.argv[2]}), "source_state": source_state(),
                  "status": res.status, "timings": res.timings,
                  "summary": {k: v for k, v in res.summary.items() if k not in ("input_sha256",)}}, indent=1, default=str))
if res.verification:
    print("verification:", res.verification["status"], {k: v for k, v in res.verification["counts"].items()})
