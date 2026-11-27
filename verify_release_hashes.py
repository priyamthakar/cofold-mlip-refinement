"""Verify all frozen Protocol v6 and post-audit V4 SHA-256 digests in this release."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJ = ROOT / "projects" / "01_cofold_mlip_refinement"
JM = PROJ / "work" / "jcim_manuscript"

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

checked = 0
failed = []

def check(path: Path, expected: str, label: str):
    global checked
    checked += 1
    if not path.is_file():
        failed.append(f"MISSING: {label} ({path})")
        return
    actual = sha256(path)
    if actual != expected:
        failed.append(f"MISMATCH: {label} expected={expected[:12]} actual={actual[:12]}")

# 1. Frozen Protocol v6 gate config & 7 frozen sources
cfg = json.loads((PROJ / "work" / "dev_310" / "frozen_gate_config.json").read_text(encoding="utf-8"))
clean = {k: v for k, v in cfg.items() if k != "config_sha256"}
payload_sha = hashlib.sha256(json.dumps(clean, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
checked += 1
if payload_sha != cfg["config_sha256"]:
    failed.append("MISMATCH: frozen_gate_config.json payload_sha256")
check(ROOT / "analysis" / "pose_study" / "split.csv", cfg["split_sha256"], "split.csv")
check(PROJ / "work" / "dev_310" / "scored_results.csv", cfg["dev_scored_sha256"], "dev_310/scored_results.csv")
check(PROJ / "work" / "dev_310" / "untouched_parity.csv", cfg["dev_parity_sha256"], "dev_310/untouched_parity.csv")
for fn, h in cfg["source_sha256"].items():
    check(PROJ / "src" / fn, h, f"frozen src/{fn}")

# 2. V4 post_audit_manifest.json
man = json.loads((JM / "post_audit_manifest.json").read_text(encoding="utf-8"))
for fn, h in man["post_audit_scripts_sha256"].items():
    check(PROJ / "src" / fn, h, f"post-audit src/{fn}")
for rel_p, h in man.get("source_inputs_sha256", {}).items():
    check(PROJ / rel_p, h, f"source_input {rel_p}")
for rel_p, h in man["refinement_logs_sha256"].items():
    check(PROJ / rel_p, h, f"log {rel_p}")
for fn, h in man["output_artifacts_sha256"].items():
    check(JM / fn, h, f"output {fn}")
for rel_p, h in man["figure_artifacts_sha256"].items():
    check(JM / rel_p, h, f"figure {rel_p}")
for rel_p, h in man["top_level_docs_sha256"].items():
    if rel_p == "README.md":
        continue  # Root README.md in standalone release replaces multi-project workspace README.md
    check(ROOT / rel_p, h, f"doc {rel_p}")

# 3. Indexed trees (428 CPU SDFs, 1,702 raw OST JSONs, 1,836 per-copy OST JSONs)
for idx_name, base_dir in [
    ("cpu_baseline_artifacts_sha256.json", PROJ),
    ("raw_ost_json_sha256.json", PROJ),
    ("per_copy_ost_json_sha256.json", JM),
]:
    idx = json.loads((JM / idx_name).read_text(encoding="utf-8"))
    for rel_p, h in idx["sha256"].items():
        check(base_dir / rel_p, h, f"{idx_name}:{rel_p}")

print(f"Verified {checked} SHA-256 digests | Failures: {len(failed)}")
for err in failed[:20]:
    print("  ", err)
sys.exit(1 if failed else 0)
