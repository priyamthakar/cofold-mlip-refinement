"""Verify every prerequisite for the dev_310 GPU phase (Protocol v6 — D1+D2).

Supports BOTH:
  - Local pre-provision mode (default): runs BEFORE `provision_gpu_vm()` so a failed
    gate spends 0.00 CUs. Verifies the bundle tarball + poses tarball SHA-256 sidecars,
    locked split integrity, 620-pose manifest, recorded D2 pocket policy, and chemistry
    preflight (0 radicals, 0 pipeline/chemistry bugs).
  - On-VM mode (`--vm-mode`): runs inside the extracted Colab tree where the outer
    tarballs live in `/content/` rather than `colab_bundle/`. Verifies every file listed
    in `colab_bundle/bundle_manifest.json` against its recorded SHA-256, verifies
    `openff_checked=True`, verifies 0 radicals / 0 non-OpenFF bugs, and verifies that
    all 310 ground-truth receptor/ligand pairs are staged locally with zero Zenodo downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from extract_runs_n_poses import (
    CLEAN_POCKET_CLASSES,
    DEFAULT_POCKET_POLICY,
    PROJ_DIR,
    REPO_ROOT,
    SPECIAL_POCKET_CLASSES,
    VALID_POCKET_POLICIES,
    load_manifest,
    locked_split,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(
    pocket_policy: str = DEFAULT_POCKET_POLICY,
    require_openff: bool = True,
    vm_mode: bool = False,
    bundle_path: Path | None = None,
    poses_tar_path: Path | None = None,
    max_openff_coverage_fails: int = 25,
    require_staged_inputs: bool = True,
) -> dict:
    if pocket_policy not in VALID_POCKET_POLICIES:
        raise RuntimeError(
            f"Invalid --pocket-policy '{pocket_policy}'. Must be one of {VALID_POCKET_POLICIES}."
        )

    split, lock = locked_split()
    manifest = load_manifest("dev_310", top_only=True, unlock_test=False)
    if len(manifest) != 620 or manifest["target"].nunique() != 310:
        raise RuntimeError(
            f"Expected 620 pose rows across 310 development targets, got "
            f"{len(manifest)} rows across {manifest['target'].nunique()} targets"
        )
    if set(manifest["target"]) & set(split.loc[split["split"].eq("test"), "target"]):
        raise RuntimeError("The dev manifest contains a locked test target")

    work_dir = PROJ_DIR / "work" / "dev_310"
    summary_path = work_dir / "preflight_chemistry_summary.json"
    report_path = work_dir / "preflight_chemistry_report.csv"
    if not summary_path.is_file() or not report_path.is_file():
        raise RuntimeError(f"Missing chemistry preflight outputs in {work_dir}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("n_total") != 620:
        raise RuntimeError(f"Expected 620 preflight rows, got {summary.get('n_total')}")
    if int(summary.get("total_radicals_detected", 0)) != 0:
        raise RuntimeError(f"Radical electrons detected in chemistry preflight: {summary}")
    if require_openff and not summary.get("openff_checked", False):
        raise RuntimeError("Chemistry preflight did not run with OpenFF installed")

    report = pd.read_csv(report_path)
    failed_rows = report.loc[report["status"].ne("ok")]
    openff_only_fails = failed_rows.loc[
        failed_rows["failure_reason"].astype(str).str.contains("openff", case=False, na=False)
    ]
    hard_fails = failed_rows.loc[~failed_rows.index.isin(openff_only_fails.index)]
    if len(hard_fails) > 0:
        sample_reasons = hard_fails["failure_reason"].value_counts().head(5).to_dict()
        raise RuntimeError(f"Hard chemistry/extraction failures in preflight ({len(hard_fails)}): {sample_reasons}")
    if len(openff_only_fails) > max_openff_coverage_fails:
        raise RuntimeError(
            f"OpenFF parse failures ({len(openff_only_fails)}) exceed cap ({max_openff_coverage_fails})"
        )

    clean_rows = report.loc[report["pocket_class"].isin(CLEAN_POCKET_CLASSES)]
    special_rows = report.loc[report["pocket_class"].isin(SPECIAL_POCKET_CLASSES)]

    # Verify zero-Zenodo local ground-truth staging
    gt_dir = work_dir / "ground_truth"
    if require_staged_inputs:
        req_pairs = list(manifest[["target", "ligand_instance_chain"]].drop_duplicates().itertuples(index=False, name=None))
        missing_gt = [
            f"{t}/{lc}"
            for t, lc in req_pairs
            if not ((gt_dir / t / "receptor.cif").is_file() and (gt_dir / t / "ligand_files" / f"{lc}.sdf").is_file())
        ]
        if missing_gt:
            raise RuntimeError(
                f"Missing {len(missing_gt)} staged dev_310 ground-truth pairs (first 3: {missing_gt[:3]}). "
                "Stage locally before launching GPU so zero Zenodo downloads happen on G4."
            )

    bundle_dir = PROJ_DIR / "colab_bundle"
    artifact_check: dict[str, object] = {}
    if vm_mode:
        manifest_path = bundle_dir / "bundle_manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"Missing bundle_manifest.json in VM tree: {manifest_path}")
        bm = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = []
        for entry in bm.get("files", []):
            p = REPO_ROOT / entry["path"]
            if not p.is_file() or sha256_file(p) != entry["sha256"]:
                mismatches.append(entry["path"])
        if mismatches:
            raise RuntimeError(f"VM bundle_manifest.json integrity mismatches ({len(mismatches)}): {mismatches[:5]}")
        artifact_check = {
            "mode": "vm_bundle_manifest",
            "protocol_version": bm.get("protocol_version"),
            "manifest_files_verified": len(bm.get("files", [])),
        }
    else:
        bundle = bundle_path or (bundle_dir / "p1_dev310_bundle.tar.gz")
        bundle_sha_path = bundle.with_name(bundle.name + ".sha256")
        poses = poses_tar_path or (bundle_dir / "dev310_poses.tar.gz")
        poses_sha_path = poses.with_name(poses.name + ".sha256")
        for artifact, digest_path in ((bundle, bundle_sha_path), (poses, poses_sha_path)):
            if not artifact.is_file() or not digest_path.is_file():
                raise RuntimeError(f"Missing verified bundle artifact: {artifact}")
            expected = digest_path.read_text(encoding="utf-8").split()[0]
            observed = sha256_file(artifact)
            if observed != expected:
                raise RuntimeError(f"SHA-256 mismatch for {artifact}: {observed} != {expected}")
        artifact_check = {
            "mode": "local_tarballs",
            "bundle": bundle.name,
            "bundle_sha256": sha256_file(bundle),
            "poses_sha256": sha256_file(poses),
        }

    return {
        "phase": "dev_310",
        "protocol_version": 6,
        "pocket_policy": pocket_policy,
        "primary_endpoint": "joint_acc_pb",
        "split_sha256": lock["split_sha256"],
        "manifest_rows": len(manifest),
        "manifest_targets": int(manifest["target"].nunique()),
        "preflight_total": int(summary["n_total"]),
        "preflight_ok": int(summary["n_ok"]),
        "preflight_hard_fail": int(len(hard_fails)),
        "preflight_openff_coverage_fail": int(len(openff_only_fails)),
        "openff_checked": bool(summary.get("openff_checked", False)),
        "clean_pocket_rows": int(len(clean_rows)),
        "special_pocket_rows": int(len(special_rows)),
        "special_pocket_counts": {str(k): int(v) for k, v in special_rows["pocket_class"].value_counts().items()},
        "artifact_check": artifact_check,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pocket-policy",
        choices=list(VALID_POCKET_POLICIES),
        default=DEFAULT_POCKET_POLICY,
        help="Explicit pre-specified D2 policy for metal/organic-cofactor pockets.",
    )
    parser.add_argument("--vm-mode", action="store_true", help="Verify extracted bundle_manifest.json on Colab VM")
    parser.add_argument("--bundle", type=Path, default=None, help="Path to local bundle tarball")
    parser.add_argument("--poses-tar", type=Path, default=None, help="Path to local poses tarball")
    parser.add_argument("--no-require-openff", action="store_true")
    parser.add_argument("--no-require-staged-inputs", action="store_true")
    parser.add_argument("--max-openff-coverage-fails", type=int, default=25)
    args = parser.parse_args()
    result = verify(
        pocket_policy=args.pocket_policy,
        require_openff=not args.no_require_openff,
        vm_mode=args.vm_mode,
        bundle_path=args.bundle,
        poses_tar_path=args.poses_tar,
        max_openff_coverage_fails=args.max_openff_coverage_fails,
        require_staged_inputs=not args.no_require_staged_inputs,
    )
    print(json.dumps(result, indent=2))
    print("DEV_310_READINESS=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
