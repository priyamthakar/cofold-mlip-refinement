"""
Local & On-VM Chemistry Preparation Preflight for Project 1 (Protocol v4).

Validates every pose in the requested phase (`pilot_dev40`, `smoke_dev`, or `dev_310`)
BEFORE spending GPU compute:
  - pH 7.4 ionization via Dimorphite-DL with zero-radical & valence checks
  - Crystal-blind ligand-instance extraction & coordinate transfer (`extract_protein_and_ligand_from_cif`)
  - Explicit-H addition, zero-radical verification, canonical isomeric SMILES roundtrip
  - MMFF94s parameterization check
  - OpenFF Toolkit `Molecule.from_rdkit` check (automatically exercised when `openff.toolkit` is installed)

Reports structured counts by failure reason, formal charge, pocket class, selection mode, and model.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit.Chem import AllChem

from extract_runs_n_poses import PROJ_DIR, load_manifest
from refine_poses import extract_protein_and_ligand_from_cif, load_annotations_map


def run_preflight(
    phase: str = "pilot_dev40",
    poses_tar: Path | None = None,
    require_openff: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        import openff.toolkit  # noqa: F401
        has_openff = True
    except ImportError:
        has_openff = False
        if require_openff:
            raise RuntimeError("openff.toolkit is required for --require-openff preflight")

    manifest = load_manifest(phase, top_only=True, unlock_test=False)
    ann_map = load_annotations_map()
    work_dir = PROJ_DIR / "work" / phase
    pred_root = work_dir / "predictions"

    if poses_tar is None:
        default_tar = PROJ_DIR / "colab_bundle" / "dev310_poses.tar.gz"
        if default_tar.is_file():
            poses_tar = default_tar

    wanted_in_tar: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    def _check_pose(row_dict: dict[str, Any], cif_path: Path) -> dict[str, Any]:
        model = row_dict["model"]
        target = row_dict["target"]
        lc = str(row_dict["ligand_instance_chain"])
        meta = ann_map.get((target, lc))
        if meta is None:
            return {
                **row_dict,
                "status": "fail",
                "failure_reason": "missing_annotation",
                "pocket_class": None,
                "selection_mode": None,
                "ccd_formal_charge": None,
                "ph74_formal_charge": None,
                "n_matching_copies": 0,
                "n_ligand_radicals": None,
                "mmff94s_ok": False,
                "openff_checked": has_openff,
            }
        try:
            prep = extract_protein_and_ligand_from_cif(
                cif_path, lc, meta["smiles"], meta["ccd_code"], check_openff=has_openff
            )
            mmff_ok = AllChem.MMFFGetMoleculeProperties(prep["mol_h"], mmffVariant="MMFF94s") is not None
            return {
                **row_dict,
                "ccd_code": meta["ccd_code"],
                "status": "ok",
                "failure_reason": "none",
                "pocket_class": prep["pocket_class"],
                "selection_mode": prep["selection_mode"],
                "matched_chain": prep["matched_chain"],
                "n_matching_copies": prep["n_matching_copies"],
                "ccd_formal_charge": prep["ccd_formal_charge"],
                "ph74_formal_charge": prep["ph74_formal_charge"],
                "protonation_method": prep["protonation_method"],
                "n_ligand_atoms": prep["n_ligand_atoms"],
                "n_ligand_hs": prep["n_ligand_hs"],
                "n_ligand_radicals": prep["n_ligand_radicals"],
                "has_metal_ion": prep["has_metal_ion"],
                "metal_elements": ",".join(prep["metal_elements"]),
                "mmff94s_ok": mmff_ok,
                "openff_checked": has_openff,
            }
        except Exception as exc:
            return {
                **row_dict,
                "ccd_code": meta["ccd_code"],
                "status": "fail",
                "failure_reason": f"{type(exc).__name__}:{exc}",
                "pocket_class": None,
                "selection_mode": None,
                "ccd_formal_charge": None,
                "ph74_formal_charge": None,
                "n_matching_copies": 0,
                "n_ligand_radicals": None,
                "mmff94s_ok": False,
                "openff_checked": has_openff,
            }

    for _, r in manifest.iterrows():
        row_dict = r.to_dict()
        rel = f"{r['model']}/{r['target']}/seed-{int(r['seed'])}_sample-{int(r['sample'])}.cif"
        disk_cif = pred_root / rel
        if disk_cif.is_file() and disk_cif.stat().st_size > 0:
            records.append(_check_pose(row_dict, disk_cif))
        else:
            wanted_in_tar[rel] = row_dict

    if wanted_in_tar:
        if poses_tar is None or not poses_tar.is_file():
            for rel, row_dict in wanted_in_tar.items():
                records.append({
                    **row_dict,
                    "status": "fail",
                    "failure_reason": f"missing_cif:{rel}",
                    "pocket_class": None,
                    "selection_mode": None,
                    "ccd_formal_charge": None,
                    "ph74_formal_charge": None,
                    "n_matching_copies": 0,
                    "n_ligand_radicals": None,
                    "mmff94s_ok": False,
                    "openff_checked": has_openff,
                })
        else:
            with tarfile.open(poses_tar) as tf, tempfile.TemporaryDirectory() as td:
                for member in tf.getmembers():
                    if member.name not in wanted_in_tar:
                        continue
                    row_dict = wanted_in_tar.pop(member.name)
                    p = Path(td) / "pose.cif"
                    src = tf.extractfile(member)
                    p.write_bytes(src.read())
                    records.append(_check_pose(row_dict, p))
            for rel, row_dict in wanted_in_tar.items():
                records.append({
                    **row_dict,
                    "status": "fail",
                    "failure_reason": f"missing_in_tar:{rel}",
                    "pocket_class": None,
                    "selection_mode": None,
                    "ccd_formal_charge": None,
                    "ph74_formal_charge": None,
                    "n_matching_copies": 0,
                    "n_ligand_radicals": None,
                    "mmff94s_ok": False,
                    "openff_checked": has_openff,
                })

    df = pd.DataFrame(records).sort_values(["target", "model"]).reset_index(drop=True)
    summary = {
        "phase": phase,
        "n_total": int(len(df)),
        "n_ok": int(df["status"].eq("ok").sum()),
        "n_fail": int(df["status"].ne("ok").sum()),
        "openff_checked": has_openff,
        "by_failure_reason": dict(Counter(df["failure_reason"].astype(str))),
        "by_model_status": {
            m: {
                "ok": int(g["status"].eq("ok").sum()),
                "fail": int(g["status"].ne("ok").sum()),
            }
            for m, g in df.groupby("model")
        },
        "by_ph74_formal_charge": {
            str(k): int(v) for k, v in df["ph74_formal_charge"].value_counts(dropna=False).items()
        },
        "by_ccd_formal_charge": {
            str(k): int(v) for k, v in df["ccd_formal_charge"].value_counts(dropna=False).items()
        },
        "by_pocket_class": {
            str(k): int(v) for k, v in df["pocket_class"].value_counts(dropna=False).items()
        },
        "by_selection_mode": {
            str(k): int(v) for k, v in df["selection_mode"].value_counts(dropna=False).items()
        },
        "by_protonation_method": {
            str(k): int(v) for k, v in df["protonation_method"].value_counts(dropna=False).items()
        } if "protonation_method" in df.columns else {},
        "mmff94s_ok_count": int(df["mmff94s_ok"].sum()),
        "total_radicals_detected": int(df["n_ligand_radicals"].fillna(0).sum()),
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(work_dir / "preflight_chemistry_report.csv", index=False)
    (work_dir / "preflight_chemistry_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return df, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke_dev", "pilot_dev40", "dev_310"], default="pilot_dev40")
    ap.add_argument("--poses-tar", type=Path, default=None)
    ap.add_argument("--require-openff", action="store_true")
    ap.add_argument(
        "--allow-openff-coverage-fails",
        action="store_true",
        help="Return 0 when only OpenFF-coverage parse errors occur (hard chemistry/radical errors still return 1).",
    )
    args = ap.parse_args()

    df, summary = run_preflight(args.phase, poses_tar=args.poses_tar, require_openff=args.require_openff)
    print(f"=== CHEMISTRY PREFLIGHT SUMMARY ({args.phase}) ===")
    print(json.dumps(summary, indent=2))
    if summary["n_fail"] > 0:
        failed = df.loc[df["status"].ne("ok")]
        print("\nFAILED POSES:")
        print(failed[["model", "target", "ligand_instance_chain", "failure_reason"]].to_string(index=False))
        if args.allow_openff_coverage_fails:
            openff_only = failed["failure_reason"].astype(str).str.contains("openff", case=False, na=False)
            if bool(openff_only.all()) and int(summary.get("total_radicals_detected", 0)) == 0:
                print(
                    f"[WARN] {len(failed)} pose(s) failed OpenFF conversion only (0 radicals / 0 hard chemistry bugs); "
                    "continuing to verify_dev310_readiness.py gate."
                )
                return 0
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
