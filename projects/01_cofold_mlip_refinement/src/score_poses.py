"""
Reviewer-Hardened Crystallographic + PoseBusters Scoring Pipeline (Protocol v4).

Key guarantees:
  1. Crystal ground-truth files are used STRICTLY here for scoring (never in refinement).
  2. Supports both single-copy and multi-copy homomultimer complexes: passes all refined
     symmetric ligand SDFs to `ost compare-ligand-structures` so OpenStructure performs
     exact symmetry assignment, then runs PoseBusters (`config="redock"`, with `mol_true`)
     and selects strain metrics on the exact assigned ligand copy.
  3. Explicit non-convergence gating: non-converged arms (`status != "ok"` or
     `converged is False`) are NEVER scored as valid converged refinements; they are
     recorded explicitly for ITT failure reporting and excluded from per-protocol summaries.
  4. Always persists `scored_results.csv` and `untouched_parity.csv` BEFORE parity checks.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from extract_runs_n_poses import (
    DATA_DIR,
    MODELS,
    POSE_KEY,
    PRIMARY_ARMS,
    locked_split,
    md5_file,
)

PROJ_DIR = Path(__file__).resolve().parents[1]
PARITY_RMSD_TOLERANCE = 0.05
PARITY_LDDT_TOLERANCE = 0.01


def find_ground_truth_files(gt_dir: Path, target: str, ligand_instance_chain: str) -> tuple[Path | None, Path | None]:
    tdir = gt_dir / target
    if not tdir.exists():
        return None, None
    ref_rec = tdir / "receptor.cif"
    if not ref_rec.exists():
        ref_rec = tdir / "system.cif"
    if not ref_rec.exists():
        ref_rec = None

    ref_lig = tdir / "ligand_files" / f"{ligand_instance_chain}.sdf"
    if not ref_lig.exists():
        alt = tdir / f"{ligand_instance_chain}.sdf"
        ref_lig = alt if alt.exists() else None
    return ref_rec, ref_lig


def _infer_assigned_copy_idx(assigned_entry: dict[str, Any], n_copies: int) -> int:
    """Resolve which copy index 0..K-1 OpenStructure assigned from `model_ligand` label."""
    if n_copies <= 1:
        return 0
    label = str(assigned_entry.get("model_ligand") or "")
    m = re.search(r"copy_(\d+)", label)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < n_copies:
            return idx
    # OpenStructure may assign 1-based residue/ligand numbers (e.g. '1', '2', ...)
    m2 = re.search(r"(\d+)$", label)
    if m2:
        idx = int(m2.group(1)) - 1
        if 0 <= idx < n_copies:
            return idx
    return 0


_OST_AMC_FLAG: str | None = None
_OST_AMC_CHECKED = False


def _detect_ost_amc_flag() -> str | None:
    """Detect the exact add-model-contacts flag supported by the installed `ost` version."""
    global _OST_AMC_FLAG, _OST_AMC_CHECKED
    if _OST_AMC_CHECKED:
        return _OST_AMC_FLAG
    _OST_AMC_CHECKED = True
    try:
        proc = subprocess.run(
            ["ost", "compare-ligand-structures", "--help"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        help_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        for cand in ("--lddt-pli-add-mdl-contacts", "--lddt-pli-amc"):
            if cand in help_txt:
                _OST_AMC_FLAG = cand
                break
    except Exception:
        _OST_AMC_FLAG = None
    return _OST_AMC_FLAG


def score_with_ost(
    model_pdb: Path,
    model_lig_sdfs: list[Path],
    ref_receptor: Path,
    ref_lig_sdf: Path | None,
    out_json: Path,
) -> dict[str, Any]:
    if shutil.which("ost") is None:
        return {"ost_status": "ost_not_installed", "rmsd": None, "lddt_pli": None, "assigned_copy_idx": 0}

    cmd = [
        "ost", "compare-ligand-structures",
        "-m", str(model_pdb),
        "-ml", *[str(p) for p in model_lig_sdfs],
        "-r", str(ref_receptor),
    ]
    if ref_lig_sdf is not None:
        cmd.extend(["-rl", str(ref_lig_sdf)])
    cmd.extend(["--lddt-pli", "--rmsd"])
    amc_flag = _detect_ost_amc_flag()
    if amc_flag:
        cmd.append(amc_flag)
    cmd.extend(["-o", str(out_json)])

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        return {"ost_status": "ost_timeout", "rmsd": None, "lddt_pli": None, "assigned_copy_idx": 0}

    if proc.returncode != 0 or not out_json.exists():
        return {
            "ost_status": f"ost_error:{proc.stderr[-250:].strip()}",
            "rmsd": None,
            "lddt_pli": None,
            "assigned_copy_idx": 0,
        }

    data = json.loads(out_json.read_text(encoding="utf-8"))
    rmsd_list = data.get("rmsd", {}).get("assigned_scores") or []
    lddt_list = data.get("lddt_pli", {}).get("assigned_scores") or []
    rmsd_val = float(rmsd_list[0]["score"]) if rmsd_list else None
    lddt_val = float(lddt_list[0]["score"]) if lddt_list else None
    assigned_idx = _infer_assigned_copy_idx(rmsd_list[0], len(model_lig_sdfs)) if rmsd_list else 0
    return {
        "ost_status": "ok" if (rmsd_val is not None and lddt_val is not None) else "unassigned_ligand",
        "rmsd": rmsd_val,
        "lddt_pli": lddt_val,
        "assigned_copy_idx": assigned_idx,
        "ost_model_ligand": rmsd_list[0].get("model_ligand") if rmsd_list else None,
    }


def score_with_posebusters(lig_sdf: Path, receptor_pdb: Path, ref_lig_sdf: Path | None = None) -> dict[str, Any]:
    """Run PoseBusters physical-validity suite with mol_true reference when available."""
    try:
        from posebusters import PoseBusters
        cfg = "redock" if (ref_lig_sdf is not None and ref_lig_sdf.is_file()) else "dock"
        buster = PoseBusters(config=cfg)
        df = buster.bust([str(lig_sdf)], str(ref_lig_sdf) if cfg == "redock" else None, str(receptor_pdb))
        row = df.iloc[0].to_dict()
        skip_keys = {"rmsd_≤_2å", "rmsd_<=_2a"}
        bool_cols = {
            k: bool(v) for k, v in row.items()
            if isinstance(v, (bool, np.bool_)) and k.lower() not in skip_keys
        }
        all_pass = all(bool_cols.values()) if bool_cols else False
        return {
            "pb_status": "ok",
            "pb_config": cfg,
            "pb_all_pass": all_pass,
            "pb_pass_count": sum(bool_cols.values()),
            "pb_total_checks": len(bool_cols),
            "pb_no_clashes": bool_cols.get("minimum_distance_to_protein"),
            "pb_bond_lengths": bool_cols.get("bond_lengths"),
            "pb_bond_angles": bool_cols.get("bond_angles"),
            "pb_internal_energy": bool_cols.get("internal_energy"),
            "pb_chirality": bool_cols.get("tetrahedral_chirality"),
            "pb_double_bond_stereo": bool_cols.get("double_bond_stereochemistry"),
        }
    except Exception as exc:
        return {"pb_status": f"pb_error:{type(exc).__name__}:{exc}", "pb_all_pass": None}


def released_scores(manifest: pd.DataFrame) -> pd.DataFrame:
    _, lock = locked_split()
    path = DATA_DIR / "predictions.tar.gz"
    if md5_file(path) != lock["source_md5"][path.name]:
        raise ValueError("Released prediction table archive checksum mismatch")
    matched = []
    keys = POSE_KEY[1:]
    with tarfile.open(path) as archive:
        for model in MODELS:
            with archive.extractfile(f"predictions/{model}.csv") as member:
                scores = pd.read_csv(member, usecols=keys + ["rmsd", "lddt_pli"])
            selection = manifest.loc[manifest["model"].eq(model), keys]
            rows = scores.merge(selection, on=keys, validate="many_to_one").drop_duplicates()
            rows["model"] = model
            matched.append(rows)
    scores = pd.concat(matched).set_index(POSE_KEY)
    if len(scores) != len(manifest) or not scores.index.is_unique or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Missing or conflicting released scores for the selected poses")
    return scores.rename(columns={"rmsd": "released_rmsd", "lddt_pli": "released_lddt_pli"})


def untouched_parity(scored: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    base = scored.loc[scored["arm"].eq("untouched")].set_index(POSE_KEY)
    if not base.index.is_unique:
        raise ValueError("Duplicate untouched results")
    joined = expected.join(base[["ost_status", "rmsd", "lddt_pli"]], how="left")
    joined["rmsd_abs_delta"] = (joined["rmsd"] - joined["released_rmsd"]).abs()
    joined["lddt_abs_delta"] = (joined["lddt_pli"] - joined["released_lddt_pli"]).abs()
    released_correct = joined["released_rmsd"].lt(2) & joined["released_lddt_pli"].gt(0.8)
    rescored_correct = joined["rmsd"].lt(2) & joined["lddt_pli"].gt(0.8)
    joined["parity_pass"] = (
        joined["ost_status"].eq("ok") & joined["rmsd_abs_delta"].le(PARITY_RMSD_TOLERANCE)
        & joined["lddt_abs_delta"].le(PARITY_LDDT_TOLERANCE) & released_correct.eq(rescored_correct)
    )
    return joined


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke_dev", "pilot_dev40", "dev_310", "test_86_locked"], default="pilot_dev40")
    ap.add_argument("--strict-parity", action="store_true", help="Abort with error if any untouched pose fails parity")
    args = ap.parse_args()

    if args.phase == "test_86_locked":
        from gate_and_figures import verify_frozen_gate
        verify_frozen_gate(PROJ_DIR / "work/dev_310/frozen_gate_config.json")
    if shutil.which("ost") is None:
        raise RuntimeError("OpenStructure 'ost' must be available before scoring")

    work_dir = PROJ_DIR / "work" / args.phase
    log_path = work_dir / "refinement_log.jsonl"
    if not log_path.exists():
        raise FileNotFoundError(f"Missing {log_path}. Run refine_poses.py first.")

    gt_dir = work_dir / "ground_truth"
    ost_tmp = work_dir / "ost_scores"
    ost_tmp.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(work_dir / "manifest.csv")
    expected = released_scores(manifest)

    latest = {}
    present_arms: list[str] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record["arm"] not in present_arms:
                present_arms.append(record["arm"])
            latest[tuple(record.get(k) for k in POSE_KEY) + (record["arm"],)] = record

    arms_to_score = [a for a in PRIMARY_ARMS if a in present_arms] + [a for a in present_arms if a not in PRIMARY_ARMS]
    records = []
    for ids in manifest[POSE_KEY].itertuples(index=False, name=None):
        for arm in arms_to_score:
            key = (*ids, arm)
            if key not in latest:
                raise ValueError(f"Missing refinement attempt for {key}")
            records.append(latest[key])

    scored = []
    for i, rec in enumerate(records):
        status = rec.get("status")
        converged = bool(rec.get("converged", status == "ok"))
        if status == "non_converged" or (status == "ok" and not converged):
            row_nc = {
                **rec,
                "status": "non_converged",
                "converged": False,
                "ost_status": "skipped_non_converged",
                "pb_status": "skipped_non_converged",
                "rmsd": None,
                "lddt_pli": None,
                "correct": None,
            }
            row_nc.pop("ligand_sdfs", None)
            row_nc.pop("copy_strain_metrics", None)
            scored.append(row_nc)
            continue
        if status != "ok":
            row_fail = {
                **rec,
                "converged": False,
                "ost_status": "skipped_refine_failed",
                "pb_status": "skipped_refine_failed",
                "rmsd": None,
                "lddt_pli": None,
                "correct": None,
            }
            row_fail.pop("ligand_sdfs", None)
            row_fail.pop("copy_strain_metrics", None)
            scored.append(row_fail)
            continue

        model_pdb = Path(rec["receptor_pdb"])
        raw_sdfs = rec.get("ligand_sdfs") or [rec["ligand_sdf"]]
        model_lig_sdfs = [Path(p) for p in raw_sdfs]

        ref_rec, ref_lig = find_ground_truth_files(gt_dir, rec["target"], str(rec["ligand_instance_chain"]))
        if ref_rec is None or ref_lig is None:
            ost_res = {"ost_status": "missing_ground_truth", "rmsd": None, "lddt_pli": None, "assigned_copy_idx": 0}
        else:
            out_json = ost_tmp / f"{rec['arm']}_{rec['model']}_{rec['target']}_s{rec['seed']}_p{rec['sample']}.json"
            ost_res = score_with_ost(model_pdb, model_lig_sdfs, ref_rec, ref_lig, out_json)

        assigned_idx = int(ost_res.get("assigned_copy_idx", 0))
        assigned_sdf = model_lig_sdfs[assigned_idx] if assigned_idx < len(model_lig_sdfs) else model_lig_sdfs[0]
        pb_res = score_with_posebusters(assigned_sdf, model_pdb, ref_lig)

        row_out = {**rec, **ost_res, **pb_res}
        copy_metrics = rec.get("copy_strain_metrics")
        if isinstance(copy_metrics, list) and assigned_idx < len(copy_metrics):
            row_out.update(copy_metrics[assigned_idx])
        row_out.pop("copy_strain_metrics", None)
        row_out.pop("ligand_sdfs", None)

        rmsd = ost_res.get("rmsd")
        lddt = ost_res.get("lddt_pli")
        if rmsd is not None and lddt is not None and np.isfinite([rmsd, lddt]).all():
            correct = bool(rmsd < 2.0 and lddt > 0.8)
        else:
            correct = None
        row_out["correct"] = correct

        scored.append(row_out)
        if (i + 1) % 20 == 0 or (i + 1) == len(records):
            print(f"  Scored {i+1}/{len(records)} ...", flush=True)

    df = pd.DataFrame(scored)
    out_csv = work_dir / "scored_results.csv"
    df.to_csv(out_csv, index=False)
    parity = untouched_parity(df, expected)
    parity.to_csv(work_dir / "untouched_parity.csv")
    n_pass = int(parity["parity_pass"].sum())
    print(f"[OK] Saved {len(df)} scored rows to {out_csv} | Untouched parity: {n_pass}/{len(parity)}")

    if not parity["parity_pass"].all():
        msg = f"Untouched scoring parity failed for {(~parity['parity_pass']).sum()}/{len(parity)} poses; see untouched_parity.csv"
        if args.strict_parity or args.phase == "smoke_dev":
            raise RuntimeError(msg)
        print(f"[WARN] {msg}")

    if args.phase == "smoke_dev":
        verified = (
            df["status"].eq("ok")
            & df["converged"].fillna(False).astype(bool)
            & df["ost_status"].eq("ok")
            & df["correct"].notna()
            & df["pb_status"].eq("ok")
        )
        if not verified.all():
            df.to_csv(work_dir / "smoke_diagnostics.csv", index=False)
            raise RuntimeError("Smoke refinement, convergence, or scoring failed; see smoke_diagnostics.csv")


if __name__ == "__main__":
    main()
