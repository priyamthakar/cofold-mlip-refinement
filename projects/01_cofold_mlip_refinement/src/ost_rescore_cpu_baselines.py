"""
Persist all CPU lightweight baseline SDFs (`cpu_h_only_mmff94s` and `cpu_lig_only_tethered_mmff94s`)
across ALL ligand copies of `test_86_locked` (172 poses, including all 38 multi-copy complexes)
and score them using the EXACT official OpenStructure (`ost compare-ligand-structures`) pipeline
and assigned-copy logic from `src/score_poses.py`.

Resolves Sol 6.2 Critical Finding C1 completely:
  - No coordinate-changing CPU arm ever reuses `untouched_correct`.
  - Every relaxed SDF is persisted on disk with SHA-256 verification.
  - Verifies exact `ost` parity against the original frozen `test_86_locked/scored_results.csv`
    on `untouched` poses before finalizing CPU baseline crystal accuracy.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
PROJ_DIR = SRC_DIR.parent
OUT_DIR = PROJ_DIR / "work" / "jcim_manuscript"
SDF_ROOT = OUT_DIR / "cpu_baselines_sdfs"
OST_JSON_ROOT = OUT_DIR / "cpu_baselines_ost_json"
POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def map_vm_path(p: str | float, proj_dir: Path = PROJ_DIR) -> Path | None:
    if not isinstance(p, str) or not p:
        return None
    local = p.replace("/content/jcim_repo/projects/01_cofold_mlip_refinement", str(proj_dir))
    path = Path(local)
    return path if path.is_file() else None


def load_untouched_copy_map(proj_dir: Path = PROJ_DIR) -> dict[tuple, list[Path]]:
    """Load exact multi-copy `ligand_sdfs` lists for all untouched `test_86_locked` poses."""
    log_path = proj_dir / "work" / "test_86_locked" / "refinement_log.jsonl"
    latest: dict[tuple, dict] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("arm") == "untouched":
            key = tuple(rec[k] for k in POSE_KEY)
            latest[key] = rec

    out: dict[tuple, list[Path]] = {}
    for key, rec in latest.items():
        raw_sdfs = rec.get("ligand_sdfs") or [rec["ligand_sdf"]]
        mapped = []
        for p in raw_sdfs:
            mp = map_vm_path(p, proj_dir)
            if mp is None:
                raise FileNotFoundError(f"Missing untouched SDF {p} for {key}")
            mapped.append(mp)
        out[key] = mapped
    return out


def generate_persisted_cpu_sdfs(proj_dir: Path = PROJ_DIR) -> dict[str, Any]:
    """Generate and persist ALL copy SDFs for `cpu_h_only_mmff94s` and `cpu_lig_only_tethered_mmff94s`."""
    from rdkit import Chem
    from jcim_post_audit_suite import (
        heavy_atom_rmsd_in_place,
        mmff_h_only_relax,
        mmff_lig_only_tethered,
    )

    out_dir = proj_dir / "work" / "jcim_manuscript"
    sdf_root = out_dir / "cpu_baselines_sdfs"
    sdf_root.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(proj_dir / "work" / "test_86_locked" / "scored_results.csv")
    u_df = test_df[test_df["arm"] == "untouched"].sort_values(POSE_KEY).reset_index(drop=True)
    copy_map = load_untouched_copy_map(proj_dir)

    manifest_rows: list[dict[str, Any]] = []
    sdf_hashes: dict[str, str] = {}

    for _, r in u_df.iterrows():
        key = (str(r["model"]), str(r["target"]), str(r["ligand_instance_chain"]), int(r["seed"]), int(r["sample"]))
        u_sdfs = copy_map[key]
        u_rec = map_vm_path(r["receptor_pdb"], proj_dir)
        assert u_rec is not None, f"Missing untouched receptor for {key}"

        h_rel_paths: list[str] = []
        l_rel_paths: list[str] = []
        h_copy_meta: list[dict[str, Any]] = []
        l_copy_meta: list[dict[str, Any]] = []

        for copy_idx, u_sdf in enumerate(u_sdfs):
            mol_u = Chem.SDMolSupplier(str(u_sdf), removeHs=False, sanitize=False)[0]
            if mol_u is None:
                raise RuntimeError(f"RDKit failed to load {u_sdf}")
            try:
                Chem.SanitizeMol(mol_u)
            except Exception:
                pass

            # 1. H-only MMFF94s
            m_h, ff_h, de_h, ms_h = mmff_h_only_relax(mol_u)
            shift_h = heavy_atom_rmsd_in_place(mol_u, m_h)
            h_path = (
                sdf_root / "h_only_mmff94s" / str(r["model"]) / str(r["target"])
                / f"seed-{int(r['seed'])}_sample-{int(r['sample'])}_copy_{copy_idx}.sdf"
            )
            h_path.parent.mkdir(parents=True, exist_ok=True)
            w = Chem.SDWriter(str(h_path))
            w.write(m_h)
            w.close()
            h_rel = h_path.relative_to(proj_dir).as_posix()
            h_rel_paths.append(h_rel)
            sdf_hashes[h_rel] = sha256_file(h_path)
            h_copy_meta.append({
                "copy_idx": copy_idx,
                "ff": ff_h,
                "de_kcal": None if np.isnan(de_h) else round(float(de_h), 4),
                "ms": round(float(ms_h), 2),
                "heavy_shift_a": round(float(shift_h), 5),
                "rel_path": h_rel,
            })

            # 2. Ligand-only tethered MMFF94s (k=2.0 kcal/mol/A^2)
            m_l, ff_l, de_l, ms_l = mmff_lig_only_tethered(mol_u, k_kcal=2.0)
            shift_l = heavy_atom_rmsd_in_place(mol_u, m_l)
            l_path = (
                sdf_root / "lig_only_mmff94s_tethered" / str(r["model"]) / str(r["target"])
                / f"seed-{int(r['seed'])}_sample-{int(r['sample'])}_copy_{copy_idx}.sdf"
            )
            l_path.parent.mkdir(parents=True, exist_ok=True)
            w = Chem.SDWriter(str(l_path))
            w.write(m_l)
            w.close()
            l_rel = l_path.relative_to(proj_dir).as_posix()
            l_rel_paths.append(l_rel)
            sdf_hashes[l_rel] = sha256_file(l_path)
            l_copy_meta.append({
                "copy_idx": copy_idx,
                "ff": ff_l,
                "de_kcal": None if np.isnan(de_l) else round(float(de_l), 4),
                "ms": round(float(ms_l), 2),
                "heavy_shift_a": round(float(shift_l), 5),
                "rel_path": l_rel,
            })

        manifest_rows.append({
            "model": str(r["model"]),
            "target": str(r["target"]),
            "ligand_instance_chain": str(r["ligand_instance_chain"]),
            "seed": int(r["seed"]),
            "sample": int(r["sample"]),
            "n_copies": len(u_sdfs),
            "untouched_rmsd": float(r["rmsd"]),
            "untouched_lddt_pli": float(r["lddt_pli"]),
            "untouched_correct": bool(r["correct"]),
            "untouched_assigned_copy_idx": int(r["assigned_copy_idx"]),
            "receptor_pdb_rel": u_rec.relative_to(proj_dir).as_posix(),
            "untouched_sdfs_rel": [p.relative_to(proj_dir).as_posix() for p in u_sdfs],
            "h_only_sdfs_rel": h_rel_paths,
            "h_only_copy_meta": h_copy_meta,
            "lig_teth_sdfs_rel": l_rel_paths,
            "lig_teth_copy_meta": l_copy_meta,
        })

    manifest = {
        "n_poses": len(manifest_rows),
        "total_persisted_sdfs": len(sdf_hashes),
        "rows": manifest_rows,
    }
    (sdf_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "cpu_baseline_artifacts_sha256.json").write_text(
        json.dumps({"total_files": len(sdf_hashes), "sha256": sdf_hashes}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[OK] Persisted {len(sdf_hashes)} CPU baseline SDFs across {len(manifest_rows)} holdout poses in {sdf_root}")
    return manifest


def _infer_assigned_copy_idx(assigned_entry: dict[str, Any], n_copies: int) -> int:
    """Exact copy-assignment resolver mirrored from `src/score_poses.py`."""
    if n_copies <= 1:
        return 0
    label = str(assigned_entry.get("model_ligand") or "")
    m = re.search(r"copy_?(\d+)", label)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < n_copies:
            return idx
    m2 = re.search(r"(\d+)$", label)
    if m2:
        idx = int(m2.group(1)) - 1
        if 0 <= idx < n_copies:
            return idx
    return 0


def _detect_ost_amc_flag(ost_bin: str) -> str | None:
    proc = subprocess.run(
        [ost_bin, "compare-ligand-structures", "--help"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    help_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for cand in ("--lddt-pli-add-mdl-contacts", "--lddt-pli-amc"):
        if cand in help_txt:
            return cand
    return None


def _find_gt_files(gt_dir: Path, target: str, ligand_instance_chain: str) -> tuple[Path, Path]:
    tdir = gt_dir / target
    ref_rec = tdir / "receptor.cif"
    if not ref_rec.exists():
        ref_rec = tdir / "system.cif"
    ref_lig = tdir / "ligand_files" / f"{ligand_instance_chain}.sdf"
    if not ref_lig.exists():
        ref_lig = tdir / f"{ligand_instance_chain}.sdf"
    if not ref_rec.is_file() or not ref_lig.is_file():
        raise FileNotFoundError(f"Missing GT files for {target}/{ligand_instance_chain}: {ref_rec}, {ref_lig}")
    return ref_rec, ref_lig


def _score_one_ost(task: dict[str, Any]) -> dict[str, Any]:
    ost_bin = task["ost_bin"]
    amc_flag = task["amc_flag"]
    out_json = Path(task["out_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ost_bin, "compare-ligand-structures",
        "-m", task["model_pdb"],
        "-ml", *task["model_lig_sdfs"],
        "-r", task["ref_rec"],
        "-rl", task["ref_lig"],
        "--lddt-pli", "--rmsd",
    ]
    if amc_flag:
        cmd.append(amc_flag)
    cmd.extend(["-o", str(out_json)])

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        return {**task["meta"], "ost_status": "ost_timeout", "rmsd": np.nan, "lddt_pli": np.nan, "correct": False, "assigned_copy_idx": 0, "ost_model_ligand": None}

    if proc.returncode != 0 or not out_json.is_file():
        return {
            **task["meta"],
            "ost_status": f"ost_error:{proc.stderr[-250:].strip()}",
            "rmsd": np.nan,
            "lddt_pli": np.nan,
            "correct": False,
            "assigned_copy_idx": 0,
            "ost_model_ligand": None,
        }

    data = json.loads(out_json.read_text(encoding="utf-8"))
    rmsd_list = data.get("rmsd", {}).get("assigned_scores") or []
    lddt_list = data.get("lddt_pli", {}).get("assigned_scores") or []
    rmsd_val = float(rmsd_list[0]["score"]) if rmsd_list else np.nan
    lddt_val = float(lddt_list[0]["score"]) if lddt_list else np.nan
    assigned_idx = _infer_assigned_copy_idx(rmsd_list[0], len(task["model_lig_sdfs"])) if rmsd_list else 0
    ok = np.isfinite(rmsd_val) and np.isfinite(lddt_val)
    return {
        **task["meta"],
        "ost_status": "ok" if ok else "unassigned_ligand",
        "rmsd": rmsd_val,
        "lddt_pli": lddt_val,
        "correct": bool(ok and (rmsd_val < 2.0) and (lddt_val > 0.8)),
        "assigned_copy_idx": assigned_idx,
        "ost_model_ligand": rmsd_list[0].get("model_ligand") if rmsd_list else None,
    }


def score_persisted_cpu_sdfs_with_ost(proj_dir: Path = PROJ_DIR, ost_bin: str = "ost", workers: int | None = None) -> pd.DataFrame:
    """Run official OpenStructure scoring on `untouched` (parity check), `h_only_mmff94s`, and `lig_only_mmff94s_tethered`."""
    resolved_ost = shutil.which(ost_bin) or (ost_bin if Path(ost_bin).is_file() else None)
    if not resolved_ost:
        raise RuntimeError(f"OpenStructure binary '{ost_bin}' not found")

    amc_flag = _detect_ost_amc_flag(resolved_ost)
    ver_proc = subprocess.run([resolved_ost, "--version"], capture_output=True, text=True, check=False)
    ost_version = ((ver_proc.stdout or "") + " " + (ver_proc.stderr or "")).strip().splitlines()[0] if (ver_proc.stdout or ver_proc.stderr) else "unknown"

    out_dir = proj_dir / "work" / "jcim_manuscript"
    sdf_root = out_dir / "cpu_baselines_sdfs"
    json_root = out_dir / "cpu_baselines_ost_json"
    gt_dir = proj_dir / "work" / "test_86_locked" / "ground_truth"
    manifest = json.loads((sdf_root / "manifest.json").read_text(encoding="utf-8"))

    tasks = []
    for row in manifest["rows"]:
        ref_rec, ref_lig = _find_gt_files(gt_dir, row["target"], row["ligand_instance_chain"])
        model_pdb = proj_dir / row["receptor_pdb_rel"]
        for arm, rel_key in [
            ("untouched_parity_check", "untouched_sdfs_rel"),
            ("cpu_h_only_mmff94s", "h_only_sdfs_rel"),
            ("cpu_lig_only_tethered_mmff94s", "lig_teth_sdfs_rel"),
        ]:
            lig_paths = [str(proj_dir / p) for p in row[rel_key]]
            out_json = json_root / arm / f"{row['model']}_{row['target']}_s{row['seed']}_p{row['sample']}.json"
            tasks.append({
                "ost_bin": resolved_ost,
                "amc_flag": amc_flag,
                "model_pdb": str(model_pdb),
                "model_lig_sdfs": lig_paths,
                "ref_rec": str(ref_rec),
                "ref_lig": str(ref_lig),
                "out_json": str(out_json),
                "meta": {
                    "arm": arm,
                    "model": row["model"],
                    "target": row["target"],
                    "ligand_instance_chain": row["ligand_instance_chain"],
                    "seed": row["seed"],
                    "sample": row["sample"],
                    "orig_untouched_rmsd": row["untouched_rmsd"],
                    "orig_untouched_lddt_pli": row["untouched_lddt_pli"],
                    "orig_untouched_correct": row["untouched_correct"],
                },
            })

    n_workers = workers or max(1, min(8, os.cpu_count() or 4))
    print(f"[OST] Scoring {len(tasks)} poses using {n_workers} workers ({resolved_ost}, amc={amc_flag}, ver={ost_version})", flush=True)
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_score_one_ost, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 100 == 0 or i == len(tasks):
                print(f"  [OST] {i}/{len(tasks)} complete ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(results).sort_values(["arm"] + POSE_KEY).reset_index(drop=True)
    df["ost_version"] = ost_version
    df["ost_amc_flag"] = amc_flag or ""

    # Strict untouched parity verification against frozen test_86_locked/scored_results.csv
    par = df[df["arm"] == "untouched_parity_check"].copy()
    max_drmsd = float((par["rmsd"] - par["orig_untouched_rmsd"]).abs().max())
    max_dlddt = float((par["lddt_pli"] - par["orig_untouched_lddt_pli"]).abs().max())
    exact_acc = bool((par["correct"] == par["orig_untouched_correct"]).all())
    all_ok = bool(par["ost_status"].eq("ok").all())
    print(
        f"[OST PARITY] untouched: all_ok={all_ok}, exact_correct_match={exact_acc}, "
        f"max_|dRMSD|={max_drmsd:.6f} A, max_|dLDDT|={max_dlddt:.6f}",
        flush=True,
    )
    if not (all_ok and exact_acc and max_drmsd < 1e-3 and max_dlddt < 1e-3):
        raise RuntimeError(f"OST parity check failed! max_drmsd={max_drmsd}, max_dlddt={max_dlddt}, exact_acc={exact_acc}")

    out_csv = out_dir / "cpu_baselines_ost_scores.csv"
    df.to_csv(out_csv, index=False)
    meta_out = {
        "ost_version": ost_version,
        "ost_amc_flag": amc_flag,
        "untouched_parity_all_ok": all_ok,
        "untouched_parity_exact_correct_match": exact_acc,
        "untouched_parity_max_abs_drmsd": round(max_drmsd, 6),
        "untouched_parity_max_abs_dlddt": round(max_dlddt, 6),
        "n_rows": len(df),
    }
    (out_dir / "cpu_baselines_ost_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[OK] Saved {out_csv} ({len(df)} rows)")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj-dir", type=Path, default=PROJ_DIR)
    ap.add_argument("--generate-sdfs", action="store_true")
    ap.add_argument("--score-ost", action="store_true")
    ap.add_argument("--ost-bin", default="ost")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    if args.generate_sdfs:
        generate_persisted_cpu_sdfs(args.proj_dir)
    if args.score_ost:
        score_persisted_cpu_sdfs_with_ost(args.proj_dir, ost_bin=args.ost_bin, workers=args.workers)


if __name__ == "__main__":
    main()
