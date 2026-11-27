r"""
Protocol v6.2 Single-Copy Paired OpenStructure Rescoring & Chimera Remediation (Fixes Sol 6.2 V4 Critical F1).

Root cause (Sol 6.2 F1):
  - `src/score_poses.py:142-152` and `src/ost_rescore_cpu_baselines.py:279-292` pass all predicted
    ligand copies to `ost compare-ligand-structures -ml copy0.sdf copy1.sdf ...` and independently read
    `rmsd.assigned_scores[0]` and `lddt_pli.assigned_scores[0]` without verifying both metrics selected
    the same ligand copy.
  - Because OST assigns RMSD and LDDT-PLI independently, multi-copy complexes can yield chimeric
    `(RMSD_copy_i, LDDT-PLI_copy_j)` pairs (`i != j`), affecting 47/1,186 GPU holdout JSONs and
    26/516 CPU-sweep JSONs (including 3 reported `dock` rescues).
  - Additionally, raw `dev_310` OST JSONs were not archived locally, preventing verification of dev
    multi-copy metric concordance.

Remediation (Protocol v6.2 Single-Copy Paired Endpoint):
  - Keeps ALL 7 frozen Protocol v6 `src/*.py` files and original `work/{dev_310,test_86_locked}/scored_results.csv`
    100% UNTOUCHED (`7/7` SHA-256 lock intact).
  - Runs official `ost compare-ligand-structures` (`2.12.0`, `--lddt-pli-add-mdl-contacts`) with ONE
    ligand SDF per call (`-ml <single_copy.sdf>`) across EVERY copy of EVERY multi-copy pose in:
      * `dev_310` (all 7 GPU arms: 74 multi-copy pose keys, 498 scored rows, 1,122 per-copy OST calls)
      * `test_86_locked` (all 7 GPU arms: 38 multi-copy pose keys, 253 scored rows, 534 per-copy OST calls)
      * `cpu_baselines` (`cpu_h_only_mmff94s` & `cpu_lig_only_tethered_mmff94s`: 38 multi-copy pose keys, 160 calls)
    plus 20 single-copy parity checks (10 `dev_310` + 10 `test_86_locked`).
  - Archives EVERY raw per-copy OST JSON locally in `work/jcim_manuscript/per_copy_ost_json/`.
  - Applies the declared single-copy paired selection rule (`rmsd_min_paired_copy`):
      select `c* = argmin_c (rmsd_c, -lddt_pli_c, copy_idx)` (RMSD ties within 1e-9 A broken by highest
      LDDT-PLI, then lowest copy index), and takes RMSD, LDDT-PLI, `correct`, PoseBusters (`redock` &
      `dock`), and `strain_kcal` strictly from that EXACT SAME physical copy `c*`.
  - Also computes:
      * `any_single_copy_correct` sensitivity (whether any single physical copy meets both thresholds),
      * `same_copy_trajectory` sensitivity (holding candidate arms on `untouched`'s exact physical copy `c_base*`),
      * Fixes the 18 stale `assigned_copy_idx=0` entries on `untouched_parity_check` in `cpu_baselines_ost_scores.csv` (F6).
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
import tarfile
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
POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]
TIE_EPS_A = 1e-9


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def map_vm_path(p: str | float, proj_dir: Path = PROJ_DIR) -> Path | None:
    if not isinstance(p, str) or not p:
        return None
    prefix = "/content/jcim_repo/projects/01_cofold_mlip_refinement/"
    rel = p[len(prefix):] if p.startswith(prefix) else p
    for root in (
        proj_dir,
        proj_dir / "colab_runs" / "dev_310_v6" / "results",
        proj_dir / "colab_runs" / "test_86_locked_v6" / "results",
    ):
        cand = root / rel
        if cand.is_file():
            return cand
    direct = Path(p)
    return direct if direct.is_file() else None


def find_gt_files(proj_dir: Path, phase: str, target: str, ligand_instance_chain: str) -> tuple[Path, Path]:
    gt_dir = proj_dir / "work" / phase / "ground_truth" / target
    ref_rec = gt_dir / "receptor.cif"
    if not ref_rec.is_file():
        ref_rec = gt_dir / "system.cif"
    ref_lig = gt_dir / "ligand_files" / f"{ligand_instance_chain}.sdf"
    if not ref_lig.is_file():
        ref_lig = gt_dir / f"{ligand_instance_chain}.sdf"
    if not ref_rec.is_file() or not ref_lig.is_file():
        raise FileNotFoundError(f"Missing GT files for {phase}/{target}/{ligand_instance_chain}: {ref_rec}, {ref_lig}")
    return ref_rec, ref_lig


def load_refinement_log_map(proj_dir: Path, phase: str) -> dict[tuple, dict[str, Any]]:
    log_path = proj_dir / "work" / phase / "refinement_log.jsonl"
    latest: dict[tuple, dict[str, Any]] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (
            str(rec["model"]),
            str(rec["target"]),
            str(rec["ligand_instance_chain"]),
            int(rec["seed"]),
            int(rec["sample"]),
            str(rec["arm"]),
        )
        latest[key] = rec
    return latest


def parse_single_copy_ost_json(data: dict[str, Any]) -> dict[str, Any]:
    """
    Parse an OST compare-ligand-structures JSON and strictly verify that `rmsd` and `lddt_pli`
    selected the EXACT same model_ligand and reference_ligand (rejecting chimeric cross-copy scores).
    """
    rmsd_list = data.get("rmsd", {}).get("assigned_scores") or []
    lddt_list = data.get("lddt_pli", {}).get("assigned_scores") or []
    rmsd_entry = rmsd_list[0] if rmsd_list else None
    lddt_entry = lddt_list[0] if lddt_list else None

    rmsd_val = float(rmsd_entry["score"]) if rmsd_entry and rmsd_entry.get("score") is not None else np.nan
    lddt_val = float(lddt_entry["score"]) if lddt_entry and lddt_entry.get("score") is not None else np.nan
    rmsd_mdl = rmsd_entry.get("model_ligand") if rmsd_entry else None
    lddt_mdl = lddt_entry.get("model_ligand") if lddt_entry else None
    rmsd_ref = rmsd_entry.get("reference_ligand") if rmsd_entry else None
    lddt_ref = lddt_entry.get("reference_ligand") if lddt_entry else None

    same_mdl = (rmsd_mdl is not None) and (lddt_mdl is not None) and (str(rmsd_mdl) == str(lddt_mdl))
    same_ref = (rmsd_ref is not None) and (lddt_ref is not None) and (str(rmsd_ref) == str(lddt_ref))
    concordant = bool(same_mdl and same_ref)
    finite_both = bool(np.isfinite(rmsd_val) and np.isfinite(lddt_val))

    if finite_both and concordant:
        status = "ok"
        correct = bool((rmsd_val < 2.0) and (lddt_val > 0.8))
    elif finite_both and not concordant:
        status = "chimeric_copy_mismatch"
        correct = False
    else:
        status = "unassigned_ligand"
        correct = False

    return {
        "ost_status": status,
        "rmsd": rmsd_val,
        "lddt_pli": lddt_val,
        "rmsd_model_ligand": rmsd_mdl,
        "lddt_model_ligand": lddt_mdl,
        "rmsd_ref_ligand": rmsd_ref,
        "lddt_ref_ligand": lddt_ref,
        "copy_concordant": concordant,
        "correct": correct,
    }


def select_paired_single_copy(
    copy_records: list[dict[str, Any]],
    rule: str = "rmsd_min_paired_copy",
) -> dict[str, Any]:
    """
    Given per-copy single-SDF OST records for one pose-arm, select a SINGLE physical copy
    whose `(rmsd, lddt_pli)` are guaranteed concordant (`copy_concordant == True`).

    Declared rules:
      - `rmsd_min_paired_copy` (Protocol v6.2 primary revised rule):
          Pick the concordant copy minimizing `rmsd` (ties within `1e-9 A` broken by highest
          `lddt_pli`, then lowest `copy_idx`). All downstream endpoints (RMSD, LDDT-PLI,
          PoseBusters, strain) come strictly from that single copy.
      - `best_correct_then_rmsd_min` (sensitivity):
          Prefer a concordant copy passing both `rmsd < 2.0` and `lddt_pli > 0.8`, then
          break ties by `rmsd_min_paired_copy`.
    """
    valid = [
        r for r in copy_records
        if r.get("ost_status") == "ok"
        and bool(r.get("copy_concordant", False))
        and np.isfinite(r.get("rmsd", np.nan))
        and np.isfinite(r.get("lddt_pli", np.nan))
    ]
    if not valid:
        return {
            "ost_status": "unassigned_ligand",
            "selected_copy_idx": 0,
            "rmsd": np.nan,
            "lddt_pli": np.nan,
            "correct": False,
            "any_single_copy_correct": False,
            "best_correct_copy_idx": None,
            "n_valid_copies": 0,
            "selection_rule": rule,
        }

    # Quantize RMSD to TIE_EPS_A buckets so ties within 1e-9 A break deterministically on (-lddt, copy_idx)
    min_r = min(float(r["rmsd"]) for r in valid)

    def _rmsd_key(r: dict[str, Any]) -> tuple[int, float, int]:
        rmsd = float(r["rmsd"])
        bucket = int(round((rmsd - min_r) / TIE_EPS_A))
        return (bucket, -float(r["lddt_pli"]), int(r["copy_idx"]))

    valid_sorted = sorted(valid, key=_rmsd_key)
    correct_copies = [r for r in valid_sorted if (float(r["rmsd"]) < 2.0) and (float(r["lddt_pli"]) > 0.8)]
    any_correct = len(correct_copies) > 0
    best_correct_idx = int(correct_copies[0]["copy_idx"]) if any_correct else None

    if rule == "rmsd_min_paired_copy":
        chosen = valid_sorted[0]
    elif rule == "best_correct_then_rmsd_min":
        chosen = correct_copies[0] if any_correct else valid_sorted[0]
    else:
        raise ValueError(f"Unknown selection rule: {rule}")

    rmsd_c = float(chosen["rmsd"])
    lddt_c = float(chosen["lddt_pli"])
    return {
        "ost_status": "ok",
        "selected_copy_idx": int(chosen["copy_idx"]),
        "rmsd": rmsd_c,
        "lddt_pli": lddt_c,
        "correct": bool((rmsd_c < 2.0) and (lddt_c > 0.8)),
        "any_single_copy_correct": any_correct,
        "best_correct_copy_idx": best_correct_idx,
        "n_valid_copies": len(valid),
        "selection_rule": rule,
        "selected_sdf_vm": chosen.get("sdf_vm"),
        "selected_json_rel": chosen.get("out_json_rel"),
    }


def prepare_bundle(proj_dir: Path = PROJ_DIR) -> Path:
    """Package all multi-copy SDFs, receptors, GT files, and 20 single-copy parity checks into one tar.gz."""
    out_dir = proj_dir / "work" / "jcim_manuscript"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "per_copy_ost_bundle.tar.gz"

    tasks: list[dict[str, Any]] = []
    files_to_pack: dict[str, Path] = {}

    def register_file(local_path: Path, arc_key: str) -> str:
        arc = f"files/{arc_key}"
        if arc in files_to_pack:
            assert files_to_pack[arc].resolve() == local_path.resolve(), f"Collision on {arc}: {files_to_pack[arc]} vs {local_path}"
        else:
            files_to_pack[arc] = local_path
        return arc

    def _safe(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))

    # 1. GPU phases: dev_310 + test_86_locked
    for phase in ("dev_310", "test_86_locked"):
        df = pd.read_csv(proj_dir / "work" / phase / "scored_results.csv")
        log_map = load_refinement_log_map(proj_dir, phase)
        parity_added = 0

        for _, r in df.iterrows():
            if str(r.get("ost_status")) != "ok":
                continue
            key = (
                str(r["model"]),
                str(r["target"]),
                str(r["ligand_instance_chain"]),
                int(r["seed"]),
                int(r["sample"]),
                str(r["arm"]),
            )
            rec = log_map.get(key, {})
            raw_sdfs = rec.get("ligand_sdfs") or [r["ligand_sdf"]]
            n_copies = len(raw_sdfs)

            is_parity = (n_copies == 1 and str(r["arm"]) == "untouched" and parity_added < 10)
            if n_copies <= 1 and not is_parity:
                continue
            if is_parity:
                parity_added += 1

            rec_local = map_vm_path(r["receptor_pdb"], proj_dir)
            if rec_local is None:
                raise FileNotFoundError(f"Missing receptor_pdb for {phase} {key}: {r['receptor_pdb']}")
            ref_rec, ref_lig = find_gt_files(proj_dir, phase, str(r["target"]), str(r["ligand_instance_chain"]))

            rec_arc = register_file(
                rec_local,
                f"{phase}/rec/{r['arm']}/{r['model']}/{_safe(r['target'])}_s{int(r['seed'])}_p{int(r['sample'])}_{rec_local.name}",
            )
            gt_rec_arc = register_file(ref_rec, f"{phase}/gt/{_safe(r['target'])}/{ref_rec.name}")
            gt_lig_arc = register_file(ref_lig, f"{phase}/gt/{_safe(r['target'])}/{_safe(r['ligand_instance_chain'])}.sdf")

            for cidx, sdf_vm in enumerate(raw_sdfs):
                sdf_local = map_vm_path(sdf_vm, proj_dir)
                if sdf_local is None:
                    raise FileNotFoundError(f"Missing copy SDF for {phase} {key} copy {cidx}: {sdf_vm}")
                sdf_arc = register_file(
                    sdf_local,
                    f"{phase}/lig/{r['arm']}/{r['model']}/{_safe(r['target'])}_s{int(r['seed'])}_p{int(r['sample'])}_c{cidx}_{sdf_local.name}",
                )
                task_kind = "single_copy_parity" if is_parity else "multicopy_gpu"
                out_json_rel = (
                    f"{task_kind}/{phase}/{r['arm']}/"
                    f"{r['model']}_{_safe(r['target'])}_s{int(r['seed'])}_p{int(r['sample'])}_copy{cidx}.json"
                )
                tasks.append({
                    "task_kind": task_kind,
                    "phase": phase,
                    "arm": str(r["arm"]),
                    "model": str(r["model"]),
                    "target": str(r["target"]),
                    "ligand_instance_chain": str(r["ligand_instance_chain"]),
                    "seed": int(r["seed"]),
                    "sample": int(r["sample"]),
                    "n_copies": n_copies,
                    "copy_idx": cidx,
                    "sdf_vm": str(sdf_vm),
                    "model_pdb_arc": rec_arc,
                    "model_lig_arc": sdf_arc,
                    "ref_rec_arc": gt_rec_arc,
                    "ref_lig_arc": gt_lig_arc,
                    "out_json_rel": out_json_rel,
                    "orig_rmsd": float(r["rmsd"]) if pd.notna(r["rmsd"]) else None,
                    "orig_lddt_pli": float(r["lddt_pli"]) if pd.notna(r["lddt_pli"]) else None,
                    "orig_correct": bool(r["correct"]) if pd.notna(r["correct"]) else False,
                })

    # 2. CPU baseline multi-copy poses on test_86_locked
    cpu_man = json.loads((out_dir / "cpu_baselines_sdfs" / "manifest.json").read_text(encoding="utf-8"))
    for row in cpu_man["rows"]:
        n_copies = int(row["n_copies"])
        if n_copies <= 1:
            continue
        rec_local = proj_dir / row["receptor_pdb_rel"]
        ref_rec, ref_lig = find_gt_files(proj_dir, "test_86_locked", str(row["target"]), str(row["ligand_instance_chain"]))
        rec_arc = register_file(
            rec_local,
            f"test_86_locked/rec/untouched/{row['model']}/{_safe(row['target'])}_s{int(row['seed'])}_p{int(row['sample'])}_{rec_local.name}",
        )
        gt_rec_arc = register_file(ref_rec, f"test_86_locked/gt/{_safe(row['target'])}/{ref_rec.name}")
        gt_lig_arc = register_file(ref_lig, f"test_86_locked/gt/{_safe(row['target'])}/{_safe(row['ligand_instance_chain'])}.sdf")

        for arm, rel_key in [
            ("cpu_h_only_mmff94s", "h_only_sdfs_rel"),
            ("cpu_lig_only_tethered_mmff94s", "lig_teth_sdfs_rel"),
        ]:
            for cidx, rel_p in enumerate(row[rel_key]):
                sdf_local = proj_dir / rel_p
                sdf_arc = register_file(
                    sdf_local,
                    f"cpu_baselines/{arm}/{row['model']}/{_safe(row['target'])}_s{int(row['seed'])}_p{int(row['sample'])}_c{cidx}.sdf",
                )
                out_json_rel = (
                    f"multicopy_cpu/test_86_locked/{arm}/"
                    f"{row['model']}_{_safe(row['target'])}_s{int(row['seed'])}_p{int(row['sample'])}_copy{cidx}.json"
                )
                tasks.append({
                    "task_kind": "multicopy_cpu",
                    "phase": "test_86_locked",
                    "arm": arm,
                    "model": str(row["model"]),
                    "target": str(row["target"]),
                    "ligand_instance_chain": str(row["ligand_instance_chain"]),
                    "seed": int(row["seed"]),
                    "sample": int(row["sample"]),
                    "n_copies": n_copies,
                    "copy_idx": cidx,
                    "sdf_vm": str(rel_p),
                    "model_pdb_arc": rec_arc,
                    "model_lig_arc": sdf_arc,
                    "ref_rec_arc": gt_rec_arc,
                    "ref_lig_arc": gt_lig_arc,
                    "out_json_rel": out_json_rel,
                    "orig_rmsd": None,
                    "orig_lddt_pli": None,
                    "orig_correct": None,
                })

    manifest_tmp = out_dir / "_per_copy_tasks_tmp.json"
    manifest_tmp.write_text(json.dumps({"n_tasks": len(tasks), "tasks": tasks}, indent=2), encoding="utf-8")

    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(manifest_tmp, arcname="tasks.json")
        for arc, lp in sorted(files_to_pack.items()):
            tf.add(lp, arcname=arc)
    manifest_tmp.unlink()

    mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Packed {len(tasks)} single-copy OST tasks ({len(files_to_pack)} unique files, {mb:.2f} MB) -> {bundle_path}")
    return bundle_path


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


def _run_one_per_copy_task(args_dict: dict[str, Any]) -> dict[str, Any]:
    task = args_dict["task"]
    work_root = Path(args_dict["work_root"])
    json_root = Path(args_dict["json_root"])
    ost_bin = args_dict["ost_bin"]
    amc_flag = args_dict["amc_flag"]

    out_json = json_root / task["out_json_rel"]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ost_bin, "compare-ligand-structures",
        "-m", str(work_root / task["model_pdb_arc"]),
        "-ml", str(work_root / task["model_lig_arc"]),
        "-r", str(work_root / task["ref_rec_arc"]),
        "-rl", str(work_root / task["ref_lig_arc"]),
        "--lddt-pli", "--rmsd",
    ]
    if amc_flag:
        cmd.append(amc_flag)
    cmd.extend(["-o", str(out_json)])

    base_meta = {
        "task_kind": task["task_kind"],
        "phase": task["phase"],
        "arm": task["arm"],
        "model": task["model"],
        "target": task["target"],
        "ligand_instance_chain": task["ligand_instance_chain"],
        "seed": task["seed"],
        "sample": task["sample"],
        "n_copies": task["n_copies"],
        "copy_idx": task["copy_idx"],
        "sdf_vm": task["sdf_vm"],
        "out_json_rel": task["out_json_rel"],
        "orig_rmsd": task["orig_rmsd"],
        "orig_lddt_pli": task["orig_lddt_pli"],
        "orig_correct": task["orig_correct"],
    }

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        return {**base_meta, "ost_status": "ost_timeout", "rmsd": np.nan, "lddt_pli": np.nan, "copy_concordant": False, "correct": False}

    if proc.returncode != 0 or not out_json.is_file():
        return {
            **base_meta,
            "ost_status": f"ost_error:{(proc.stderr or '')[-200:].strip()}",
            "rmsd": np.nan,
            "lddt_pli": np.nan,
            "copy_concordant": False,
            "correct": False,
        }

    data = json.loads(out_json.read_text(encoding="utf-8"))
    parsed = parse_single_copy_ost_json(data)
    return {**base_meta, **parsed}


def score_bundle(bundle_path: Path, out_dir: Path, ost_bin: str = "ost", workers: int | None = None) -> None:
    """Run on Colab: unpack bundle, execute all single-copy OST calls, verify parity, pack JSONs."""
    resolved_ost = shutil.which(ost_bin) or (ost_bin if Path(ost_bin).is_file() else None)
    if not resolved_ost:
        raise RuntimeError(f"OpenStructure binary '{ost_bin}' not found")
    amc_flag = _detect_ost_amc_flag(resolved_ost)
    ver_proc = subprocess.run([resolved_ost, "--version"], capture_output=True, text=True, check=False)
    ost_version = ((ver_proc.stdout or "") + " " + (ver_proc.stderr or "")).strip().splitlines()[0] if (ver_proc.stdout or ver_proc.stderr) else "unknown"

    out_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = out_dir / "_bundle_unpacked"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)
    with tarfile.open(bundle_path, "r:gz") as tf:
        tf.extractall(extract_dir)

    manifest = json.loads((extract_dir / "tasks.json").read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    json_root = out_dir / "per_copy_ost_json"
    if json_root.exists():
        shutil.rmtree(json_root)
    json_root.mkdir(parents=True)

    n_workers = workers or max(1, min(8, os.cpu_count() or 2))
    print(f"[OST PER-COPY] Running {len(tasks)} single-copy calls with {n_workers} workers ({ost_version}, amc={amc_flag})", flush=True)
    t0 = time.perf_counter()
    results = []
    work_items = [
        {"task": t, "work_root": str(extract_dir), "json_root": str(json_root), "ost_bin": resolved_ost, "amc_flag": amc_flag}
        for t in tasks
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_one_per_copy_task, wi) for wi in work_items]
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 200 == 0 or i == len(tasks):
                print(f"  [OST PER-COPY] {i}/{len(tasks)} complete ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(results).sort_values(["task_kind", "phase", "arm"] + POSE_KEY + ["copy_idx"]).reset_index(drop=True)
    df["ost_version"] = ost_version
    df["ost_amc_flag"] = amc_flag or ""

    # Strict single-copy parity check across both dev_310 and test_86_locked
    par = df[df["task_kind"] == "single_copy_parity"].copy()
    max_drmsd = float((par["rmsd"] - par["orig_rmsd"]).abs().max())
    max_dlddt = float((par["lddt_pli"] - par["orig_lddt_pli"]).abs().max())
    exact_acc = bool((par["correct"] == par["orig_correct"]).all())
    all_ok = bool(par["ost_status"].eq("ok").all() and par["copy_concordant"].all())
    print(f"[PARITY] n={len(par)}, all_ok={all_ok}, exact_acc={exact_acc}, max_|dRMSD|={max_drmsd:.8f}, max_|dLDDT|={max_dlddt:.8f}", flush=True)
    if not (all_ok and exact_acc and max_drmsd < 1e-4 and max_dlddt < 1e-4):
        raise RuntimeError(f"Per-copy OST parity failed: all_ok={all_ok}, exact_acc={exact_acc}, max_drmsd={max_drmsd}, max_dlddt={max_dlddt}")

    # Assert zero chimeric mismatches on single-SDF calls
    non_conc = int((df["ost_status"] == "chimeric_copy_mismatch").sum())
    assert non_conc == 0, f"Unexpected chimeric mismatch in single-SDF call: {non_conc}"

    csv_path = out_dir / "per_copy_ost_scores.csv"
    df.to_csv(csv_path, index=False)

    json_tar = out_dir / "per_copy_ost_json.tar.gz"
    with tarfile.open(json_tar, "w:gz") as tf:
        tf.add(json_root, arcname="per_copy_ost_json")

    meta = {
        "ost_version": ost_version,
        "ost_amc_flag": amc_flag,
        "n_tasks_total": len(df),
        "n_single_copy_parity": len(par),
        "parity_all_ok": all_ok,
        "parity_exact_correct_match": exact_acc,
        "parity_max_abs_drmsd": round(max_drmsd, 8),
        "parity_max_abs_dlddt": round(max_dlddt, 8),
        "n_multicopy_gpu_calls": int((df["task_kind"] == "multicopy_gpu").sum()),
        "n_multicopy_cpu_calls": int((df["task_kind"] == "multicopy_cpu").sum()),
        "n_chimeric_single_sdf_mismatches": non_conc,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "per_copy_ost_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Saved {csv_path}, {json_tar}, and per_copy_ost_meta.json")


def _infer_copy_idx(label: str | float | None, n_copies: int = 10) -> int:
    if not isinstance(label, str) or not label:
        return 0
    m = re.search(r"copy_?(\d+)", label)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < n_copies:
            return idx
    return 0


def _score_pb_redock_batch(tasks: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    if not tasks:
        return {}
    from posebusters import PoseBusters
    buster = PoseBusters(config="redock")
    out = {}
    skip_keys = {"rmsd_≤_2å", "rmsd_<=_2a"}
    for t in tasks:
        row = buster.bust([t["lig_sdf"]], t["ref_lig"], t["rec_pdb"]).iloc[0].to_dict()
        bool_cols = {
            k: bool(v) for k, v in row.items()
            if isinstance(v, (bool, np.bool_)) and k.lower() not in skip_keys and "rmsd" not in k.lower()
        }
        out[t["row_idx"]] = {
            "pb_status": "ok",
            "pb_config": "redock",
            "pb_all_pass": all(bool_cols.values()) if bool_cols else False,
            "pb_pass_count": sum(bool_cols.values()),
            "pb_total_checks": len(bool_cols),
            "pb_no_clashes": bool_cols.get("minimum_distance_to_protein"),
            "pb_bond_lengths": bool_cols.get("bond_lengths"),
            "pb_bond_angles": bool_cols.get("bond_angles"),
            "pb_internal_energy": bool_cols.get("internal_energy"),
            "pb_chirality": bool_cols.get("tetrahedral_chirality"),
            "pb_double_bond_stereo": bool_cols.get("double_bond_stereochemistry"),
        }
    return out


def fix_cpu_parity_copy_indices(proj_dir: Path = PROJ_DIR) -> int:
    """Fix Sol 6.2 F6: 18 stale assigned_copy_idx=0 entries on untouched_parity_check rows."""
    out_dir = proj_dir / "work" / "jcim_manuscript"
    csv_path = out_dir / "cpu_baselines_ost_scores.csv"
    df = pd.read_csv(csv_path)
    man = json.loads((out_dir / "cpu_baselines_sdfs" / "manifest.json").read_text(encoding="utf-8"))
    ncopies_map = {
        (r["model"], r["target"], r["ligand_instance_chain"], int(r["seed"]), int(r["sample"])): int(r["n_copies"])
        for r in man["rows"]
    }
    fixed = 0
    for idx, r in df.iterrows():
        key = (str(r["model"]), str(r["target"]), str(r["ligand_instance_chain"]), int(r["seed"]), int(r["sample"]))
        nc = ncopies_map.get(key, 1)
        true_c = _infer_copy_idx(r.get("ost_model_ligand"), n_copies=nc)
        if int(r["assigned_copy_idx"]) != true_c:
            df.at[idx, "assigned_copy_idx"] = true_c
            fixed += 1
    df.to_csv(csv_path, index=False)
    print(f"[F6] Fixed {fixed} stale assigned_copy_idx entries in {csv_path.name}")
    return fixed


def apply_v62_single_copy_paired(proj_dir: Path = PROJ_DIR) -> None:
    """
    Build Protocol v6.2 Single-Copy Paired tables across `dev_310`, `test_86_locked`, and `cpu_baselines`,
    preserving frozen v6 files untouched. Also audits every chimeric row and builds the matched
    same-physical-copy trajectory sensitivity table.
    """
    out_dir = proj_dir / "work" / "jcim_manuscript"
    pc_csv = out_dir / "per_copy_ost_scores.csv"
    json_tar = out_dir / "per_copy_ost_json.tar.gz"
    json_root = out_dir / "per_copy_ost_json"

    if json_tar.is_file():
        if json_root.exists():
            shutil.rmtree(json_root)
        with tarfile.open(json_tar, "r:gz") as tf:
            tf.extractall(out_dir)

    # Hash every raw per-copy OST JSON for F6 provenance
    json_hashes = {}
    if json_root.is_dir():
        for jp in sorted(json_root.rglob("*.json")):
            json_hashes[jp.relative_to(out_dir).as_posix()] = sha256_file(jp)
        (out_dir / "per_copy_ost_json_sha256.json").write_text(
            json.dumps({"total_files": len(json_hashes), "sha256": json_hashes}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(f"[OK] Archived & hashed {len(json_hashes)} raw per-copy OST JSONs in {json_root.name}")

    # Fix F6 stale parity copy indices in original cpu_baselines_ost_scores.csv
    fix_cpu_parity_copy_indices(proj_dir)

    pc_df = pd.read_csv(pc_csv)
    mc_gpu = pc_df[pc_df["task_kind"] == "multicopy_gpu"].copy()
    mc_cpu = pc_df[pc_df["task_kind"] == "multicopy_cpu"].copy()

    # Index per-copy records by (phase, arm, model, target, ligand_instance_chain, seed, sample)
    gpu_groups: dict[tuple, list[dict[str, Any]]] = {}
    for _, r in mc_gpu.iterrows():
        k = (str(r["phase"]), str(r["arm"]), str(r["model"]), str(r["target"]), str(r["ligand_instance_chain"]), int(r["seed"]), int(r["sample"]))
        gpu_groups.setdefault(k, []).append(r.to_dict())

    cpu_groups: dict[tuple, list[dict[str, Any]]] = {}
    for _, r in mc_cpu.iterrows():
        k = (str(r["arm"]), str(r["model"]), str(r["target"]), str(r["ligand_instance_chain"]), int(r["seed"]), int(r["sample"]))
        cpu_groups.setdefault(k, []).append(r.to_dict())

    chimera_audit_rows: list[dict[str, Any]] = []
    phase_summaries: dict[str, Any] = {}
    v62_dfs: dict[str, pd.DataFrame] = {}

    # 1. Process GPU phases (dev_310 and test_86_locked)
    for phase in ("dev_310", "test_86_locked"):
        v61_path = out_dir / f"scored_results_{phase}_v61_multicopy_fixed.csv"
        df = pd.read_csv(v61_path)
        log_map = load_refinement_log_map(proj_dir, phase)

        pb_tasks: list[dict[str, Any]] = []
        n_mc_rows = 0
        n_chimeric_detected = 0
        n_correct_flips = 0
        n_joint_flips = 0
        n_copy_idx_changes = 0

        for ridx, r in df.iterrows():
            if str(r.get("ost_status")) != "ok":
                continue
            k = (phase, str(r["arm"]), str(r["model"]), str(r["target"]), str(r["ligand_instance_chain"]), int(r["seed"]), int(r["sample"]))
            if k not in gpu_groups:
                continue
            n_mc_rows += 1
            recs = gpu_groups[k]
            sel = select_paired_single_copy(recs, rule="rmsd_min_paired_copy")
            old_rmsd = float(r["rmsd"])
            old_lddt = float(r["lddt_pli"])
            old_correct = bool(r["correct"])
            old_pb = bool(r["pb_all_pass"]) if pd.notna(r["pb_all_pass"]) else False
            old_cidx = int(r["assigned_copy_idx"])

            new_cidx = int(sel["selected_copy_idx"])
            new_rmsd = float(sel["rmsd"])
            new_lddt = float(sel["lddt_pli"])
            new_correct = bool(sel["correct"])

            # Detect whether old multi-copy OST was chimeric (lddt differed from selected copy's paired lddt by > 1e-5)
            is_chimeric = abs(old_lddt - new_lddt) > 1e-5 or abs(old_rmsd - new_rmsd) > 1e-5
            if is_chimeric:
                n_chimeric_detected += 1

            # Update RMSD, LDDT-PLI, correct strictly from paired single copy c*
            df.at[ridx, "rmsd"] = new_rmsd
            df.at[ridx, "lddt_pli"] = new_lddt
            df.at[ridx, "correct"] = new_correct
            df.at[ridx, "assigned_copy_idx"] = new_cidx
            if sel.get("selected_sdf_vm"):
                df.at[ridx, "ligand_sdf"] = sel["selected_sdf_vm"]
                df.at[ridx, "ost_model_ligand"] = sel["selected_sdf_vm"]

            if new_cidx != old_cidx:
                n_copy_idx_changes += 1
                rec = log_map.get(k[1:] + (), {})
                # key in log_map is (model, target, lic, seed, sample, arm)
                rec = log_map.get((str(r["model"]), str(r["target"]), str(r["ligand_instance_chain"]), int(r["seed"]), int(r["sample"]), str(r["arm"])), {})
                csm = rec.get("copy_strain_metrics")
                if isinstance(csm, list) and new_cidx < len(csm) and isinstance(csm[new_cidx], dict):
                    for sk, sv in csm[new_cidx].items():
                        if sk in df.columns:
                            df.at[ridx, sk] = sv
                lig_local = map_vm_path(sel["selected_sdf_vm"], proj_dir)
                rec_local = map_vm_path(r["receptor_pdb"], proj_dir)
                _, ref_lig = find_gt_files(proj_dir, phase, str(r["target"]), str(r["ligand_instance_chain"]))
                pb_tasks.append({
                    "row_idx": int(ridx),
                    "lig_sdf": str(lig_local),
                    "rec_pdb": str(rec_local),
                    "ref_lig": str(ref_lig),
                })

            if old_correct != new_correct:
                n_correct_flips += 1

            if is_chimeric or (old_correct != new_correct) or (new_cidx != old_cidx):
                chimera_audit_rows.append({
                    "phase": phase,
                    "arm": str(r["arm"]),
                    "model": str(r["model"]),
                    "target": str(r["target"]),
                    "ligand_instance_chain": str(r["ligand_instance_chain"]),
                    "seed": int(r["seed"]),
                    "sample": int(r["sample"]),
                    "n_copies": len(recs),
                    "old_assigned_copy_idx": old_cidx,
                    "new_paired_copy_idx": new_cidx,
                    "old_rmsd": round(old_rmsd, 6),
                    "new_rmsd": round(new_rmsd, 6),
                    "old_lddt_pli": round(old_lddt, 6),
                    "new_lddt_pli": round(new_lddt, 6),
                    "old_correct": old_correct,
                    "new_correct": new_correct,
                    "any_single_copy_correct": bool(sel["any_single_copy_correct"]),
                    "best_correct_copy_idx": sel["best_correct_copy_idx"],
                    "old_pb_redock": old_pb,
                    "correct_flipped": old_correct != new_correct,
                    "is_chimeric": is_chimeric,
                })

        if pb_tasks:
            pb_res = _score_pb_redock_batch(pb_tasks)
            for ridx, pbd in pb_res.items():
                for pk, pv in pbd.items():
                    df.at[ridx, pk] = pv

        # Count joint flips after any PB updates
        v61_orig = pd.read_csv(v61_path)
        old_j = v61_orig["correct"].astype("boolean").fillna(False).astype(bool) & v61_orig["pb_all_pass"].astype("boolean").fillna(False).astype(bool)
        new_j = df["correct"].astype("boolean").fillna(False).astype(bool) & df["pb_all_pass"].astype("boolean").fillna(False).astype(bool)
        n_joint_flips = int((old_j != new_j).sum())

        out_csv = out_dir / f"scored_results_{phase}_v62_single_copy_paired.csv"
        df.to_csv(out_csv, index=False)
        v62_dfs[phase] = df
        phase_summaries[phase] = {
            "total_rows": len(df),
            "multicopy_scored_rows": n_mc_rows,
            "chimeric_rows_detected": n_chimeric_detected,
            "copy_idx_changes_vs_v61": n_copy_idx_changes,
            "raw_correct_flips_vs_v61": n_correct_flips,
            "joint_redock_flips_vs_v61": n_joint_flips,
            "output_csv": out_csv.name,
        }
        print(f"[v6.2 {phase}] mc_rows={n_mc_rows}, chimeric={n_chimeric_detected}, copy_changes={n_copy_idx_changes}, raw_flips={n_correct_flips}, joint_flips={n_joint_flips} -> {out_csv.name}")

    # 2. Process CPU baselines (`cpu_baselines_ost_scores.csv` -> `cpu_baselines_ost_scores_v62_single_copy_paired.csv`)
    cpu_df = pd.read_csv(out_dir / "cpu_baselines_ost_scores.csv")
    test_u_v62 = v62_dfs["test_86_locked"]
    test_u_v62 = test_u_v62[test_u_v62["arm"] == "untouched"].set_index(POSE_KEY)

    cpu_chimeric = 0
    cpu_flips = 0
    for ridx, r in cpu_df.iterrows():
        arm = str(r["arm"])
        pkey = (str(r["model"]), str(r["target"]), str(r["ligand_instance_chain"]), int(r["seed"]), int(r["sample"]))
        if arm == "untouched_parity_check":
            # Sync untouched parity row with v6.2 untouched paired single copy
            u_row = test_u_v62.loc[pkey]
            cpu_df.at[ridx, "rmsd"] = float(u_row["rmsd"])
            cpu_df.at[ridx, "lddt_pli"] = float(u_row["lddt_pli"])
            cpu_df.at[ridx, "correct"] = bool(u_row["correct"])
            cpu_df.at[ridx, "assigned_copy_idx"] = int(u_row["assigned_copy_idx"])
            cpu_df.at[ridx, "orig_untouched_rmsd"] = float(u_row["rmsd"])
            cpu_df.at[ridx, "orig_untouched_lddt_pli"] = float(u_row["lddt_pli"])
            cpu_df.at[ridx, "orig_untouched_correct"] = bool(u_row["correct"])
            continue
        k = (arm, *pkey)
        if k not in cpu_groups:
            continue
        recs = cpu_groups[k]
        sel = select_paired_single_copy(recs, rule="rmsd_min_paired_copy")
        old_rmsd = float(r["rmsd"])
        old_lddt = float(r["lddt_pli"])
        old_correct = bool(r["correct"])
        old_cidx = int(r["assigned_copy_idx"])
        new_rmsd = float(sel["rmsd"])
        new_lddt = float(sel["lddt_pli"])
        new_correct = bool(sel["correct"])
        new_cidx = int(sel["selected_copy_idx"])

        is_chim = abs(old_lddt - new_lddt) > 1e-5 or abs(old_rmsd - new_rmsd) > 1e-5
        if is_chim:
            cpu_chimeric += 1
        if old_correct != new_correct:
            cpu_flips += 1

        cpu_df.at[ridx, "rmsd"] = new_rmsd
        cpu_df.at[ridx, "lddt_pli"] = new_lddt
        cpu_df.at[ridx, "correct"] = new_correct
        cpu_df.at[ridx, "assigned_copy_idx"] = new_cidx
        if sel.get("selected_sdf_vm"):
            cpu_df.at[ridx, "ost_model_ligand"] = sel["selected_sdf_vm"]

        if is_chim or (old_correct != new_correct) or (new_cidx != old_cidx):
            chimera_audit_rows.append({
                "phase": "test_86_locked_cpu",
                "arm": arm,
                "model": pkey[0],
                "target": pkey[1],
                "ligand_instance_chain": pkey[2],
                "seed": pkey[3],
                "sample": pkey[4],
                "n_copies": len(recs),
                "old_assigned_copy_idx": old_cidx,
                "new_paired_copy_idx": new_cidx,
                "old_rmsd": round(old_rmsd, 6),
                "new_rmsd": round(new_rmsd, 6),
                "old_lddt_pli": round(old_lddt, 6),
                "new_lddt_pli": round(new_lddt, 6),
                "old_correct": old_correct,
                "new_correct": new_correct,
                "any_single_copy_correct": bool(sel["any_single_copy_correct"]),
                "best_correct_copy_idx": sel["best_correct_copy_idx"],
                "old_pb_redock": None,
                "correct_flipped": old_correct != new_correct,
                "is_chimeric": is_chim,
            })

    cpu_v62_path = out_dir / "cpu_baselines_ost_scores_v62_single_copy_paired.csv"
    cpu_df.to_csv(cpu_v62_path, index=False)
    phase_summaries["test_86_locked_cpu"] = {
        "total_rows": len(cpu_df),
        "chimeric_rows_detected": cpu_chimeric,
        "raw_correct_flips_vs_v61": cpu_flips,
        "output_csv": cpu_v62_path.name,
    }
    print(f"[v6.2 cpu_baselines] chimeric={cpu_chimeric}, raw_flips={cpu_flips} -> {cpu_v62_path.name}")

    # 3. Check dev_310 clean-pocket gate selection tiebreak under v6.2
    from rescore_multicopy_erratum import check_dev_gate_selection_sensitivity
    dev_gate_v62 = check_dev_gate_selection_sensitivity(v62_dfs["dev_310"])

    # 4. Save chimera audit table & summary
    chim_df = pd.DataFrame(chimera_audit_rows).sort_values(["phase", "arm", "model", "target"]).reset_index(drop=True)
    chim_df.to_csv(out_dir / "single_copy_chimera_audit.csv", index=False)

    summary = {
        "protocol_id": "Protocol_v6.2_SingleCopy_Paired_Endpoint",
        "selection_rule": "rmsd_min_paired_copy: argmin_c (rmsd_c, -lddt_pli_c, copy_idx) with 1e-9 A tie bucket",
        "phases": phase_summaries,
        "dev_gate_selection_sensitivity_v62": dev_gate_v62,
        "raw_correct_flips_preview": chim_df[chim_df["correct_flipped"]].to_dict(orient="records"),
    }
    (out_dir / "single_copy_chimera_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 5. Same-physical-copy trajectory sensitivity on test_86_locked (holds candidate arm on untouched's c_base*)
    build_same_copy_trajectory_sensitivity(proj_dir, v62_dfs["test_86_locked"], cpu_df, gpu_groups, cpu_groups)

    print("\n=== RAW CORRECT FLIPS UNDER SINGLE-COPY PAIRED ENDPOINT (v6.2 vs v6.1) ===")
    flips = chim_df[chim_df["correct_flipped"]]
    if not flips.empty:
        print(flips[["phase", "arm", "model", "target", "old_assigned_copy_idx", "new_paired_copy_idx", "old_rmsd", "new_rmsd", "old_lddt_pli", "new_lddt_pli", "old_correct", "new_correct", "any_single_copy_correct"]].to_string(index=False))
    else:
        print("  (none)")
    print("\n=== DEV CLEAN-POCKET GATE SELECTION UNDER V6.2 ===")
    print(json.dumps(dev_gate_v62, indent=2))


def build_same_copy_trajectory_sensitivity(
    proj_dir: Path,
    test_v62: pd.DataFrame,
    cpu_v62: pd.DataFrame,
    gpu_groups: dict[tuple, list[dict[str, Any]]],
    cpu_groups: dict[tuple, list[dict[str, Any]]],
) -> None:
    """
    Follow the EXACT SAME physical copy `c_base*` selected on `untouched` across all candidate arms
    on `test_86_locked` (GPU tethered classical, GPU tethered AIMNet2, CPU H-only, CPU ligand-only).
    Uses ProcessPoolExecutor for fast PoseBusters evaluation only where needed (switched copies &
    dock-triggered rows), computing exact copy-switch rates and matched-copy sensitivity.
    """
    out_dir = proj_dir / "work" / "jcim_manuscript"
    cpu_man = json.loads((out_dir / "cpu_baselines_sdfs" / "manifest.json").read_text(encoding="utf-8"))
    cpu_man_map = {
        (r["model"], r["target"], r["ligand_instance_chain"], int(r["seed"]), int(r["sample"])): r
        for r in cpu_man["rows"]
    }
    log_map = load_refinement_log_map(proj_dir, "test_86_locked")

    u_df = test_v62[test_v62["arm"] == "untouched"].sort_values(POSE_KEY).reset_index(drop=True)
    gpu_arms = ("classical_mm_pocket_tethered", "pocket_aimnet2_tethered")
    cpu_arms = ("cpu_h_only_mmff94s", "cpu_lig_only_tethered_mmff94s")
    gpu_maps = {a: test_v62[test_v62["arm"] == a].set_index(POSE_KEY) for a in gpu_arms}
    cpu_maps = {a: cpu_v62[cpu_v62["arm"] == a].set_index(POSE_KEY) for a in cpu_arms}

    # First evaluate untouched dock PB in parallel (172 poses, ~15s on 4 workers)
    pb_jobs: dict[tuple, dict[str, Any]] = {}
    for _, u in u_df.iterrows():
        pkey = (str(u["model"]), str(u["target"]), str(u["ligand_instance_chain"]), int(u["seed"]), int(u["sample"]))
        u_rec_local = map_vm_path(u["receptor_pdb"], proj_dir)
        u_lig_local = map_vm_path(u["ligand_sdf"], proj_dir)
        pb_jobs[("u_dock", pkey)] = {"mode": "dock", "lig": str(u_lig_local), "ref": None, "rec": str(u_rec_local)}

    print(f"  [same-copy] Scoring {len(pb_jobs)} untouched dock PB checks...", flush=True)
    u_dock_res = _run_pb_jobs_parallel(pb_jobs)

    # Now queue ONLY switched-copy or triggered-pose candidate PB checks
    cand_pb_jobs: dict[tuple, dict[str, Any]] = {}
    staged: list[dict[str, Any]] = []
    for _, u in u_df.iterrows():
        pkey = (str(u["model"]), str(u["target"]), str(u["ligand_instance_chain"]), int(u["seed"]), int(u["sample"]))
        c_base = int(u["assigned_copy_idx"])
        u_rec_local = map_vm_path(u["receptor_pdb"], proj_dir)
        _, ref_lig = find_gt_files(proj_dir, "test_86_locked", pkey[1], pkey[2])
        u_pb_red = bool(u["pb_all_pass"])
        u_pb_dock = bool(u_dock_res[("u_dock", pkey)])
        n_copies = int(cpu_man_map[pkey]["n_copies"])

        for arm in (*gpu_arms, *cpu_arms):
            if arm in gpu_arms:
                cand = gpu_maps[arm].loc[pkey]
                ok = (str(cand["status"]) == "ok") and bool(cand["converged"]) and (str(cand["ost_status"]) == "ok")
                if not ok:
                    continue
                arm_c = int(cand["assigned_copy_idx"])
                switched = (n_copies > 1) and (arm_c != c_base)
                if switched:
                    recs = gpu_groups[("test_86_locked", arm, *pkey)]
                    mrec = [x for x in recs if int(x["copy_idx"]) == c_base][0]
                    m_rmsd, m_lddt, m_corr = float(mrec["rmsd"]), float(mrec["lddt_pli"]), bool(mrec["correct"])
                    sdfs = (log_map.get((*pkey, arm), {}).get("ligand_sdfs") or [cand["ligand_sdf"]])
                    m_lig = map_vm_path(sdfs[c_base], proj_dir)
                    m_rec = map_vm_path(cand["receptor_pdb"], proj_dir)
                    need_red = True
                else:
                    m_rmsd, m_lddt, m_corr = float(cand["rmsd"]), float(cand["lddt_pli"]), bool(cand["correct"])
                    m_lig = map_vm_path(cand["ligand_sdf"], proj_dir)
                    m_rec = map_vm_path(cand["receptor_pdb"], proj_dir)
                    need_red = False
            else:
                cand = cpu_maps[arm].loc[pkey]
                arm_c = int(cand["assigned_copy_idx"])
                switched = (n_copies > 1) and (arm_c != c_base)
                rel_key = "h_only_sdfs_rel" if arm == "cpu_h_only_mmff94s" else "lig_teth_sdfs_rel"
                m_lig = proj_dir / cpu_man_map[pkey][rel_key][c_base]
                m_rec = u_rec_local
                if switched:
                    recs = cpu_groups[(arm, *pkey)]
                    mrec = [x for x in recs if int(x["copy_idx"]) == c_base][0]
                    m_rmsd, m_lddt, m_corr = float(mrec["rmsd"]), float(mrec["lddt_pli"]), bool(mrec["correct"])
                else:
                    m_rmsd, m_lddt, m_corr = float(cand["rmsd"]), float(cand["lddt_pli"]), bool(cand["correct"])
                need_red = (not u_pb_red) or switched

            if (not u_pb_dock) or switched:
                cand_pb_jobs[("dock", arm, pkey)] = {"mode": "dock", "lig": str(m_lig), "ref": None, "rec": str(m_rec)}
            if need_red:
                cand_pb_jobs[("redock", arm, pkey)] = {"mode": "redock", "lig": str(m_lig), "ref": str(ref_lig), "rec": str(m_rec)}

            staged.append({
                "arm": arm, "pkey": pkey, "n_copies": n_copies, "c_base": c_base, "arm_c": arm_c,
                "switched": switched, "u_rmsd": float(u["rmsd"]), "u_lddt": float(u["lddt_pli"]),
                "u_corr": bool(u["correct"]), "u_pb_red": u_pb_red, "u_pb_dock": u_pb_dock,
                "m_rmsd": m_rmsd, "m_lddt": m_lddt, "m_corr": m_corr,
                "default_pb_red": bool(cand["pb_all_pass"]) if (arm in gpu_arms and not switched) else None,
            })

    print(f"  [same-copy] Scoring {len(cand_pb_jobs)} triggered/switched candidate PB checks...", flush=True)
    cand_pb_res = _run_pb_jobs_parallel(cand_pb_jobs)

    rows = []
    switch_summary: dict[str, dict[str, int]] = {
        a: {"n_multicopy_ok": 0, "n_copy_switched": 0, "matched_copy_raw_rescues": 0, "matched_copy_raw_regressions": 0, "matched_copy_dock_joint_rescues": 0, "matched_copy_redock_joint_rescues": 0}
        for a in (*gpu_arms, *cpu_arms)
    }

    for st in staged:
        arm, pkey = st["arm"], st["pkey"]
        if st["n_copies"] > 1:
            switch_summary[arm]["n_multicopy_ok"] += 1
            if st["switched"]:
                switch_summary[arm]["n_copy_switched"] += 1

        m_pb_dock = cand_pb_res.get(("dock", arm, pkey))
        m_pb_red = cand_pb_res.get(("redock", arm, pkey), st["default_pb_red"])

        if not st["u_pb_dock"]:
            if (not st["u_corr"]) and st["m_corr"]:
                switch_summary[arm]["matched_copy_raw_rescues"] += 1
            if st["u_corr"] and (not st["m_corr"]):
                switch_summary[arm]["matched_copy_raw_regressions"] += 1
            if (not (st["u_corr"] and st["u_pb_dock"])) and (st["m_corr"] and bool(m_pb_dock)):
                switch_summary[arm]["matched_copy_dock_joint_rescues"] += 1
        if not st["u_pb_red"]:
            if (not (st["u_corr"] and st["u_pb_red"])) and (st["m_corr"] and bool(m_pb_red)):
                switch_summary[arm]["matched_copy_redock_joint_rescues"] += 1

        if st["switched"] or (not st["u_pb_dock"]) or (not st["u_pb_red"]):
            rows.append({
                "arm": arm,
                "model": pkey[0],
                "target": pkey[1],
                "ligand_instance_chain": pkey[2],
                "seed": pkey[3],
                "sample": pkey[4],
                "n_copies": st["n_copies"],
                "base_copy_idx": st["c_base"],
                "arm_selected_copy_idx": st["arm_c"],
                "copy_switched": st["switched"],
                "u_rmsd": round(st["u_rmsd"], 6),
                "u_lddt": round(st["u_lddt"], 6),
                "u_correct": st["u_corr"],
                "u_pb_redock": st["u_pb_red"],
                "u_pb_dock": st["u_pb_dock"],
                "matched_rmsd": round(st["m_rmsd"], 6),
                "matched_lddt": round(st["m_lddt"], 6),
                "matched_dRMSD": round(st["m_rmsd"] - st["u_rmsd"], 6),
                "matched_dLDDT": round(st["m_lddt"] - st["u_lddt"], 6),
                "matched_correct": st["m_corr"],
                "matched_pb_redock": m_pb_red,
                "matched_pb_dock": m_pb_dock,
            })

    pd.DataFrame(rows).to_csv(out_dir / "same_copy_trajectory_audit.csv", index=False)
    (out_dir / "same_copy_trajectory_summary.json").write_text(json.dumps(switch_summary, indent=2), encoding="utf-8")
    print("\n=== SAME-PHYSICAL-COPY TRAJECTORY SENSITIVITY (test_86_locked) ===")
    print(json.dumps(switch_summary, indent=2))


_PB_DOCK_W = None
_PB_RED_W = None


def _init_pb_pair():
    global _PB_DOCK_W, _PB_RED_W
    import warnings as _w
    _w.filterwarnings("ignore")
    from posebusters import PoseBusters
    _PB_DOCK_W = PoseBusters(config="dock")
    _PB_RED_W = PoseBusters(config="redock")


def _eval_one_pb_job(item: tuple[Any, dict[str, Any]]) -> tuple[Any, bool]:
    key, job = item
    global _PB_DOCK_W, _PB_RED_W
    if _PB_DOCK_W is None:
        _init_pb_pair()
    buster = _PB_DOCK_W if job["mode"] == "dock" else _PB_RED_W
    res = buster.bust([job["lig"]], job["ref"], job["rec"]).iloc[0]
    skip_keys = {"rmsd_≤_2å", "rmsd_<=_2a"}
    checks = {
        k: bool(v) for k, v in res.items()
        if isinstance(v, (bool, np.bool_)) and k.lower() not in skip_keys and "rmsd" not in k.lower()
    }
    return key, (all(checks.values()) if checks else False)


def _run_pb_jobs_parallel(jobs: dict[Any, dict[str, Any]]) -> dict[Any, bool]:
    if not jobs:
        return {}
    n_workers = max(1, min(4, (os.cpu_count() or 4) - 1))
    out: dict[Any, bool] = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_pb_pair) as ex:
        for k, v in ex.map(_eval_one_pb_job, list(jobs.items())):
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-bundle", action="store_true")
    ap.add_argument("--score-bundle", action="store_true")
    ap.add_argument("--apply-v62", action="store_true")
    ap.add_argument("--bundle", type=Path, default=OUT_DIR / "per_copy_ost_bundle.tar.gz")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--ost-bin", default="ost")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    if args.prepare_bundle:
        prepare_bundle(PROJ_DIR)
    if args.score_bundle:
        score_bundle(args.bundle, args.out_dir, ost_bin=args.ost_bin, workers=args.workers)
    if args.apply_v62:
        apply_v62_single_copy_paired(PROJ_DIR)


if __name__ == "__main__":
    main()
