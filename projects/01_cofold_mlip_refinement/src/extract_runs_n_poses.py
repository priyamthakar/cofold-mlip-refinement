"""
Streaming extractor for Runs N' Poses v6 (Zenodo 10.5281/zenodo.18366081).

Extracts ONLY the Boltz-2 and Protenix .cif coordinates (and crystal ground_truth)
for the requested phase ('pilot_dev40', 'dev_310', or 'test_86_locked').
Never extracts AlphaFold 3 files and never touches the 86-target test split
unless --unlock-test is explicitly passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

import pandas as pd
import requests

ZENODO_BASE = "https://zenodo.org/api/records/18366081/files"
GROUND_TRUTH_MD5 = "73fa5378ed7a8e6b94f3b0d6eba8c70e"
SIMILARITY_MD5 = "eeac5530410568f91ff3a4cdd5756e56"

PROJ_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJ_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data" / "runs_n_poses_v6"
POSE_STUDY_DIR = REPO_ROOT / "analysis" / "pose_study"
MODELS = ("boltz2", "protenix")
POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]
PRIMARY_ARMS = (
    "untouched",
    "classical_mm",
    "classical_mm_pocket",
    "classical_mm_pocket_tethered",
    "mlmm_aimnet2_pocket",
    "pocket_aimnet2",
    "pocket_aimnet2_tethered",
)
CLEAN_POCKET_CLASSES = ("clean_organic", "homomultimer_clean")
SPECIAL_POCKET_CLASSES = ("metal_cofactor", "organic_cofactor")
VALID_POCKET_POLICIES = (
    "run_all_620_primary_clean",
    "clean_only_408",
)
DEFAULT_POCKET_POLICY = "run_all_620_primary_clean"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locked_split() -> tuple[pd.DataFrame, dict]:
    path = POSE_STUDY_DIR / "split.csv"
    lock = json.loads((POSE_STUDY_DIR / "split_lock.json").read_text(encoding="utf-8"))
    if sha256_file(path) != lock["split_sha256"]:
        raise ValueError("Split checksum does not match the registered split")
    split = pd.read_csv(path)
    if not split["target"].is_unique or split.groupby("split").size().to_dict() != lock["counts"]:
        raise ValueError("Invalid locked split membership")
    return split, lock


def join_predictions(predictions: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    """Keep the registered ligand and seed, before choosing a sample."""
    keys = ["target", "ligand_instance_chain", "seed"]
    matched = predictions.merge(selection[keys], on=keys, validate="many_to_one").drop_duplicates()
    counts = matched.groupby(keys)["sample"].agg(set)
    if len(counts) != len(selection) or not counts.eq(set(range(5))).all() or matched.duplicated(keys + ["sample"]).any():
        raise ValueError("Incomplete or conflicting released poses for a locked ligand and seed")
    return matched


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_download(fname: str, expected_md5: str, max_retries: int = 5) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / fname
    if out.exists() and md5_file(out) == expected_md5:
        print(f"[OK] Cached & verified: {out.name}")
        return out
    part = DATA_DIR / f"{fname}.part"
    url = f"{ZENODO_BASE}/{fname}/content"
    for attempt in range(1, max_retries + 1):
        resume_pos = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={resume_pos}-"} if resume_pos > 0 else {}
        print(f"[DL] {fname} (attempt {attempt}/{max_retries}, resume={resume_pos/1e6:.1f} MB)...", flush=True)
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                mode = "ab" if (resume_pos > 0 and r.status_code == 206) else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            break
        except Exception as exc:
            print(f"  [WARN] download interrupted: {exc}", flush=True)
            if attempt == max_retries:
                raise
    got = md5_file(part)
    if got != expected_md5:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {fname}: got {got}, expected {expected_md5}")
    part.replace(out)
    print(f"[OK] Verified {fname} (md5={got})")
    return out


def load_manifest(phase: str, top_only: bool, unlock_test: bool) -> pd.DataFrame:
    split, lock = locked_split()
    if phase in ("pilot_dev40", "smoke_dev"):
        p = pd.read_csv(PROJ_DIR / "pilot_targets_dev40.csv")
        if phase == "smoke_dev":
            p = p.head(1)
        dev = split.loc[split["split"].eq("development")]
        if p["target"].nunique() != (1 if phase == "smoke_dev" else 40):
            raise ValueError("Unexpected number of pilot targets")
        rows = []
        for _, r in p.iterrows():
            for model in MODELS:
                rows.append({
                    "model": model,
                    "target": r["target"],
                    "seed": int(r[f"seed_{model}"]),
                    "sample": int(r[f"sample_{model}"]),
                    "ligand_instance_chain": r["ligand_instance_chain"],
                })
        result = pd.DataFrame(rows)
        for model in MODELS:
            model_poses = result.loc[result["model"].eq(model)]
            ids = ["target", "ligand_instance_chain", "seed"]
            expected = dev.rename(columns={f"{model}_seed": "seed"})[ids]
            native = pd.read_csv(POSE_STUDY_DIR / f"{model}_development_poses.csv")
            top = native.sort_values(["ranking_score", "sample"], ascending=[False, True]).drop_duplicates("target")
            if len(model_poses.merge(expected, on=ids)) != len(p) or len(model_poses.merge(top, on=ids + ["sample"])) != len(p):
                raise ValueError(f"Pilot selection does not match the registered development poses for {model}")
        return result

    if phase == "dev_310":
        rows = []
        dev = split.loc[split["split"].eq("development")]
        for model in MODELS:
            df = pd.read_csv(POSE_STUDY_DIR / f"{model}_development_poses.csv")
            df = join_predictions(df, dev.rename(columns={f"{model}_seed": "seed"}))
            if top_only:
                df = df.sort_values(["ranking_score", "sample"], ascending=[False, True]).drop_duplicates("target")
            for _, r in df.iterrows():
                rows.append({
                    "model": model,
                    "target": r["target"],
                    "seed": int(r["seed"]),
                    "sample": int(r["sample"]),
                    "ligand_instance_chain": r["ligand_instance_chain"],
                })
        return pd.DataFrame(rows)

    if phase == "test_86_locked":
        if not unlock_test:
            raise PermissionError(
                "Refusing to extract locked 86-target test split without --unlock-test. "
                "Freeze your refinement protocol on dev_310 first!"
            )
        test_sp = split.loc[split["split"].eq("test")]
        rows = []
        source = DATA_DIR / "predictions.tar.gz"
        if md5_file(source) != lock["source_md5"][source.name]:
            raise ValueError("Released prediction table archive checksum mismatch")
        with tarfile.open(source, "r:gz") as tf:
            for model in MODELS:
                columns = ["target", "ligand_instance_chain", "seed", "sample", "ranking_score"]
                with tf.extractfile(f"predictions/{model}.csv") as member:
                    df = pd.read_csv(member, usecols=columns)
                merged = join_predictions(df, test_sp.rename(columns={f"{model}_seed": "seed"}))
                if top_only:
                    merged = merged.sort_values(["ranking_score", "sample"], ascending=[False, True]).drop_duplicates("target")
                for _, r in merged.iterrows():
                    rows.append({
                        "model": model,
                        "target": r["target"],
                        "seed": int(r["seed"]),
                        "sample": int(r["sample"]),
                        "ligand_instance_chain": r["ligand_instance_chain"],
                    })
        return pd.DataFrame(rows)

    raise ValueError(f"Unknown phase: {phase}")


def extract_ground_truth(targets: set[str], out_dir: Path, required_pairs: list[tuple[str, str]] | None = None) -> int:
    gt_out = out_dir / "ground_truth"
    gt_out.mkdir(parents=True, exist_ok=True)
    if required_pairs:
        all_present = all(
            (gt_out / t / "receptor.cif").is_file()
            and (gt_out / t / "ligand_files" / f"{lc}.sdf").is_file()
            for t, lc in required_pairs
        )
        if all_present:
            print(f"[OK] All {len(required_pairs)} ground-truth receptor/ligand pairs already present in {gt_out}; skipping download.")
            return len(required_pairs)

    gt_tar = ensure_download("ground_truth.tar.gz", GROUND_TRUTH_MD5)
    gt_root_resolved = gt_out.resolve()
    extracted = 0
    with tarfile.open(gt_tar, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = Path(m.name).parts
            matched_target = next((t for t in targets if t in parts), None)
            if not matched_target:
                continue
            idx_t = parts.index(matched_target)
            sub_rel = Path(*parts[idx_t + 1 :])
            rel = (gt_out / matched_target / sub_rel).resolve()
            if not rel.is_relative_to(gt_root_resolved):
                raise ValueError(f"Unsafe archive path outside ground_truth: {m.name}")
            rel.parent.mkdir(parents=True, exist_ok=True)
            if not rel.is_file() or rel.stat().st_size != m.size:
                src = tf.extractfile(m)
                if src is not None:
                    part = rel.with_suffix(rel.suffix + ".part")
                    part.write_bytes(src.read())
                    part.replace(rel)
            extracted += 1
    print(f"[OK] Extracted {extracted} ground-truth files into {gt_out}")
    return extracted


def extract_predictions(manifest: pd.DataFrame, out_dir: Path, local_tar: Path | None) -> int:
    wanted: dict[tuple[str, str, str], Path] = {}
    pred_out = out_dir / "predictions"
    for _, r in manifest.iterrows():
        fname = f"seed-{r['seed']}_sample-{r['sample']}.cif"
        dest = pred_out / r["model"] / r["target"] / fname
        if not dest.is_file() or not dest.stat().st_size:
            wanted[(r["model"], r["target"], fname)] = dest

    if not wanted:
        print("[OK] All requested prediction .cif files already extracted!")
        return 0

    print(f"[RUN] Extracting {len(wanted)} Boltz-2/Protenix .cif files (strictly skipping AF3)...")
    extracted = 0

    def process_tar(tf: tarfile.TarFile):
        nonlocal extracted
        for m in tf:
            if not m.isfile() or not m.name.endswith(".cif"):
                continue
            parts = Path(m.name).parts
            if len(parts) < 3:
                continue
            model, target, fname = parts[-3], parts[-2], parts[-1]
            protenix = re.fullmatch(r"(.+)_seed_(\d+)_sample_(\d+)\.cif", fname)
            if len(parts) >= 5 and parts[-5] == "protenix" and protenix and parts[-4] == protenix[1]:
                model, target, fname = "protenix", protenix[1], f"seed-{protenix[2]}_sample-{protenix[3]}.cif"
            if model not in MODELS:
                continue
            key = (model, target, fname)
            dest = wanted.pop(key, None)
            if dest is None:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is not None:
                part = dest.with_suffix(".cif.part")
                part.write_bytes(src.read())
                part.replace(dest)
                extracted += 1
                if extracted % 20 == 0 or not wanted:
                    print(f"  extracted {extracted}, {len(wanted)} remaining", flush=True)
            else:
                wanted[key] = dest
            if not wanted:
                break

    if local_tar and local_tar.exists():
        print(f"  Reading local archive: {local_tar}")
        with tarfile.open(local_tar, "r:gz") as tf:
            process_tar(tf)
    else:
        url = f"{ZENODO_BASE}/prediction_files.tar.gz/content"
        print("  Streaming directly from Zenodo (0 GB temp tarball on disk)...")
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            r.raw.decode_content = False
            with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
                process_tar(tf)

    if wanted:
        raise FileNotFoundError(f"Missing {len(wanted)} predicted poses, including {next(iter(wanted))}")
    print(f"[OK] Extracted {extracted} prediction .cif files into {pred_out}")
    return extracted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke_dev", "pilot_dev40", "dev_310", "test_86_locked"], default="pilot_dev40")
    ap.add_argument("--all-5-samples", action="store_true", help="Extract all 5 samples per seed instead of top-1 only")
    ap.add_argument("--local-tar", type=Path, default=None, help="Optional path to already-downloaded prediction_files.tar.gz")
    ap.add_argument("--unlock-test", action="store_true", help="Explicitly unlock the 86-target test split after freezing protocol")
    args = ap.parse_args()

    if args.phase == "test_86_locked":
        from gate_and_figures import verify_frozen_gate
        verify_frozen_gate(PROJ_DIR / "work/dev_310/frozen_gate_config.json")
    out_dir = PROJ_DIR / "work" / args.phase
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.phase, top_only=not args.all_5_samples, unlock_test=args.unlock_test)
    if manifest.empty or manifest.duplicated(POSE_KEY).any():
        raise ValueError("Pose manifest is empty or contains duplicate keys")
    req_pairs = list(manifest[["target", "ligand_instance_chain"]].drop_duplicates().itertuples(index=False, name=None))
    extract_ground_truth(set(manifest["target"]), out_dir, required_pairs=req_pairs)
    for row in manifest.itertuples(index=False):
        target_dir = out_dir / "ground_truth" / row.target
        for path in (target_dir / "receptor.cif", target_dir / "ligand_files" / f"{row.ligand_instance_chain}.sdf"):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
    extract_predictions(manifest, out_dir, args.local_tar)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    print(f"[OK] Phase={args.phase}: {len(manifest)} pose entries across {manifest['target'].nunique()} targets")


if __name__ == "__main__":
    main()
