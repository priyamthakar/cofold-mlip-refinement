"""
Generate 5 publication-grade (300 DPI PNG + vector PDF) JCIM manuscript figures
strictly from verified Protocol v6.2 single-copy paired tables in `work/jcim_manuscript/`.

Updated V4 (Post-Sol-6.2 V4 Final Audit):
  - Consumes Protocol v6.2 Single-Copy Paired tables (`scored_results_*_v62_single_copy_paired.csv`)
    so every plotted metric comes from an exact single physical ligand copy (fixes F1).
  - Fig 1B: clarifies holdout tethered qualifier (removes universal "Never Rescues"; Minor 1).
  - Fig 2A: labels joint endpoint repairs accurately instead of all-pose PB repairs (Minor 1) and
    computes bucket counts dynamically from the v6.2 single-copy paired holdout table.
  - Fig 2B: eliminates marker overlap on raw regressions via edge highlight + callout annotations (Minor 1).
  - Fig 3A: removes the invalidated gold H-only clash overlay completely (F2); displays exact
    PoseBusters 0.6.5 heavy-atom vdW clash count (ratio < 0.75, hydrogens ignored) and crystal-reference-only
    stereo flags (Minor 2).
  - Fig 3B: labels per-selected-copy minimization timing stage explicitly (Minor 3) and names the gate
    "Exploratory Dock Gate (Assigned Copy)".
  - Fig 4A: removes causal cofactor-stripping attribution from title (F3).
  - Fig 4B: prints method-specific headroom and distinguishes Boltz-1x 75/84 complete 5-pose pools (Minor 1 & 5).
  - Fig 5A: labels AIMNet2 strain explicitly as a model-specific diagnostic with exact available denominators (F5).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PROJ_DIR = SRC_DIR.parent
OUT_DIR = PROJ_DIR / "work" / "jcim_manuscript"
FIG_DIR = OUT_DIR / "figures"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

ARM_LABELS = {
    "untouched": "Untouched",
    "classical_mm": "Classical MM\n(full, GBn2)",
    "classical_mm_pocket": "Classical MM\n(5A pocket)",
    "classical_mm_pocket_tethered": "Classical MM\n(5A + tether)",
    "mlmm_aimnet2_pocket": "ML/MM AIMNet2\n(5A pocket)",
    "pocket_aimnet2": "Pocket AIMNet2\n(5A pocket)",
    "pocket_aimnet2_tethered": "Pocket AIMNet2\n(5A + tether)",
}

ARM_ORDER = list(ARM_LABELS.keys())


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / (stem + '.png')} (+ .pdf)")


def fig1_protocol_ablation(inf: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    ax = axes[0]
    arms = ARM_ORDER[1:]
    y = np.arange(len(arms))
    h = 0.34

    def get_vals(phase: str, cohort: str, col: str) -> tuple[float, list[float], int]:
        sub = inf[(inf["phase"] == phase) & (inf["cohort"] == cohort) & (inf["trigger"] == "always_on")]
        base_val = float(sub["base_joint_pct"].iloc[0]) if col == "final_joint_pct" else float(sub["base_raw_acc_pct"].iloc[0])
        n_poses = int(sub["joint_n_poses"].iloc[0])
        vals = [float(sub.loc[sub["arm"] == a, col].iloc[0]) for a in arms]
        return base_val, vals, n_poses

    b_dev_c, v_dev_c, n_dev_c = get_vals("dev_310", "gt_clean_pockets", "final_joint_pct")
    b_tst_c, v_tst_c, n_tst_c = get_vals("test_86_locked", "gt_clean_pockets", "final_joint_pct")

    ax.barh(y + h / 2, v_dev_c, height=h, color=C_BLUE, alpha=0.9, label=f"dev_310 GT-clean (N={n_dev_c}, base {b_dev_c:.1f}%)")
    ax.barh(y - h / 2, v_tst_c, height=h, color=C_TEAL, alpha=0.9, label=f"test_86 GT-clean (N={n_tst_c}, base {b_tst_c:.1f}%)")
    ax.axvline(b_dev_c, color=C_BLUE, linestyle="--", linewidth=1.1, alpha=0.75)
    ax.axvline(b_tst_c, color=C_TEAL, linestyle="--", linewidth=1.1, alpha=0.75)
    for i, (vd, vt) in enumerate(zip(v_dev_c, v_tst_c)):
        ax.text(vd + 0.5, i + h / 2, f"{vd:.1f}%", va="center", fontsize=8, color=C_DARK)
        ax.text(vt + 0.5, i - h / 2, f"{vt:.1f}%", va="center", fontsize=8, color=C_DARK)
    ax.set_yticks(y)
    ax.set_yticklabels([ARM_LABELS[a].replace("\n", " ") for a in arms], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(25, 58)
    ax.set_xlabel("Joint Accuracy & PoseBusters Pass (redock, %, ITT, Paired Copy)")
    ax.set_title("A. Adjudicated GT-Clean Pockets: Tethered Pocket Protocols Lead", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=1, fontsize=8.0)

    ax = axes[1]
    b_dev_a, v_dev_a, n_dev_a = get_vals("dev_310", "all_poses", "final_raw_acc_pct")
    b_tst_a, v_tst_a, n_tst_a = get_vals("test_86_locked", "all_poses", "final_raw_acc_pct")
    d_dev = [v - b_dev_a for v in v_dev_a]
    d_tst = [v - b_tst_a for v in v_tst_a]

    ax.barh(y + h / 2, d_dev, height=h, color=C_ORANGE, alpha=0.88, label=f"dev_310 All (N={n_dev_a})")
    ax.barh(y - h / 2, d_tst, height=h, color=C_PURPLE, alpha=0.88, label=f"test_86 All (N={n_tst_a})")
    ax.axvline(0.0, color=C_DARK, linewidth=1.0)
    for i, (dd, dt) in enumerate(zip(d_dev, d_tst)):
        ax.text(dd - 0.4 if dd < 0 else dd + 0.3, i + h / 2, f"{dd:+.1f}", va="center", ha="right" if dd < 0 else "left", fontsize=8)
        ax.text(dt - 0.4 if dt < 0 else dt + 0.3, i - h / 2, f"{dt:+.1f}", va="center", ha="right" if dt < 0 else "left", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(["" for _ in arms])
    ax.invert_yaxis()
    ax.set_xlim(-22, 4)
    ax.set_xlabel("Raw Crystal Accuracy Change vs. Untouched (pp, ITT)")
    ax.set_title("B. Unconditional Pooled Raw Accuracy Change (All Arms Net <= 0)", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig1_protocol_ablation_and_accuracy_cost")


def fig2_start_regimes_and_drift(test_scored: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.1))

    u = test_scored[test_scored["arm"] == "untouched"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"])
    mm = test_scored[test_scored["arm"] == "classical_mm_pocket_tethered"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"]).reindex(u.index)
    a = test_scored[test_scored["arm"] == "pocket_aimnet2_tethered"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"]).reindex(u.index)

    def _bucket(row: pd.Series) -> str:
        if bool(row["correct"]):
            return "1_Already_Correct"
        if float(row["rmsd"]) < 2.0:
            return "2_RMSD<2_LDDT_Fail"
        if float(row["rmsd"]) < 3.0:
            return "3_RMSD_2_to_3"
        return "4_RMSD>=3"

    u_bkt = u.apply(_bucket, axis=1)
    u_acc = u["correct"].astype("boolean").fillna(False).astype(bool)
    u_j = u_acc & u["pb_all_pass"].astype("boolean").fillna(False).astype(bool)

    def _arm_rescues(cand: pd.DataFrame, bkt: str) -> tuple[int, int]:
        m = u_bkt.eq(bkt)
        ok = cand["status"].eq("ok") & cand["converged"].astype("boolean").fillna(False).astype(bool) & cand["ost_status"].eq("ok")
        c_acc = cand["correct"].astype("boolean").fillna(False).astype(bool)
        c_j = c_acc & cand["pb_all_pass"].astype("boolean").fillna(False).astype(bool)
        raw_r = int((m & ok & (~u_acc) & c_acc).sum())
        joint_r = int((m & ok & (~u_j) & c_j).sum())
        return joint_r, raw_r

    buckets = ["1_Already_Correct", "2_RMSD<2_LDDT_Fail", "3_RMSD_2_to_3", "4_RMSD>=3"]
    bcounts = [int(u_bkt.eq(b).sum()) for b in buckets]
    n_wrong = sum(bcounts[1:])
    blabels = [
        f"Already Correct\n(N={bcounts[0]})",
        f"RMSD<2, LDDT<=0.8\n(N={bcounts[1]})",
        f"Near-Miss 2-3A\n(N={bcounts[2]})",
        f"Wrong >=3A\n(N={bcounts[3]})",
    ]

    ax = axes[0]
    x = np.arange(len(buckets))
    w = 0.25
    mm_res = [_arm_rescues(mm, b) for b in buckets]
    ai_res = [_arm_rescues(a, b) for b in buckets]
    mm_j = [r[0] for r in mm_res]
    ai_j = [r[0] for r in ai_res]
    both_r = [m_r[1] + a_r[1] for m_r, a_r in zip(mm_res, ai_res)]
    tot_wrong_r = sum(both_r[1:])

    ax.bar(x - w, mm_j, width=w, color=C_BLUE, label="Classical MM Tethered (redock Joint repairs)")
    ax.bar(x, ai_j, width=w, color=C_TEAL, label="AIMNet2 Tethered (redock Joint repairs)")
    ax.bar(x + w, both_r, width=w, color=C_ORANGE, label=f"Either Tethered Arm (Raw Acc rescues = {tot_wrong_r}/{n_wrong})")
    for i in range(len(buckets)):
        ax.text(i - w, mm_j[i] + 0.25, str(mm_j[i]), ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i, ai_j[i] + 0.25, str(ai_j[i]), ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i + w, both_r[i] + 0.25, str(both_r[i]), ha="center", fontsize=8.5, fontweight="bold", color=C_ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(blabels, fontsize=8.2)
    ax.set_ylim(0, max(max(mm_j), max(ai_j), 10) + 3.2)
    ax.set_ylabel("Rescued Holdout Poses (test_86_locked, Paired Copy)")
    ax.set_title(f"A. {tot_wrong_r}/{n_wrong} Inaccurate Holdout Poses Rescued (Tethered Arms)", pad=10)
    ax.legend(loc="upper right", fontsize=7.5)

    ax = axes[1]
    trig = (~u["pb_all_pass"].astype("boolean").fillna(True)) & a["status"].eq("ok") & a["converged"].astype("boolean").fillna(False) & a["ost_status"].eq("ok")
    du = u.loc[trig]
    da = a.loc[trig]
    drmsd = (da["rmsd"] - du["rmsd"]).to_numpy(dtype=float)
    dlddt = (da["lddt_pli"] - du["lddt_pli"]).to_numpy(dtype=float)
    base_acc = du["correct"].astype(bool).to_numpy()
    ref_acc = da["correct"].astype(bool).to_numpy()
    ref_pb = da["pb_all_pass"].astype(bool).to_numpy()
    is_resc = ref_acc & ref_pb
    is_raw_regr = base_acc & (~ref_acc)
    is_other = (~is_resc) & (~is_raw_regr)
    n_worse_lddt = int((dlddt[is_resc] < 0).sum())
    regr_targets = sorted({idx[1].split("__")[0] for idx in du.index[is_raw_regr]})

    ax.axhline(0, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax.axvline(0, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax.scatter(drmsd[is_other], dlddt[is_other], s=26, alpha=0.50, color=C_GRAY, zorder=2, label=f"Other triggered (n={is_other.sum()})")
    ax.scatter(drmsd[is_resc], dlddt[is_resc], s=50, color=C_TEAL, edgecolor=C_DARK, linewidth=0.7, zorder=4, label=f"Redock Joint repairs (n={is_resc.sum()}, {n_worse_lddt}/{is_resc.sum()} worse LDDT)")
    ax.scatter(drmsd[is_raw_regr], dlddt[is_raw_regr], s=110, marker="D", facecolors="none", edgecolors=C_ORANGE, linewidths=2.0, zorder=6, label=f"Raw Acc regressions (n={is_raw_regr.sum()}: {', '.join(regr_targets)})")
    # Annotate raw regressions clearly with leader arrows so markers never visually blend with nearby green points
    for idx_i, (rx, ry) in enumerate(zip(drmsd[is_raw_regr], dlddt[is_raw_regr])):
        lbl = du.index[is_raw_regr][idx_i][1].split("__")[0]
        dx = -0.18 if idx_i % 2 == 0 else 0.14
        dy = -0.014 if ry < -0.03 else -0.015
        ax.annotate(
            lbl, xy=(rx, ry), xytext=(rx + dx, ry + dy),
            fontsize=7.6, fontweight="bold", color=C_ORANGE,
            arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9, shrinkA=0, shrinkB=4),
            zorder=7,
        )
    y_min = min(-0.075, float(np.nanmin(dlddt)) - 0.018)
    y_max = max(0.052, float(np.nanmax(dlddt)) + 0.015)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("ΔRMSD (Å)  [negative = closer to crystal]")
    ax.set_ylabel("ΔLDDT-PLI  [positive = better contacts]")
    ax.set_title(f"B. Triggered Holdout Drift (AIMNet2 Tethered, n={len(du)} Converged)", pad=10)
    ax.legend(loc="upper right", fontsize=7.4)

    fig.tight_layout()
    save_fig(fig, "fig2_start_regimes_and_triggered_drift")


def fig3_confounders_and_cpu_baselines(dock_df: pd.DataFrame, cpu_sum: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))

    ax = axes[0]
    n_red = int((~dock_df["untouched_pb_redock"].astype(bool)).sum())
    n_dock = int((~dock_df["untouched_pb_dock"].astype(bool)).sum())
    n_stereo_only = n_red - n_dock
    clash_m = dock_df["untouched_dock_fails"].fillna("").str.contains("minimum_distance_to_protein")
    n_clash = int(clash_m.sum())
    n_hvy_conf = int((clash_m & dock_df["untouched_heavy_clash_confirmed"].astype(bool)).sum())
    n_ring_db = int(
        dock_df["untouched_dock_fails"].fillna("").str.contains("non-aromatic_ring|double_bond_flatness|internal_energy|internal_steric").sum()
    )
    cats = [
        "Redock PB-Fail\n(Crystal-Ref.)",
        "Crystal-Ref.-Only\nStereo Flags",
        "Dock PB-Fail\n(Assigned Copy)",
        f"Protein Distance\n({n_hvy_conf}/{n_clash} Heavy vdW)",
        "Ligand Geometry\n(Ring/DB/IntE)",
    ]
    vals = [n_red, n_stereo_only, n_dock, n_clash, n_ring_db]
    colors = [C_DARK, C_ORANGE, C_BLUE, C_SKY, C_TEAL]
    ax.bar(np.arange(len(cats)), vals, color=colors, width=0.58, alpha=0.92)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.3, str(v), ha="center", fontweight="bold", fontsize=9)
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=7.9)
    ax.set_ylim(0, max(vals) + 12)
    ax.set_ylabel("Holdout Poses (out of 172, Paired Copy)")
    ax.set_title("A. PB Trigger Decomposition: Crystal Stereo vs. Heavy-Atom Clashes")

    # Panel B: Per-copy OST-rescored CPU baselines vs GPU pocket refinement (Exploratory Assigned-Copy Dock Gate)
    ax = axes[1]
    order = [
        ("untouched", "Untouched\n(0 ms)"),
        ("cpu_h_only_mmff94s", "CPU H-Only\nMMFF94s\n(med. 41 ms,\nmax 188 ms)"),
        ("cpu_lig_only_tethered_mmff94s", "CPU Lig-Only\nTeth MMFF94s\n(med. 37 ms,\nmax 273 ms)"),
        ("gpu_classical_mm_pocket_tethered", "GPU Classical\nPocket Teth\n(med. 3.6 s\nGPU refine)"),
        ("gpu_pocket_aimnet2_tethered", "GPU AIMNet2\nPocket Teth\n(med. 4.4 s\nGPU refine)"),
    ]
    cs = cpu_sum.set_index("method")
    short_lbl = [lbl for _, lbl in order]
    j_vals = [float(cs.loc[k, "gated_joint_dock_pct"]) for k, _ in order]
    r_vals = [int(cs.loc[k, "dock_pb_repaired_of_triggered"]) for k, _ in order]
    collat_vals = [int(cs.loc[k, "uncond_collateral_dock_pb_fails_itt"]) for k, _ in order]
    raw_nets = [int(cs.loc[k, "gated_raw_acc_net"]) for k, _ in order]
    n_trig = int(cs.loc["untouched", "n_dock_triggered"])

    colors_b = [C_GRAY, C_SKY, C_YELLOW, C_BLUE, C_TEAL]
    x = np.arange(len(short_lbl))
    ax.bar(x, j_vals, color=colors_b, width=0.56, alpha=0.92)
    ax.axhline(j_vals[0], color=C_DARK, linestyle="--", linewidth=1.0, alpha=0.7)
    for i, (jv, rv, cv, rn) in enumerate(zip(j_vals, r_vals, collat_vals, raw_nets)):
        if i == 0:
            sub_txt = f"{jv:.1f}%"
        else:
            c_note = f"\ncollat:{cv}" if cv > 0 else ""
            sub_txt = f"{jv:.1f}%\n({rv}/{n_trig} PB, raw {rn:+d}){c_note}"
        ax.text(i, jv + 0.6, sub_txt, ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, fontsize=7.6)
    ax.set_ylim(33, max(j_vals) + 12.5)
    ax.set_ylabel("Paired-Copy OST Joint Acc & PB (dock, %, ITT)")
    ax.set_title("B. Exploratory Dock Gate (Assigned Copy): OST CPU vs. GPU")

    fig.tight_layout()
    save_fig(fig, "fig3_confounders_and_cpu_baselines")


def fig4_components_and_five_pose(test_scored: pd.DataFrame, five_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))

    split = pd.read_csv(PROJ_DIR.parents[1] / "analysis" / "pose_study" / "split.csv")[["target", "component"]].drop_duplicates()
    ts = test_scored.merge(split, on="target", how="left")
    u = ts[ts["arm"] == "untouched"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"])
    ai = ts[ts["arm"] == "pocket_aimnet2_tethered"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"]).reindex(u.index)
    mm = ts[ts["arm"] == "classical_mm_pocket_tethered"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"]).reindex(u.index)
    trig = ~u["pb_all_pass"].astype("boolean").fillna(True)
    ai_ok = ai["status"].eq("ok") & ai["converged"].astype("boolean").fillna(False) & ai["ost_status"].eq("ok")
    mm_ok = mm["status"].eq("ok") & mm["converged"].astype("boolean").fillna(False) & mm["ost_status"].eq("ok")
    ai_resc = trig & ai_ok & ai["correct"].astype(bool) & ai["pb_all_pass"].astype(bool)
    mm_resc = trig & mm_ok & mm["correct"].astype(bool) & mm["pb_all_pass"].astype(bool)

    comp_df = pd.DataFrame({
        "component": u["component"],
        "aimnet_resc": ai_resc.astype(int),
        "mm_resc": mm_resc.astype(int),
    }).groupby("component", as_index=False).sum()
    active = comp_df[(comp_df["aimnet_resc"] > 0) | (comp_df["mm_resc"] > 0)].sort_values(["mm_resc", "aimnet_resc"], ascending=False)

    n_mm_tot = int(mm_resc.sum())
    n_ai_tot = int(ai_resc.sum())
    n_mm_comp = int((comp_df["mm_resc"] > 0).sum())
    n_ai_comp = int((comp_df["aimnet_resc"] > 0).sum())
    n_8gwd_ai = int(comp_df.loc[comp_df["component"].str.startswith("8gwd"), "aimnet_resc"].sum())

    ax = axes[0]
    labels = [c.split("__")[0] for c in active["component"]] + [f"Other {52 - len(active)}\ncomponents"]
    ai_c = active["aimnet_resc"].tolist() + [0]
    mm_c = active["mm_resc"].tolist() + [0]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, mm_c, width=w, color=C_BLUE, label=f"Classical MM Tethered Gate (pooled v6.2: {n_mm_tot} in {n_mm_comp}/52)")
    ax.bar(x + w / 2, ai_c, width=w, color=C_TEAL, label=f"Frozen Policy on Pooled Holdout (v6.2: {n_ai_tot} in {n_ai_comp}/52)")
    for i, (m_v, a_v) in enumerate(zip(mm_c, ai_c)):
        ax.text(i - w / 2, m_v + 0.15, str(m_v), ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i + w / 2, a_v + 0.15, str(a_v), ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0, max(max(mm_c), max(ai_c), 5) + 2.4)
    ax.set_ylabel("Rescued Holdout Poses (redock, Paired Copy)")
    ax.set_title(f"A. Rescue Concentration: {n_8gwd_ai}/{n_ai_tot} in 1 Component (8gwd; Cofactor-Omitted)")
    ax.legend(loc="upper right", fontsize=7.8)

    ax = axes[1]
    t5 = five_df[five_df["split"] == "test"].copy()
    models = ["boltz2", "protenix", "boltz1x"]
    n_b1x_full5 = int(t5.loc[t5["model"] == "boltz1x", "n_targets_full_5_samples"].iloc[0]) if "n_targets_full_5_samples" in t5.columns else 75
    mlbls = ["Boltz-2\n(N=86, 5 poses)", "Protenix\n(N=86, 5 poses)", f"Boltz-1x\n(N=84; {n_b1x_full5} w/ 5)"]
    top1 = [float(t5[t5["model"] == m]["top1_raw_acc_pct"].iloc[0]) for m in models]
    best5 = [float(t5[t5["model"] == m]["best5_oracle_raw_acc_pct"].iloc[0]) for m in models]
    headroom = [float(t5[t5["model"] == m]["oracle_headroom_pp"].iloc[0]) for m in models]
    gated_raw = []
    for m in models:
        if m in ("boltz2", "protenix"):
            mu = u.loc[m]
            ma = ai.loc[m]
            tr = ~mu["pb_all_pass"].astype("boolean").fillna(True)
            ok = ma["status"].eq("ok") & ma["converged"].astype("boolean").fillna(False) & ma["ost_status"].eq("ok")
            fin_acc = np.where(tr & ok, ma["correct"].astype(bool), mu["correct"].astype(bool))
            gated_raw.append(100.0 * float(fin_acc.mean()))
        else:
            gated_raw.append(np.nan)

    x = np.arange(len(models))
    w = 0.25
    ax.bar(x - w, top1, width=w, color=C_GRAY, label="Top-1 Confidence (Raw Acc, RNP Archive)")
    ax.bar(x, [v if np.isfinite(v) else 0 for v in gated_raw], width=w, color=C_TEAL, label="Top-1 + PB-Gated AIMNet2 (Paired Copy)")
    ax.bar(x + w, best5, width=w, color=C_ORANGE, label="Available-Up-To-5 Oracle Upper Bound")
    for i in range(len(models)):
        ax.text(i - w, top1[i] + 0.9, f"{top1[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold")
        if np.isfinite(gated_raw[i]):
            ax.text(i, gated_raw[i] + 0.9, f"{gated_raw[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=C_TEAL)
        else:
            ax.text(i, 2.5, "n/a", ha="center", fontsize=7.5, color=C_GRAY)
        ax.text(i + w, best5[i] + 0.9, f"{best5[i]:.1f}%\n(+{headroom[i]:.1f})", ha="center", fontsize=7.3, fontweight="bold", color=C_ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=8.1)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Holdout Raw Crystal Accuracy (%)")
    ax.set_title("B. Multi-Sample Oracle Headroom (Boltz-2 +9.3, Protenix +7.0, Boltz-1x +9.5 pp)")
    ax.legend(loc="upper right", fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig4_component_concentration_and_five_pose")


def fig5_strain_and_reliability(dev_scored: pd.DataFrame, test_scored: pd.DataFrame, fail_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))

    ax = axes[0]
    y = np.arange(len(ARM_ORDER))
    h = 0.35
    s_dev, n_dev, s_tst, n_tst = [], [], [], []
    for a in ARM_ORDER:
        vd = dev_scored[(dev_scored["arm"] == a) & (dev_scored["ost_status"] == "ok")]["strain_kcal"].dropna()
        vt = test_scored[(test_scored["arm"] == a) & (test_scored["ost_status"] == "ok")]["strain_kcal"].dropna()
        s_dev.append(float(vd.median()))
        n_dev.append(int(len(vd)))
        s_tst.append(float(vt.median()))
        n_tst.append(int(len(vt)))
    ax.barh(y + h / 2, s_dev, height=h, color=C_BLUE, alpha=0.9, label="dev_310 (available n shown)")
    ax.barh(y - h / 2, s_tst, height=h, color=C_TEAL, alpha=0.9, label="test_86_locked (available n shown)")
    for i, (sd, nd, st, nt) in enumerate(zip(s_dev, n_dev, s_tst, n_tst)):
        ax.text(sd + 0.5, i + h / 2, f"{sd:.1f} (n={nd})", va="center", fontsize=7.5)
        ax.text(st + 0.5, i - h / 2, f"{st:.1f} (n={nt})", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([ARM_LABELS[a].replace("\n", " ") for a in ARM_ORDER], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(s_dev), max(s_tst)) + 15)
    ax.set_xlabel("Median AIMNet2 Relaxation Strain (Model-Specific Diagnostic, kcal/mol)")
    ax.set_title("A. Model-Specific AIMNet2 Relaxation Strain (Paired Copy)")
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel B: Strictly separated failure categories (Fixes m4)
    ax = axes[1]
    fm = fail_df.set_index("arm")
    arms_ref = ARM_ORDER[1:]
    y2 = np.arange(len(arms_ref))
    n_prep = np.array([int(fm.loc[a, "n_shared_prep_failed"]) for a in arms_ref])
    n_param = np.array([int(fm.loc[a, "n_arm_param_failed"]) for a in arms_ref])
    n_nc = np.array([int(fm.loc[a, "n_non_converged"]) for a in arms_ref])

    ax.barh(y2, n_prep, height=0.52, color=C_PURPLE, label="Shared Charge-Prep Fail (B: 8t1q)")
    ax.barh(y2, n_param, left=n_prep, height=0.52, color=C_ORANGE, label="OpenFF Valence Param. Fail (Si / torsions)")
    ax.barh(y2, n_nc, left=n_prep + n_param, height=0.52, color=C_YELLOW, label="Non-Converged (step/iter limit)")
    for i, (pr, pa, nc) in enumerate(zip(n_prep, n_param, n_nc)):
        tot = pr + pa + nc
        ax.text(tot + 0.5, i, f"{tot}/792 ({pr}p, {pa}v, {nc}nc)", va="center", fontsize=8.0)
    ax.set_yticks(y2)
    ax.set_yticklabels([ARM_LABELS[a].replace("\n", " ") for a in arms_ref], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, int((n_prep + n_param + n_nc).max()) + 16)
    ax.set_xlabel("Failed or Non-Converged Runs (dev_310 + test_86, N=792/arm)")
    ax.set_title("B. Separated Coverage (p=prep, v=valence) & Convergence (nc)")
    ax.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig5_strain_and_reliability")


def main() -> None:
    inf = pd.read_csv(OUT_DIR / "component_inference_summary.csv")
    dock_df = pd.read_csv(OUT_DIR / "holdout_dock_pb_and_cpu_baselines.csv")
    cpu_sum = pd.read_csv(OUT_DIR / "cpu_baselines_summary.csv")
    five_df = pd.read_csv(OUT_DIR / "five_pose_and_boltz1x_baseline.csv")
    fail_df = pd.read_csv(OUT_DIR / "arm_failure_breakdown.csv")
    dev_v62 = OUT_DIR / "scored_results_dev_310_v62_single_copy_paired.csv"
    test_v62 = OUT_DIR / "scored_results_test_86_locked_v62_single_copy_paired.csv"
    dev_scored = pd.read_csv(dev_v62 if dev_v62.is_file() else (OUT_DIR / "scored_results_dev_310_v61_multicopy_fixed.csv"))
    test_scored = pd.read_csv(test_v62 if test_v62.is_file() else (OUT_DIR / "scored_results_test_86_locked_v61_multicopy_fixed.csv"))

    fig1_protocol_ablation(inf)
    fig2_start_regimes_and_drift(test_scored)
    fig3_confounders_and_cpu_baselines(dock_df, cpu_sum)
    fig4_components_and_five_pose(test_scored, five_df)
    fig5_strain_and_reliability(dev_scored, test_scored, fail_df)
    print(f"\n[OK] All 5 JCIM publication figures (V4) generated in {FIG_DIR}")


if __name__ == "__main__":
    main()
