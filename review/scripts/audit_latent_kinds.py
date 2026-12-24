"""Independent pure-Python audit of krea2-latent-kinds (PR 4 + PR 3 components.py).

Reads raw stored artifacts only (no numpy/scipy required):
  - results/krea2-latent-kinds/components.turbo.json
  - results/krea2-latent-kinds/analysis.json
  - results/krea2-latent-kinds/monstera_labels.json
  - results/krea2-latent-kinds/regions.jsonl
  - results/krea2-latent-kinds/positions.block10-step2.npz
  - results/krea2-scene-repetition/index.jsonl
  - results/krea2-scene-repetition/distances.npz
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npz_reader import load_npz


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def roc_auc_and_u(pos: list[float], neg: list[float]) -> tuple[float, float]:
    n1, n0 = len(pos), len(neg)
    all_v = pos + neg
    ranks = average_ranks(all_v)
    r1 = sum(ranks[:n1])
    u = r1 - n1 * (n1 + 1) / 2.0
    return u / (n1 * n0), u


def exact_mann_whitney_p_one_sided(pos: list[float], neg: list[float]) -> float:
    """Exact one-sided p = P(U >= u_obs) using DP when no ties, else Monte Carlo check + DP note."""
    n1, n0 = len(pos), len(neg)
    all_v = pos + neg
    has_ties = len(set(all_v)) < len(all_v)
    _, u_obs = roc_auc_and_u(pos, neg)
    if not has_ties:
        u_int = int(round(u_obs))
        # DP for count of subsets of size n1 from {1..n1+n0} giving rank sum >= r_obs
        n = n1 + n0
        max_u = n1 * n0
        dp = [[0] * (max_u + 1) for _ in range(n1 + 1)]
        dp[0][0] = 1
        for idx in range(1, n + 1):
            for k in range(min(idx, n1), 0, -1):
                # Putting idx into pos adds (idx - k) to U
                shift = idx - k
                row_k = dp[k]
                row_prev = dp[k - 1]
                max_prev = (k - 1) * (idx - k)
                for u in range(shift, min(max_u, max_prev + shift) + 1):
                    row_k[u] += row_prev[u - shift]
        total = math.comb(n, n1)
        tail = sum(dp[n1][u_int:])
        return tail / total
    # Exact tie-aware via normal approx fallback warning (we check ties separately)
    return float("nan")


def exact_two_sided_mwu(pos: list[float], neg: list[float]) -> float:
    p_hi = exact_mann_whitney_p_one_sided(pos, neg)
    p_lo = exact_mann_whitney_p_one_sided(neg, pos)
    return min(1.0, 2.0 * min(p_hi, p_lo))


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(average_ranks(x), average_ranks(y))


def jacobi_eigenvalues(mat: list[list[float]], tol: float = 1e-12, max_iter: int = 500) -> list[float]:
    n = len(mat)
    a = [row[:] for row in mat]
    for _ in range(max_iter):
        # Find largest off-diagonal
        p, q, max_val = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                v = abs(a[i][j])
                if v > max_val:
                    max_val = v
                    p, q = i, j
        if max_val < tol:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        if abs(app - aqq) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * apq, app - aqq)
        c, s = math.cos(theta), math.sin(theta)
        for i in range(n):
            if i != p and i != q:
                aip, aiq = a[i][p], a[i][q]
                a[i][p] = a[p][i] = c * aip + s * aiq
                a[i][q] = a[q][i] = -s * aip + c * aiq
        a[p][p] = c * c * app + 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app - 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0
    return sorted([a[i][i] for i in range(n)], reverse=True)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = m * pvals[idx] / (rank + 1)
        running = min(running, val)
        adj[idx] = min(1.0, running)
    return adj


def main(repo_root: Path) -> None:
    lk_dir = repo_root / "results" / "krea2-latent-kinds"
    comp = json.loads((lk_dir / "components.turbo.json").read_text())
    labels = json.loads((lk_dir / "monstera_labels.json").read_text())
    analysis = json.loads((lk_dir / "analysis.json").read_text())
    regions = {
        r["seed"]: r
        for r in (json.loads(line) for line in (lk_dir / "regions.jsonl").read_text().splitlines() if line.strip())
    }
    sr_idx = [
        json.loads(line)
        for line in (repo_root / "results" / "krea2-scene-repetition" / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    gc_meta = {
        r["seed"]: r
        for r in sr_idx
        if r.get("source") == "krea2-gap-check" and r.get("form") == "generic" and r.get("arm") == "turbo"
    }

    kinds = comp["axes"]["kinds"]
    seeds = comp["axes"]["measured_seeds"]
    seed_to_j = {s: j for j, s in enumerate(seeds)}
    shown = labels["shown"]
    absent = labels["absent"]
    probable = labels["probable"]
    print(f"Kinds ({len(kinds)}): {kinds}")
    print(f"Seeds ({len(seeds)}): {seeds}")
    print(f"Shown={len(shown)}, Absent={len(absent)}, Probable={probable}")
    print(f"Replay all equal: {all(r['equal'] for r in comp['replay'])} ({sum(r['equal'] for r in comp['replay'])}/{len(comp['replay'])})")

    # 1. Inspect cell structure & reproduce all 9 cells x 2 stats x 7 kinds
    print("\n=== 1. ALL 9 CELLS: MONSTERA & CONTROLS AUC / EXACT p / SPLIT-COSINE / COLLINEARITY ===")
    cell_tests_monstera = []  # (label, auc, p_one, p_two)
    cell_tests_all = []
    cell_lookup = {}
    for cell in comp["cells"]:
        b, s = cell["block"], cell["step"]
        cell_lookup[(b, s)] = cell
        d = cell["directions"]
        print(f"\nBlock {b}, Step {s}:")
        print(f"  dir keys: {list(d.keys())}")
        for metric_name, matrix_key in [("mean", "components"), ("top5", "highest")]:
            raw_mat = cell[matrix_key]  # shape (24, 7) if [seed, kind]
            if len(raw_mat) == len(seeds) and len(raw_mat[0]) == len(kinds):
                mat = [[raw_mat[j][ki] for j in range(len(seeds))] for ki in range(len(kinds))]
            else:
                mat = raw_mat
            row_parts = []
            for ki, k in enumerate(kinds):
                pos = [mat[ki][seed_to_j[sd]] for sd in shown]
                neg = [mat[ki][seed_to_j[sd]] for sd in absent]
                auc, _ = roc_auc_and_u(pos, neg)
                p1 = exact_mann_whitney_p_one_sided(pos, neg)
                p2 = exact_two_sided_mwu(pos, neg)
                row_parts.append(f"{k[:4]}={auc:.3f}(p1={p1:.4f})")
                cell_tests_all.append((f"b{b}.s{s}.{metric_name}.{k}", auc, p1, p2))
                if k == "monstera":
                    cell_tests_monstera.append((f"b{b}.s{s}.{metric_name}", auc, p1, p2))
            # PCA on 24 x 7 standardized matrix
            corr = [[pearson(mat[i], mat[j]) for j in range(len(kinds))] for i in range(len(kinds))]
            eigs = jacobi_eigenvalues(corr)
            pc1 = 100.0 * eigs[0] / sum(eigs)
            pc2 = 100.0 * eigs[1] / sum(eigs)
            off_diag = [abs(corr[i][j]) for i in range(len(kinds)) for j in range(i + 1, len(kinds))]
            print(f"  {metric_name:4s}: " + " ".join(row_parts))
            print(f"        PC1={pc1:.1f}%, PC2={pc2:.1f}%, median|r|={sorted(off_diag)[len(off_diag)//2]:.3f}, max|r|={max(off_diag):.3f}")

    def get_mat(c: dict, mkey: str) -> list[list[float]]:
        rm = c[mkey]
        if len(rm) == len(seeds) and len(rm[0]) == len(kinds):
            return [[rm[j][ki] for j in range(len(seeds))] for ki in range(len(kinds))]
        return rm

    # 2. Direction cosine matrix & split-half stability at primary (b10,s2) and best secondary (b12,s3)
    print("\n=== 2. DIRECTION GEOMETRY (PRIMARY b10,s2 & EXPLORATORY b12,s3) ===")
    for (b, s) in [(10, 2), (12, 3), (8, 1)]:
        cell = cell_lookup[(b, s)]
        d = cell["directions"]
        print(f"\nBlock {b}, Step {s}:")
        print("  split_cosine:", {k: round(v, 4) for k, v in zip(kinds, d["half_cosine"])})
        print("  length:      ", {k: round(v, 3) for k, v in zip(kinds, d["length"])})
        print("  other_half:  ", {k: round(v, 3) for k, v in zip(kinds, d["mean_change_along_other_half"])})
        if "cosine_between_kinds" in d:
            print("  cosine_between_kinds:")
            for ki, k in enumerate(kinds):
                row = " ".join(f"{x:+.2f}" for x in d["cosine_between_kinds"][ki])
                print(f"    {k:8s}: {row}")
        if "raw_cosine_between_kinds" in d:
            print("  raw_cosine_between_kinds:")
            for ki, k in enumerate(kinds):
                row = " ".join(f"{x:+.2f}" for x in d["raw_cosine_between_kinds"][ki])
                print(f"    {k:8s}: {row}")

    # 3. Multiple-testing correction on secondary monstera tests (18 tests) and full 126 tests
    print("\n=== 3. MULTIPLE-TESTING CORRECTION & PERMUTATION MAX-STAT (MONSTERA) ===")
    p1s = [x[2] for x in cell_tests_monstera]
    p2s = [x[3] for x in cell_tests_monstera]
    holm1 = holm_bonferroni(p1s)
    bh1 = bh_fdr(p1s)
    holm2 = holm_bonferroni(p2s)
    bh2 = bh_fdr(p2s)
    for (lbl, auc, p1, p2), h1, f1, h2, f2 in sorted(
        zip(cell_tests_monstera, holm1, bh1, holm2, bh2), key=lambda t: t[0][2]
    )[:8]:
        print(f"  {lbl:14s}: AUC={auc:.4f} | p1={p1:.4f}, Holm1={h1:.4f}, BH1={f1:.4f} | p2={p2:.4f}, Holm2={h2:.4f}, BH2={f2:.4f}")

    # Exact Westfall-Young max-stat permutation across all 18 Monstera statistics (preserving cross-block/step correlation!)
    series_18 = []
    labels_18 = []
    for cell in comp["cells"]:
        ki = kinds.index("monstera")
        for mname, mkey in [("mean", "components"), ("top5", "highest")]:
            mat = get_mat(cell, mkey)
            series_18.append([mat[ki][seed_to_j[sd]] for sd in shown + absent])
            labels_18.append(f"b{cell['block']}.s{cell['step']}.{mname}")
    obs_aucs = [roc_auc_and_u(s[: len(shown)], s[len(shown) :])[0] for s in series_18]
    max_obs = max(obs_aucs)
    max_abs_obs = max(abs(a - 0.5) for a in obs_aucs)
    rng = random.Random(20261224)
    n_perm = 20000
    idx_all = list(range(len(shown) + len(absent)))
    exceed_one = 0
    exceed_two = 0
    for _ in range(n_perm):
        rng.shuffle(idx_all)
        pos_idx = idx_all[: len(shown)]
        neg_idx = idx_all[len(shown) :]
        m_one = 0.0
        m_abs = 0.0
        for s in series_18:
            a, _ = roc_auc_and_u([s[i] for i in pos_idx], [s[i] for i in neg_idx])
            if a > m_one:
                m_one = a
            d_abs = abs(a - 0.5)
            if d_abs > m_abs:
                m_abs = d_abs
        if m_one >= max_obs - 1e-12:
            exceed_one += 1
        if m_abs >= max_abs_obs - 1e-12:
            exceed_two += 1
    best_i = obs_aucs.index(max_obs)
    print(f"\n  Best of 18 Monstera tests: {labels_18[best_i]} AUC={max_obs:.4f}")
    print(f"  Permutation max-stat p (one-sided across 18, {n_perm} perms): {(exceed_one + 1) / (n_perm + 1):.4f}")
    print(f"  Permutation max-|AUC-0.5| p (two-sided across 18):            {(exceed_two + 1) / (n_perm + 1):.4f}")

    # 3b. Sensitivity to probable seed 22 across b10,s2 mean and b12,s3 top5
    print("\n=== 4. SENSITIVITY TO PROBABLE SEED 22 ===")
    for (b, s, mkey, k) in [(10, 2, "components", "monstera"), (12, 3, "highest", "monstera"), (10, 2, "highest", "monstera")]:
        mat = get_mat(cell_lookup[(b, s)], mkey)
        ki = kinds.index(k)
        for tag, pos_s, neg_s in [
            ("excl_22", shown, absent),
            ("22_as_pos", shown + probable, absent),
            ("22_as_neg", shown, absent + probable),
        ]:
            auc, _ = roc_auc_and_u([mat[ki][seed_to_j[sd]] for sd in pos_s], [mat[ki][seed_to_j[sd]] for sd in neg_s])
            p1 = exact_mann_whitney_p_one_sided([mat[ki][seed_to_j[sd]] for sd in pos_s], [mat[ki][seed_to_j[sd]] for sd in neg_s])
            print(f"  b{b}.s{s}.{mkey}.{k} [{tag:9s}]: AUC={auc:.4f}, p1={p1:.4f}")

    # 5. Deep spatial audit of positions.block10-step2.npz
    print("\n=== 5. SPATIAL AUDIT: positions.block10-step2.npz (UNCENTERED vs CENTERED) ===")
    npz = load_npz(lk_dir / "positions.block10-step2.npz")
    shape, descr, flat = npz["projection"]
    grid_h, grid_w = npz["grid"][2]
    n_k, n_s, n_p = shape[2], shape[3], shape[4]
    print(f"  projection shape={shape}, grid=({grid_h}, {grid_w}), descr={descr}")
    npz_kinds = npz["kind"][2]
    npz_seeds = npz["seed"][2]
    assert npz_kinds == kinds and npz_seeds == seeds

    # Verify reported components/highest match npz exactly
    b10s2_mean = get_mat(cell_lookup[(10, 2)], "components")
    b10s2_top = get_mat(cell_lookup[(10, 2)], "highest")
    m_idx = kinds.index("monstera")
    pos_j = [seed_to_j[sd] for sd in shown]
    neg_j = [seed_to_j[sd] for sd in absent]
    top_k = max(1, math.ceil(n_p * comp["plan"]["highest_share"]))
    print(f"  highest_share={comp['plan']['highest_share']} -> top_k={top_k} of {n_p}")

    def slice_kp(ki: int, j: int) -> list[float]:
        off = (ki * n_s + j) * n_p
        return flat[off : off + n_p]

    # Check static spatial variance vs seed-varying variance for every kind
    for ki, k in enumerate(kinds):
        # Compute per-position mean across 24 seeds
        pos_means = [0.0] * n_p
        for j in range(n_s):
            row = slice_kp(ki, j)
            for p in range(n_p):
                pos_means[p] += row[p]
        pos_means = [v / n_s for v in pos_means]

        # Global mean & variance decomposition (law of total variance)
        gm = sum(pos_means) / n_p
        var_between_pos = sum((m - gm) ** 2 for m in pos_means) / n_p
        var_within_pos = 0.0
        for j in range(n_s):
            row = slice_kp(ki, j)
            for p in range(n_p):
                d = row[p] - pos_means[p]
                var_within_pos += d * d
        var_within_pos /= n_s * n_p
        static_frac = var_between_pos / (var_between_pos + var_within_pos)

        # Uncentered top5% vs Centered top5% vs Bottom 5%
        unc_top5 = []
        cen_top5 = []
        cen_bot5 = []
        cen_mean = []
        unc_mean = []
        top_ys = []
        border_fracs = []
        top_overlap_counts = []
        for j in range(n_s):
            row = slice_kp(ki, j)
            crow = [row[p] - pos_means[p] for p in range(n_p)]
            unc_mean.append(sum(row) / n_p)
            cen_mean.append(sum(crow) / n_p)
            ord_unc = sorted(range(n_p), key=lambda p: row[p], reverse=True)[:top_k]
            ord_cen = sorted(range(n_p), key=lambda p: crow[p], reverse=True)[:top_k]
            ord_bot = sorted(range(n_p), key=lambda p: crow[p])[:top_k]
            unc_top5.append(sum(row[p] for p in ord_unc) / top_k)
            cen_top5.append(sum(crow[p] for p in ord_cen) / top_k)
            cen_bot5.append(sum(crow[p] for p in ord_bot) / top_k)
            if j == 0:
                top_set0 = set(ord_unc)
            top_overlap_counts.append(len(set(ord_unc) & top_set0) / top_k)
            top_ys.append(sum((p // grid_w) / (grid_h - 1) for p in ord_unc) / top_k)
            border_fracs.append(
                sum(
                    (p // grid_w in (0, grid_h - 1)) or (p % grid_w in (0, grid_w - 1))
                    for p in ord_unc
                )
                / top_k
            )

        if k == "monstera":
            max_mean_diff = max(abs(unc_mean[j] - b10s2_mean[ki][j]) for j in range(n_s))
            max_top_diff = max(abs(unc_top5[j] - b10s2_top[ki][j]) for j in range(n_s))
            print(f"  Verify b10.s2 monstera npz==json: max_mean_diff={max_mean_diff:.2e}, max_top_diff={max_top_diff:.2e}")

        auc_um, _ = roc_auc_and_u([unc_mean[j] for j in pos_j], [unc_mean[j] for j in neg_j])
        auc_ut, _ = roc_auc_and_u([unc_top5[j] for j in pos_j], [unc_top5[j] for j in neg_j])
        auc_ct, _ = roc_auc_and_u([cen_top5[j] for j in pos_j], [cen_top5[j] for j in neg_j])
        auc_cb, _ = roc_auc_and_u([cen_bot5[j] for j in pos_j], [cen_bot5[j] for j in neg_j])
        mean_y = sum(top_ys) / n_s
        mean_border = sum(border_fracs) / n_s
        mean_ov = sum(top_overlap_counts[1:]) / (n_s - 1)
        print(
            f"  {k:8s}: static_var={static_frac*100:5.1f}% | AUC mean={auc_um:.3f} unc_top5={auc_ut:.3f} "
            f"cen_top5={auc_ct:.3f} cen_bot5={auc_cb:.3f} | top5_mean_y={mean_y:.3f} border={mean_border*100:4.1f}% "
            f"(null=6.2%) overlap_vs_s16={mean_ov:.3f}"
        )

    # Check monstera spatial projection correlation with actual monstera bounding boxes vs upper half
    print("\n=== 6. MONSTERA LABEL CONFOUNDING WITH SCENE, STYLE, RED FOLIAGE, BRIGHT_TOP ===")
    for attr_name, fn in [
        ("scene==sky", lambda sd: regions[sd]["scene"] == "sky"),
        ("scene==wall", lambda sd: regions[sd]["scene"] == "wall"),
        ("scene==forest", lambda sd: regions[sd]["scene"] == "forest"),
        ("style==painted", lambda sd: regions[sd]["style"] == "painted"),
        ("red_foliage", lambda sd: regions[sd]["red_foliage"]),
        ("bright_top", lambda sd: gc_meta[sd]["bright_top"]),
    ]:
        if attr_name == "bright_top":
            pos_v = [fn(sd) for sd in shown]
            neg_v = [fn(sd) for sd in absent]
            auc_bt, _ = roc_auc_and_u(pos_v, neg_v)
            p_bt = exact_two_sided_mwu(pos_v, neg_v)
            print(f"  {attr_name:15s}: shown_mean={sum(pos_v)/len(pos_v):.3f}, absent_mean={sum(neg_v)/len(neg_v):.3f}, AUC={auc_bt:.3f}, p2={p_bt:.4f}")
        else:
            s_c = sum(1 for sd in shown if fn(sd))
            a_c = sum(1 for sd in absent if fn(sd))
            p_c = sum(1 for sd in probable if fn(sd))
            print(f"  {attr_name:15s}: shown={s_c}/{len(shown)}, absent={a_c}/{len(absent)}, probable={p_c}/{len(probable)}")

    # Check monstera bounding box y-coordinates
    ys_min = [box[1] for sd in shown for box in regions[sd]["monstera"]]
    ys_max = [box[3] for sd in shown for box in regions[sd]["monstera"]]
    print(f"  Monstera boxes (n={len(ys_min)} across 14 shown): min_y={min(ys_min):.3f}, median_y0={sorted(ys_min)[len(ys_min)//2]:.3f}, median_y1={sorted(ys_max)[len(ys_max)//2]:.3f}")
    b_ys_min = [box[1] for sd in seeds for box in regions[sd]["banana_like"]]
    b_ys_max = [box[3] for sd in seeds for box in regions[sd]["banana_like"]]
    print(f"  Banana-like boxes (n={len(b_ys_min)} across 24): min_y={min(b_ys_min):.3f}, median_y0={sorted(b_ys_min)[len(b_ys_min)//2]:.3f}, median_y1={sorted(b_ys_max)[len(b_ys_max)//2]:.3f}")

    # Check correlation of monstera_mean (b10,s2) with bright_top and with each other kind
    print("\n=== 7. B10,S2 MEAN CORRELATION WITH ALL KINDS & BRIGHT_TOP ===")
    bt_all = [gc_meta[sd]["bright_top"] for sd in seeds]
    m_vals = b10s2_mean[m_idx]
    for ki, k in enumerate(kinds):
        kv = b10s2_mean[ki]
        print(f"  {k:8s}: rho(monstera)={spearman(m_vals, kv):+.3f} (pearson {pearson(m_vals, kv):+.3f}), rho(bright_top)={spearman(kv, bt_all):+.3f}")

    # 8. Check region contrast of b10,s2 monstera direction (centered per-position) inside monstera vs non-monstera, and lower-half vs upper-half
    print("\n=== 8. CENTERED MONSTERA PROJECTION: LOWER HALF vs UPPER HALF & REGION CONTRAST (b10,s2) ===")
    pos_means = [sum(slice_kp(m_idx, j)[p] for j in range(n_s)) / n_s for p in range(n_p)]
    for label_txt, row_filter in [
        ("lower_half (y>=0.5)", lambda p: (p // grid_w) >= grid_h // 2),
        ("upper_half (y<0.5)", lambda p: (p // grid_w) < grid_h // 2),
    ]:
        idxs = [p for p in range(n_p) if row_filter(p)]
        vals = [sum(slice_kp(m_idx, j)[p] - pos_means[p] for p in idxs) / len(idxs) for j in range(n_s)]
        auc_h, _ = roc_auc_and_u([vals[j] for j in pos_j], [vals[j] for j in neg_j])
        print(f"  {label_txt}: AUC={auc_h:.4f}, rho(bright_top)={spearman(vals, bt_all):+.3f}")

    # Also check within-scene AUC at b10,s2 mean and b12,s3 top5
    print("\n=== 9. WITHIN-SCENE CHECK (FOREST n=15 excl 22, WALL n=5, SKY n=3) ===")
    for (b, s, mkey) in [(10, 2, "components"), (12, 3, "highest")]:
        mat = get_mat(cell_lookup[(b, s)], mkey)
        for sc in ["forest", "wall", "sky"]:
            sp = [sd for sd in shown if regions[sd]["scene"] == sc]
            sn = [sd for sd in absent if regions[sd]["scene"] == sc]
            if sp and sn:
                auc_sc, _ = roc_auc_and_u([mat[m_idx][seed_to_j[sd]] for sd in sp], [mat[m_idx][seed_to_j[sd]] for sd in sn])
                print(f"  b{b}.s{s}.{mkey} monstera [{sc:6s} {len(sp)}+/{len(sn)}-]: AUC={auc_sc:.4f}")
            else:
                print(f"  b{b}.s{s}.{mkey} monstera [{sc:6s} {len(sp)}+/{len(sn)}-]: degenerate")

    # 10. Verify analysis.json numbers against our recomputation
    print("\n=== 10. CROSS-CHECK VS STORED analysis.json ===")
    primary_stored = analysis["primary"]["cells"]["10"]["2"] if "cells" in analysis.get("primary", {}) else analysis
    print("  stored primary keys:", list(analysis.keys()))
    if "components" in analysis:
        for k in kinds:
            st = analysis["components"].get(k, {})
            print(f"  stored {k}: {str(st)[:140]}")
    if "primary_reading" in analysis:
        print("  primary_reading:", analysis["primary_reading"])
    print("  analysis.reading:", analysis.get("reading"))
    print("  analysis.stops:", analysis.get("stops"))
    print("  analysis.areas:", json.dumps(analysis.get("areas", {}))[:300])


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    main(root)
