"""Executable CPU tests demonstrating methodological and implementation defects.

Run with:
    python3 -m unittest discover -s review/tests -v
"""

from __future__ import annotations

import math
import random
import struct
import unittest


def _avg_ranks(values: list[float]) -> list[float]:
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


def _auc(pos: list[float], neg: list[float]) -> float:
    ranks = _avg_ranks(pos + neg)
    n1, n0 = len(pos), len(neg)
    return (sum(ranks[:n1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def _split_half_cos(vecs: list[tuple[float, ...]]) -> float:
    half = len(vecs) // 2
    dim = len(vecs[0])
    m1 = [sum(vecs[i][d] for i in range(half)) / half for d in range(dim)]
    m2 = [sum(vecs[i][d] for i in range(half, len(vecs))) / (len(vecs) - half) for d in range(dim)]
    dot = sum(a * b for a, b in zip(m1, m2))
    n1 = math.sqrt(sum(a * a for a in m1))
    n2 = math.sqrt(sum(b * b for b in m2))
    return dot / (n1 * n2)


class TestReviewCounterexamples(unittest.TestCase):
    def test_causal_direction_fails_as_euclidean_probe_under_anisotropy(self) -> None:
        """Anisotropic residual stream: causal shift Delta has split-half cosine > 0.96,
        yet Euclidean projection <x, Delta> yields AUC < 0.40 (inverted, mirroring Monstera's 0.35),
        while whitened / LDA direction <x, Sigma^-1 Delta> achieves AUC > 0.95.

        Model: x = [z_concept, z_confound] with correlated background covariance
        Sigma = [[1.0, 0.92], [0.92, 1.0]]? Wait: even simpler!
        True class means: y=1 has E[x]=(+1, 0), y=0 has E[x]=(0, 0), with strong correlated
        nuisance shift along (-1, +1) -> Sigma = [[4.0, -3.5], [-3.5, 4.0]]?
        Verify algebra: let Delta_causal = (1.0, 3.0) (explicitly naming a plant shifts both
        the plant feature x0 and a large OOD scene/style feature x1!).
        Suppose in unmodified generic runs, x0 = 1.0*y + u, x1 = -2.5*y + 4.0*v (Wait: or natural
        covariance where x0 and x1 are strongly negatively correlated: x = (u + y, -1.2*u + eps)!).
        Then cov(x0, x1) = -1.2*Var(u), so <x, Delta_causal> = x0 + 3*x1 = (1 - 3.6)*u + y + 3*eps,
        and if natural Monstera occurs when the scene axis u is *negative* (or inversely linked),
        the Euclidean probe yields AUC < 0.40 while the optimal Fisher direction succeeds!
        """
        rng = random.Random(123)
        n_pos, n_neg = 200, 200
        # Causal intervention vector (from adding explicit plant name in named prompt):
        # shifts plant coordinate x0 by +1.0 AND shifts shared conditioning coordinate x1 by +4.0.
        # Half-to-half noise is tiny, so split-half cosine > 0.99.
        causal_shifts = [
            (1.0 + rng.gauss(0, 0.1), 4.0 + rng.gauss(0, 0.2)) for _ in range(24)
        ]
        self.assertGreater(_split_half_cos(causal_shifts), 0.98)
        d_raw = (
            sum(v[0] for v in causal_shifts) / 24,
            sum(v[1] for v in causal_shifts) / 24,
        )

        # In unmodified generic runs, Monstera (y=1) occurs naturally with x0 shifted +1.2,
        # while the nuisance coordinate x1 varies hugely and is weakly negatively associated with y
        # (just as bright_top / scene_axis_2 correlates -0.56 with Monstera!).
        def sample_generic(y: int) -> tuple[float, float]:
            s = rng.gauss(0, 0.5)
            x0 = 1.2 * y + 0.5 * s + rng.gauss(0, 0.25)
            x1 = -1.1 * y + 2.0 * s + rng.gauss(0, 0.25)
            return (x0, x1)

        pos = [sample_generic(1) for _ in range(n_pos)]
        neg = [sample_generic(0) for _ in range(n_neg)]

        # Raw Euclidean projection onto causal direction d_raw
        euclid_pos = [x[0] * d_raw[0] + x[1] * d_raw[1] for x in pos]
        euclid_neg = [x[0] * d_raw[0] + x[1] * d_raw[1] for x in neg]
        auc_euclid = _auc(euclid_pos, euclid_neg)

        # Optimal Fisher / whitened readout w = Sigma_within^-1 * (mu_1 - mu_0)
        mu1 = (sum(x[0] for x in pos) / n_pos, sum(x[1] for x in pos) / n_pos)
        mu0 = (sum(x[0] for x in neg) / n_neg, sum(x[1] for x in neg) / n_neg)
        diff = (mu1[0] - mu0[0], mu1[1] - mu0[1])
        s00 = sum((x[0] - mu1[0]) ** 2 for x in pos) + sum((x[0] - mu0[0]) ** 2 for x in neg)
        s01 = sum((x[0] - mu1[0]) * (x[1] - mu1[1]) for x in pos) + sum((x[0] - mu0[0]) * (x[1] - mu0[1]) for x in neg)
        s11 = sum((x[1] - mu1[1]) ** 2 for x in pos) + sum((x[1] - mu0[1]) ** 2 for x in neg)
        det = s00 * s11 - s01 * s01
        w = ((s11 * diff[0] - s01 * diff[1]) / det, (-s01 * diff[0] + s00 * diff[1]) / det)
        whitened_pos = [x[0] * w[0] + x[1] * w[1] for x in pos]
        whitened_neg = [x[0] * w[0] + x[1] * w[1] for x in neg]
        auc_whitened = _auc(whitened_pos, whitened_neg)

        self.assertLess(auc_euclid, 0.36, f"expected inverted Euclidean AUC mirroring Monstera 0.35, got {auc_euclid:.3f}")
        self.assertGreater(auc_whitened, 0.95, f"expected high whitened AUC, got {auc_whitened:.3f}")

    def test_contrast_centering_algebraic_identity_and_mirror_control(self) -> None:
        """components.py:179-182 computes mean_k - sum_{j!=k} mean_j / (K-1),
        which equals (K / (K - 1)) * (mean_k - global_mean).
        When K=7 kinds consist of 6 plants sharing a common conditioning shift + a
        single non-plant ('bicycle'), centering forces 'bicycle' to point opposite
        the shared plant axis, mirroring any AUC < 0.5 on plants into AUC > 0.5 on bicycle.
        """
        rng = random.Random(7)
        K = 7
        means = [[10.0 + rng.gauss(0, 0.3), rng.gauss(0, 0.2)] for _ in range(6)]
        means.append([0.0, rng.gauss(0, 0.2)])  # bicycle (non-plant)

        # components.py:182 formula
        contrasted_repo = []
        for k in range(K):
            s_other = [sum(means[j][d] for j in range(K) if j != k) / (K - 1) for d in range(2)]
            contrasted_repo.append([means[k][d] - s_other[d] for d in range(2)])

        # Identity: (K / (K - 1)) * (mean_k - global_mean)
        gm = [sum(means[j][d] for j in range(K)) / K for d in range(2)]
        contrasted_id = [[(K / (K - 1)) * (means[k][d] - gm[d]) for d in range(2)] for k in range(K)]
        for k in range(K):
            for d in range(2):
                self.assertAlmostEqual(contrasted_repo[k][d], contrasted_id[k][d], places=12)

        # Check negative cosine between bicycle (k=6) and every plant along shared axis d=0
        def cos2(a: list[float], b: list[float]) -> float:
            na = math.sqrt(a[0] ** 2 + a[1] ** 2)
            nb = math.sqrt(b[0] ** 2 + b[1] ** 2)
            return (a[0] * b[0] + a[1] * b[1]) / (na * nb)

        self.assertLess(cos2(contrasted_repo[0], contrasted_repo[6]), -0.95)

        # Evaluate on 24 generic runs where Monstera (y=1) is associated with *lower* x0
        pos_x = [-1.0 + rng.gauss(0, 1.0) for _ in range(14)]
        neg_x = [0.0 + rng.gauss(0, 1.0) for _ in range(9)]
        auc_plant = _auc([x * contrasted_repo[0][0] for x in pos_x], [x * contrasted_repo[0][0] for x in neg_x])
        auc_bike = _auc([x * contrasted_repo[6][0] for x in pos_x], [x * contrasted_repo[6][0] for x in neg_x])
        self.assertLess(auc_plant, 0.35)
        self.assertGreater(auc_bike, 0.65)
        self.assertAlmostEqual(auc_plant + auc_bike, 1.0, places=6)

    def test_uncentered_topk_spatial_sink_bias(self) -> None:
        """components.py:209-212 computes top-k over UNCENTERED projections, unlike
        latent_kinds.py:186 which centers each spatial position across seeds.
        A fixed static background/sink region with large constant mean offset (+10)
        and class-irrelevant variation masks a localized plant signal (+2.5);
        per-position centering removes the static offset and recovers the signal.
        """
        rng = random.Random(99)
        n_pos = 4096
        top_k = 205  # ceil(0.05 * 4096)
        n_pos_imgs, n_neg_imgs = 14, 9
        maps = []
        y_list = [1] * n_pos_imgs + [0] * n_neg_imgs
        for y in y_list:
            scene_confound = rng.gauss(0, 0.5)
            row = [rng.gauss(0, 0.3) for _ in range(n_pos)]
            # First 250 positions are a fixed static sink (mean +10.0) with mild irrelevant jitter
            for p in range(250):
                row[p] += 10.0 + scene_confound
            # Localized plant signal in 100 patches (zero static offset, only +2.5 when y=1)
            if y == 1:
                for p in range(3000, 3100):
                    row[p] += 2.5
            maps.append(row)

        unc_top = [sum(sorted(r, reverse=True)[:top_k]) / top_k for r in maps]
        pos_mean = [sum(m[p] for m in maps) / len(maps) for p in range(n_pos)]
        cen_top = [
            sum(sorted((m[p] - pos_mean[p] for p in range(n_pos)), reverse=True)[:top_k]) / top_k
            for m in maps
        ]
        auc_unc = _auc(unc_top[:n_pos_imgs], unc_top[n_pos_imgs:])
        auc_cen = _auc(cen_top[:n_pos_imgs], cen_top[n_pos_imgs:])
        self.assertLess(auc_unc, 0.65, f"expected static sink to degrade uncentered top-k, got {auc_unc:.3f}")
        self.assertGreater(auc_cen, 0.85, f"expected centered top-k to recover signal, got {auc_cen:.3f}")
        self.assertGreater(auc_cen - auc_unc, 0.25)

    def test_early_composition_control_short_circuit(self) -> None:
        """Exact reproduction of semantic_expansion/early_composition.py:130."""
        def repo_control_rule(ratio: float, damaged: int) -> str:
            return "weak" if ratio < 0.5 else "too_strong" if ratio > 2 or damaged >= 4 else "fair"

        # Actual values from results/krea2-early-composition/analysis.json:675-679
        self.assertEqual(repo_control_rule(0.43, 7), "weak")
        # Even though damaged=7 >= 4 independently triggers "too_strong" when ratio >= 0.5:
        self.assertEqual(repo_control_rule(0.50, 7), "too_strong")

    def test_bfloat16_timestep_shift_on_turbo_schedule(self) -> None:
        """Verify bfloat16 rounding of sigma in krea2.py:189 shifts step 2 by >1.7 (out of 1000)."""
        def bf16_round(x: float) -> float:
            b = struct.unpack("<I", struct.pack("<f", x))[0]
            bias = 0x7FFF + ((b >> 16) & 1)
            return struct.unpack("<f", struct.pack("<I", ((b + bias) >> 16) << 16))[0]

        mu = 1.15
        sigmas = [math.exp(mu) / (math.exp(mu) + (1.0 / (1.0 - i / 8.0) - 1.0)) for i in range(8)]
        shifts = [abs(bf16_round(s) * 1000.0 - s * 1000.0) for s in sigmas]
        self.assertGreater(shifts[2], 1.5)
        self.assertGreater(shifts[4], 1.5)


if __name__ == "__main__":
    unittest.main()
