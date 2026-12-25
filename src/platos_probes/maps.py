"""Exact float64 Plato's Key maps, negative controls, and subspace geometry diagnostics."""

from __future__ import annotations

import abc
import math
from typing import Any, Optional

import torch

Tensor = torch.Tensor
DTYPE = torch.float64
LINALG_TOL = 1e-8


class LinAlgCheckError(RuntimeError):
    """Raised when SVD/eigendecomposition fails numerical checks."""


class OutlierRowsError(ValueError):
    """Raised when outlier filtering exceeds budget."""


def f64(x: Tensor, device: Optional[torch.device | str] = None) -> Tensor:
    return x.to(device=device if device is not None else x.device, dtype=DTYPE)


def _orth_err(Q: Tensor) -> float:
    if not Q.numel():
        return 0.0
    eye = torch.eye(Q.shape[1], dtype=Q.dtype, device=Q.device)
    return float((Q.T @ Q - eye).abs().max())


def svd_checked(M: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Validated thin SVD M = U diag(S) Vh in float64."""
    M = f64(M)
    if not bool(torch.isfinite(M).all()):
        raise LinAlgCheckError(f"svd input {tuple(M.shape)} has non-finite values")
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    rec = float(((U * S) @ Vh - M).norm())
    norm = float(M.norm())
    if norm > 0 and rec > LINALG_TOL * norm:
        raise LinAlgCheckError(f"svd relative error {rec / norm:.2e}")
    if max(_orth_err(U), _orth_err(Vh.T)) > LINALG_TOL:
        raise LinAlgCheckError("svd factors failed orthonormality")
    return U, S, Vh


def pca_basis(X_centered: Tensor, k: Optional[int] = None) -> tuple[Tensor, Tensor]:
    """Top-k principal directions [d, k] and eigenvalues of centered rows [n, d]."""
    X = f64(X_centered)
    n, d = X.shape
    _, S, Vh = svd_checked(X)
    evals = (S**2) / max(n - 1, 1)
    evecs = Vh.T
    if k is not None:
        k_eff = min(k, evecs.shape[1])
        evals, evecs = evals[:k_eff], evecs[:, :k_eff]
    # Deterministic sign convention
    sign = torch.sign(evecs.gather(0, evecs.abs().argmax(0, keepdim=True)))
    sign[sign == 0] = 1
    return evecs * sign, evals


def orthogonal_procrustes(X: Tensor, Y: Tensor) -> tuple[Tensor, Tensor]:
    """Semi-orthogonal Procrustes R = U V^T maximizing Tr(R^T X^T Y)."""
    U, S, Vh = svd_checked(X.T @ Y)
    return U @ Vh, S


def haar_orthogonal(d_in: int, d_out: int, seed: int = 0) -> Tensor:
    """Seeded Haar-random semi-orthogonal [d_in, d_out] matrix in float64."""
    g = torch.Generator().manual_seed(seed)
    n = max(d_in, d_out)
    Q, Rr = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=DTYPE))
    diag_sign = torch.sign(torch.diagonal(Rr))
    diag_sign[diag_sign == 0] = 1.0
    Q = Q * diag_sign
    return Q[:d_in, :d_out]


def drop_outlier_rows(
    *Zs: Tensor,
    max_ratio: float = 10.0,
    max_share: float = 0.05,
    max_drop_frac: float = 0.02,
    max_rounds: int = 5,
) -> tuple[list[int], dict[str, Any]]:
    """Iteratively drop row-aligned outliers across paired activation matrices (matching Hazy's check)."""
    n = int(Zs[0].shape[0])
    if any(int(Z.shape[0]) != n for Z in Zs):
        raise ValueError("row counts differ across views")
    keep = list(range(n))
    dropped: list[int] = []
    budget = max(2, int(max_drop_frac * n))
    rounds = 0
    while rounds < max_rounds:
        idx = torch.as_tensor(keep, dtype=torch.long)
        flagged: set[int] = set()
        for Z in Zs:
            Zf = f64(Z[idx.to(Z.device)])
            finite = torch.isfinite(Zf).all(1)
            if not bool(finite.all()):
                for i, ok in enumerate(finite.tolist()):
                    if not ok:
                        flagged.add(keep[i])
                continue
            c = (Zf - Zf.mean(0)).norm(dim=1)
            med = float(c.median()) if c.numel() else 0.0
            tot = float((c**2).sum())
            share_thr = max(max_share, 10.0 / max(len(keep), 1))
            ratio = c / med if med > 0 else torch.zeros_like(c)
            share = (c**2) / tot if tot > 0 else torch.zeros_like(c)
            bad = (ratio > max_ratio) | (share > share_thr)
            for i in torch.nonzero(bad).squeeze(1).tolist():
                flagged.add(keep[i])
        if not flagged:
            break
        if len(dropped) + len(flagged) > budget:
            # Cap dropping gracefully instead of crashing on small datasets
            break
        rounds += 1
        dropped.extend(sorted(flagged))
        keep = [i for i in keep if i not in flagged]
    return keep, {"n": n, "n_dropped": len(dropped), "rounds": rounds}


class BaseAffineMap(abc.ABC):
    name: str = "base"

    def __init__(self) -> None:
        self.mu_A: Optional[Tensor] = None
        self.mu_B: Optional[Tensor] = None
        self.R_mat: Optional[Tensor] = None
        self.s: float = 1.0
        self.extra: dict[str, Any] = {}

    def _center(self, Z_A: Tensor, Z_B: Tensor) -> tuple[Tensor, Tensor]:
        if Z_A.shape[0] != Z_B.shape[0]:
            raise ValueError(f"row mismatch: {tuple(Z_A.shape)} vs {tuple(Z_B.shape)}")
        A, B = f64(Z_A), f64(Z_B, Z_A.device)
        self.mu_A = A.mean(0)
        self.mu_B = B.mean(0)
        return A - self.mu_A, B - self.mu_B

    @abc.abstractmethod
    def fit(self, Z_A: Tensor, Z_B: Tensor) -> "BaseAffineMap": ...

    def transform(self, Z_A: Tensor) -> Tensor:
        """Map absolute states z_A -> mu_B + s (z_A - mu_A) R."""
        assert self.mu_A is not None and self.mu_B is not None and self.R_mat is not None
        X = f64(Z_A)
        dev = X.device
        out = self.mu_B.to(dev) + self.s * ((X - self.mu_A.to(dev)) @ self.R_mat.to(dev))
        return out.float()

    def transform_delta(self, dZ_A: Tensor) -> Tensor:
        """Map state differences dz_A = z1 - z2 -> s * dz_A @ R (exact differential of affine map)."""
        assert self.R_mat is not None
        dX = f64(dZ_A)
        dev = dX.device
        out = self.s * (dX @ self.R_mat.to(dev))
        return out.float()

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "s": self.s, **self.extra}


class PlatosKey(BaseAffineMap):
    """Exact Plato's Key (Eq. 1): z_hat = mu_B + s (z - mu_A) R with s = ||Y||_F / ||X||_F."""

    name = "platos_key"

    def fit(self, Z_A: Tensor, Z_B: Tensor) -> "PlatosKey":
        X, Y = self._center(Z_A, Z_B)
        self.R_mat, S = orthogonal_procrustes(X, Y)
        self.s = float(Y.norm() / X.norm().clamp_min(1e-300))
        self.extra.update(n_fit=int(X.shape[0]), d_A=int(X.shape[1]), d_B=int(Y.shape[1]))
        return self


class PCAProcrustes(BaseAffineMap):
    """Plato's Key restricted to top-r principal subspaces of A and B."""

    name = "pca_procrustes"

    def __init__(self, rank: int = 256) -> None:
        super().__init__()
        self.rank = int(rank)

    def fit(self, Z_A: Tensor, Z_B: Tensor) -> "PCAProcrustes":
        X, Y = self._center(Z_A, Z_B)
        r = min(self.rank, X.shape[1], Y.shape[1], max(1, X.shape[0] - 1))
        P_A, _ = pca_basis(X, r)
        P_B, _ = pca_basis(Y, r)
        Xr, Yr = X @ P_A, Y @ P_B
        R_core, _ = orthogonal_procrustes(Xr, Yr)
        self.R_mat = P_A @ R_core @ P_B.T
        self.s = float(Yr.norm() / Xr.norm().clamp_min(1e-300))
        self.extra.update(rank_used=r, n_fit=int(X.shape[0]))
        return self


class UnrotatedMap(BaseAffineMap):
    """Negative control: norm-matched identity/truncation without rotation."""

    name = "unrotated"

    def fit(self, Z_A: Tensor, Z_B: Tensor) -> "UnrotatedMap":
        X, Y = self._center(Z_A, Z_B)
        d_A, d_B = X.shape[1], Y.shape[1]
        d_min = min(d_A, d_B)
        R = torch.zeros(d_A, d_B, dtype=DTYPE, device=X.device)
        R[:d_min, :d_min] = torch.eye(d_min, dtype=DTYPE, device=X.device)
        self.R_mat = R
        self.s = float(Y.norm() / X.norm().clamp_min(1e-300))
        return self


class RandomOrthMap(BaseAffineMap):
    """Negative control: Haar-random semi-orthogonal rotation with matched mean & scale."""

    name = "random_orth"

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.seed = int(seed)

    def fit(self, Z_A: Tensor, Z_B: Tensor) -> "RandomOrthMap":
        X, Y = self._center(Z_A, Z_B)
        self.R_mat = haar_orthogonal(X.shape[1], Y.shape[1], seed=self.seed).to(X.device)
        self.s = float(Y.norm() / X.norm().clamp_min(1e-300))
        return self


class ShuffledKeyMap(BaseAffineMap):
    """Negative control: Plato's Key fit on randomly permuted pairings."""

    name = "shuffled"

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.seed = int(seed)

    def fit(self, Z_A: Tensor, Z_B: Tensor) -> "ShuffledKeyMap":
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(Z_B.shape[0], generator=g, device=Z_B.device)
        X, Y = self._center(Z_A, Z_B[perm])
        self.R_mat, _ = orthogonal_procrustes(X, Y)
        self.s = float(Y.norm() / X.norm().clamp_min(1e-300))
        return self


def effective_rank(X: Tensor) -> float:
    """Participation ratio (sum(lambda)^2 / sum(lambda^2)) of centered activations."""
    Xc = f64(X) - f64(X).mean(0, keepdim=True)
    _, S, _ = svd_checked(Xc)
    ev = S**2
    denom = float((ev**2).sum())
    return float((ev.sum() ** 2) / denom) if denom > 0 else 0.0


def principal_angle_summary(U1: Tensor, U2: Tensor) -> dict[str, float]:
    """Principal angles between two orthonormal bases U1 [d, k1], U2 [d, k2]."""
    _, cos_theta, _ = svd_checked(f64(U1).T @ f64(U2))
    cos_theta = cos_theta.clamp(0.0, 1.0)
    angles_deg = torch.rad2deg(torch.acos(cos_theta))
    return {
        "mean_cos": float(cos_theta.mean()),
        "mean_cos_sq": float((cos_theta**2).mean()),
        "max_cos": float(cos_theta.max()),
        "min_cos": float(cos_theta.min()),
        "mean_angle_deg": float(angles_deg.mean()),
        "median_angle_deg": float(angles_deg.median()),
    }


def _row_cosine(A: Tensor, B: Tensor) -> Tensor:
    Af, Bf = f64(A), f64(B)
    num = (Af * Bf).sum(dim=-1)
    den = (Af.norm(dim=-1) * Bf.norm(dim=-1)).clamp_min(1e-300)
    return num / den


def subspace_geometry_report(
    key_facts: PlatosKey,
    key_ops: PlatosKey,
    X_facts_test: Tensor,
    X_ops_test: Tensor,
    Y_facts_test: Optional[Tensor] = None,
    Y_ops_test: Optional[Tensor] = None,
    ks: tuple[int, ...] = (16, 32, 64, 128),
) -> dict[str, Any]:
    """Nullspace-safe geometric comparison of R_facts vs. R_ops on active data subspaces."""
    assert key_facts.R_mat is not None and key_ops.R_mat is not None
    R_f = f64(key_facts.R_mat)
    R_o = f64(key_ops.R_mat)
    d_min = min(R_f.shape[0], R_f.shape[1])

    # 1. Global Frobenius cosine (note: includes nullspace, reported for completeness)
    global_cos = float((R_f * R_o).sum() / max(d_min, 1))

    # 2. Active-vector mapped agreement (nullspace-free!):
    # Do R_facts and R_ops send the same held-out vectors to the same directions in B?
    Xf = f64(X_facts_test) - f64(key_facts.mu_A)
    Xo = f64(X_ops_test) - f64(key_ops.mu_A)
    cos_on_facts = _row_cosine(Xf @ R_f, Xf @ R_o)
    cos_on_ops = _row_cosine(Xo @ R_f, Xo @ R_o)

    # Also compare directly against ground-truth target states in B if provided
    target_metrics: dict[str, float] = {}
    if Y_facts_test is not None:
        Yf = f64(Y_facts_test) - f64(key_facts.mu_B)
        target_metrics["facts_true_cos_by_R_facts"] = float(_row_cosine(Xf @ R_f, Yf).mean())
        target_metrics["facts_true_cos_by_R_ops"] = float(_row_cosine(Xf @ R_o, Yf).mean())
    if Y_ops_test is not None:
        Yo = f64(Y_ops_test) - f64(key_ops.mu_B)
        target_metrics["ops_true_cos_by_R_ops"] = float(_row_cosine(Xo @ R_o, Yo).mean())
        target_metrics["ops_true_cos_by_R_facts"] = float(_row_cosine(Xo @ R_f, Yo).mean())

    # 3. Principal angles between donor fact subspace and donor verb subspace
    angles_by_k: dict[str, dict[str, float]] = {}
    max_k_avail = min(Xf.shape[0] - 1, Xo.shape[0] - 1, Xf.shape[1])
    for k in ks:
        if k > max_k_avail:
            continue
        Uf, _ = pca_basis(Xf, k)
        Uo, _ = pca_basis(Xo, k)
        angles_by_k[str(k)] = principal_angle_summary(Uf, Uo)

    return {
        "global_matrix_cos": global_cos,
        "scale_facts": key_facts.s,
        "scale_ops": key_ops.s,
        "mapped_agreement_on_facts_cos": float(cos_on_facts.mean()),
        "mapped_agreement_on_ops_cos": float(cos_on_ops.mean()),
        "eff_rank_donor_facts": effective_rank(X_facts_test),
        "eff_rank_donor_ops": effective_rank(X_ops_test),
        "donor_subspace_principal_angles": angles_by_k,
        **target_metrics,
    }
