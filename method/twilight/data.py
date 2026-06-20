"""Data preparation for Twilight (method_v14 Sections 4-5, POC subset).

Builds the per-station tensors the model consumes: twin-space normalization
(Policy B), token-input time features, sliding windows, the three artificial
masking regimes, and the anchor-fill rule. The gate's static quality buffer is
derived from provenance (P_eff) inside the model, not built here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# The four missing-pattern categories (order = evaluation.metrics.GAP_CATEGORIES)
# and whether each masks all variables together (co) or one variable (each).
CATEGORIES = ["random", "long-gap-only", "co-missing-only", "long-gap-co-missing"]
CAT_CODE = {c: i for i, c in enumerate(CATEGORIES)}
_CAT_IS_CO = {
    "random": False,
    "long-gap-only": False,
    "co-missing-only": True,
    "long-gap-co-missing": True,
}
# Default cell-share splits (TEST/VAL representative; TRAIN oversamples hard (d))
# and per-category gap-length ranges (hours). short/long boundary = 72h.
DEFAULT_VAL_SHARES = {
    "random": 0.10,
    "long-gap-only": 0.25,
    "co-missing-only": 0.25,
    "long-gap-co-missing": 0.40,
}
DEFAULT_TRAIN_SHARES = {
    "random": 0.05,
    "long-gap-only": 0.20,
    "co-missing-only": 0.20,
    "long-gap-co-missing": 0.55,
}
DEFAULT_LENGTHS = {
    "random": [1, 72],
    "long-gap-only": [73, 336],
    "co-missing-only": [3, 72],
    "long-gap-co-missing": [73, 1440],
}


@dataclass
class Bundle:
    """Everything the model and training loop need for one station."""

    X_phys: np.ndarray  # (T, D)  AWS in physical units, NaN at missing
    X_norm: np.ndarray  # (T, D)  normalized AWS, NaN at missing
    M: np.ndarray  # (T, D)  bool observation mask, True = observed
    E_norm: np.ndarray  # (T, D_e) normalized ERA5 (twin-space), always finite
    time_feat: np.ndarray  # (T, 5)  cyclic time features
    mu_x: np.ndarray  # (D,)
    sigma_x: np.ndarray  # (D,)
    is_twin: np.ndarray  # (D,) bool
    pi_e2a: np.ndarray  # (D_e,) int  ERA5 idx -> AWS idx
    pi_a2e: np.ndarray  # (D,)  int  AWS idx -> ERA5 idx, or -1
    R: np.ndarray  # (D, D) bool symmetric relationship adjacency, diagonal True
    VAL: np.ndarray  # (T, D) bool, True = held-out validation cell (twilight-internal)
    VAL_codes: np.ndarray  # (T, D) int8, category code 0-3 at VAL cells, -1 elsewhere
    aws_variables: list[str]
    era5_variables: list[str]
    index: pd.DatetimeIndex  # aligned hourly timestamps, length T

    @property
    def T(self) -> int:
        return self.X_norm.shape[0]

    @property
    def D(self) -> int:
        return self.X_norm.shape[1]

    @property
    def D_e(self) -> int:
        return self.E_norm.shape[1]


def build_twin_index(
    aws_variables: list[str], era5_variables: list[str], twin: dict[str, str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize the twin mapping pi as index arrays.

    twin maps an ERA5 variable name to its AWS variable name.
    """
    a_idx = {v: i for i, v in enumerate(aws_variables)}
    pi_e2a = np.array([a_idx[twin[e]] for e in era5_variables], dtype=np.int64)
    pi_a2e = np.full(len(aws_variables), -1, dtype=np.int64)
    for d_e, e in enumerate(era5_variables):
        pi_a2e[a_idx[twin[e]]] = d_e
    is_twin = pi_a2e != -1
    return is_twin, pi_e2a, pi_a2e


def build_relationship_matrix(
    aws_variables: list[str], relationships: list | None
) -> np.ndarray:
    """(D, D) bool symmetric adjacency R (paper Input 1); diagonal True by
    convention. Edges come from a hand-authored (var_a, var_b) list and are
    symmetrized. R[i, j] = 0 is just 'no structural prior', not a hard ban."""
    D = len(aws_variables)
    a_idx = {v: i for i, v in enumerate(aws_variables)}
    R = np.eye(D, dtype=bool)
    for a, b in relationships or []:
        if a in a_idx and b in a_idx:
            R[a_idx[a], a_idx[b]] = True
            R[a_idx[b], a_idx[a]] = True
    return R


def _time_features(index: pd.DatetimeIndex) -> np.ndarray:
    """5-D token time features (method_v14 Section 5.2).

    The 5th feature (local position in window) is filled per window at slice
    time; here we precompute the 4 absolute-timestamp cyclic features and leave
    a placeholder column that the windower overwrites.
    """
    hour = index.hour.to_numpy()
    doy = index.dayofyear.to_numpy()
    feat = np.zeros((len(index), 5), dtype=np.float32)
    feat[:, 0] = np.sin(2 * np.pi * hour / 24)
    feat[:, 1] = np.cos(2 * np.pi * hour / 24)
    feat[:, 2] = np.sin(2 * np.pi * doy / 365.25)
    feat[:, 3] = np.cos(2 * np.pi * doy / 365.25)
    # column 4 (pos_in_window / window_len) is set per window in iter_windows
    return feat


def prepare(
    gappy: pd.DataFrame,
    era5: pd.DataFrame,
    aws_variables: list[str],
    era5_variables: list[str],
    twin: dict[str, str],
    relationships: list | None = None,
    *,
    val_frac: float = 0.06,
    val_shares: dict | None = None,
    val_lengths: dict | None = None,
    mask_seed: int = 0,
) -> Bundle:
    """Align the two frames on time and build the normalized Bundle.

    ERA5 is assumed already in AWS-comparable physical units (the upstream ETL
    converts e.g. t2m K -> degC), so no unit conversion happens here.

    A frozen held-out VAL cell set (the masking policy; twilight-internal) is
    drawn here from the observed cells with the TEST composition. It is disjoint
    from TEST by construction (TEST is already absent from ``gappy``), excluded
    from the normalization stats (TRAIN POOL = observed - VAL), and is restored
    as model context only at inference time.
    """
    g = gappy.set_index("time")[aws_variables]
    e = era5.set_index("time")[era5_variables]
    df = g.join(e, how="inner")  # shared hourly index
    index = df.index

    X_phys = df[aws_variables].to_numpy(dtype=np.float64)  # (T, D), NaN at missing
    E_phys = df[era5_variables].to_numpy(dtype=np.float64)  # (T, D_e), finite
    M = ~np.isnan(X_phys)

    is_twin, pi_e2a, pi_a2e = build_twin_index(aws_variables, era5_variables, twin)

    vrng = np.random.default_rng(int(mask_seed))
    val_budget = int(round(float(val_frac) * int(M.sum())))
    VAL, VAL_codes = sample_category_mask(
        M,
        val_budget,
        val_shares or DEFAULT_VAL_SHARES,
        val_lengths or DEFAULT_LENGTHS,
        vrng,
    )
    pool = M & ~VAL  # TRAIN POOL: observed cells the model may train on

    # Policy B: per-AWS-variable z-score from TRAIN POOL cells only (exclude VAL;
    # TEST is already NaN in gappy). ERA5 normalized by its AWS twin's stats.
    X_pool = np.where(pool, X_phys, np.nan)
    mu_x = np.nanmean(X_pool, axis=0)
    sigma_x = np.nanstd(X_pool, axis=0) + 1e-6
    X_norm = (X_phys - mu_x) / sigma_x  # NaN preserved at missing
    E_norm = np.empty_like(E_phys, dtype=np.float64)
    for d_e in range(len(era5_variables)):
        d = pi_e2a[d_e]
        E_norm[:, d_e] = (E_phys[:, d_e] - mu_x[d]) / sigma_x[d]

    return Bundle(
        X_phys=X_phys,
        X_norm=X_norm.astype(np.float32),
        M=M,
        E_norm=E_norm.astype(np.float32),
        time_feat=_time_features(index),
        mu_x=mu_x.astype(np.float32),
        sigma_x=sigma_x.astype(np.float32),
        is_twin=is_twin,
        pi_e2a=pi_e2a,
        pi_a2e=pi_a2e,
        R=build_relationship_matrix(aws_variables, relationships),
        VAL=VAL,
        VAL_codes=VAL_codes,
        aws_variables=aws_variables,
        era5_variables=era5_variables,
        index=index,
    )


def window_starts(T_total: int, window_len: int, stride: int) -> list[int]:
    """Start indices for sliding windows; always includes the final flush-right
    window so the tail of the record is covered."""
    if T_total <= window_len:
        return [0]
    starts = list(range(0, T_total - window_len + 1, stride))
    last = T_total - window_len
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_X_tilde(
    X_norm: np.ndarray,
    E_norm: np.ndarray,
    M_eff: np.ndarray,
    is_twin: np.ndarray,
    pi_a2e: np.ndarray,
) -> np.ndarray:
    """Anchor-fill (method_v14 Section 5.1): observed cells keep their value;
    missing twinned cells take the ERA5 anchor; missing untwinned cells take 0.
    """
    anchor = np.where(
        is_twin[None, :], E_norm[:, np.where(pi_a2e >= 0, pi_a2e, 0)], 0.0
    )
    return np.where(M_eff, np.nan_to_num(X_norm, nan=0.0), anchor).astype(np.float32)


def provenance(M_eff: np.ndarray, is_twin: np.ndarray) -> np.ndarray:
    """0 = observed, 1 = twin-filled, 2 = zero-filled (method_v14 Section 4.5)."""
    P = np.where(M_eff, 0, np.where(is_twin[None, :], 1, 2))
    return P.astype(np.int64)


def _draw_len(rng: np.random.Generator, spec) -> int:
    if isinstance(spec, (list, tuple)):
        return int(rng.integers(spec[0], spec[1] + 1))
    return int(spec)


def _place_time(
    rng: np.random.Generator, occupied: np.ndarray, length: int, buffer: int
) -> int | None:
    """Random start whose [start-buffer, start+length+buffer] span is unoccupied."""
    n = len(occupied)
    if length > n:
        return None
    for _ in range(1000):
        start = int(rng.integers(0, n - length + 1))
        lo, hi = max(0, start - buffer), min(n, start + length + buffer)
        if not occupied[lo:hi].any():
            return start
    return None


def sample_category_mask(
    allowed: np.ndarray,
    budget_cells: int,
    shares: dict,
    lengths: dict,
    rng: np.random.Generator,
    buffer: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Place four-category gap events on ``allowed`` (T, D bool) cells until each
    category's cell budget (share * budget_cells) is filled (masking policy).

    Events are placed at non-overlapping (buffered) time spans; "co" categories
    mask all variables, "each" one random variable. Only allowed cells are
    hidden, so an event spanning holes (TEST / VAL / real gaps) hides just the
    allowed cells in it; long events may span the whole record. Returns
    (hidden, codes): hidden[t, d] True = masked; codes[t, d] = category code 0-3
    at masked cells, -1 elsewhere.
    """
    T, D = allowed.shape
    hidden = np.zeros((T, D), dtype=bool)
    codes = np.full((T, D), -1, dtype=np.int8)
    occupied = np.zeros(T, dtype=bool)  # non-overlapping placement in time

    for cat in CATEGORIES:
        code = CAT_CODE[cat]
        cat_budget = float(shares.get(cat, 0.0)) * budget_cells
        masked, fails = 0, 0
        while masked < cat_budget:
            length = min(_draw_len(rng, lengths[cat]), T)
            start = _place_time(rng, occupied, length, buffer)
            if start is None:
                fails += 1
                if fails >= 200:
                    break  # allowed cells too sparse / record too full
                continue
            cols = range(D) if _CAT_IS_CO[cat] else (int(rng.integers(D)),)
            for d in cols:
                rows = start + np.flatnonzero(allowed[start : start + length, d])
                if rows.size:
                    hidden[rows, d] = True
                    codes[rows, d] = code
                    masked += int(rows.size)
            occupied[start : start + length] = True

    return hidden, codes
