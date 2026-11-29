#!/usr/bin/env python3
"""
gate2.py (v2)
Gate 2 astrophysical false-positive vetting module for RAVEN S56+ survivors.

v2 upgrades addressing real-data confirmed-planet failure modes:
  1. Local continuous ephemeris + duration refinement (fixes Gate 1 ~T14/5 grid
     mis-centring and RAVEN juliet_tdur mismatch before odd/even & secondary tests).
  2. Partial/gapped transit rejection (requires >=70% in-transit cadence coverage
     and >=5 OOT points on BOTH left and right sides) + empirical per-transit
     Welch scatter + 20% fractional mismatch requirement + min 2 transits/parity
     for hard odd/even kills (fixes SNR 50-200 spot/detrend false flags).
  3. Secondary eclipse scan [0.30, 0.70] upgraded with transit-masked empirical
     FAP (eliminates ~100-trial look-elsewhere), leave-one-out single-glitch
     immunity, and sec_depth / pri_depth >= 0.08 guard (protects hot Jupiters).
  4. Grazing planet protection: V-shape alone is a CONCERN (flag_v_shape=True),
     only escalating to FAIL_V_SHAPE when implied Rp > 2.0 RJup (given optional
     target_rstar_rsun) or depth > 40,000 ppm if R* is unknown.
  5. Preserves the exact run_gate2(...) signature (with optional target_rstar_rsun
     appended) and Gate2Result fields for drop-in compatibility.

Dependencies:
  - numpy, scipy

Usage:
  python3 gate2.py --benchmark
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Neighbour:
    """A single Gaia DR3 neighbour near the target star."""
    ra: float                    # deg
    dec: float                   # deg
    gmag: float                  # Gaia G magnitude
    source_id: str = ""


@dataclass
class NeighbourDilutionResult:
    """Result of the Gaia neighbour dilution check."""
    n_neighbours_checked: int
    n_flagged_neb: int
    min_required_depth_frac: float
    worst_neighbour_sep_arcsec: float
    worst_neighbour_dmag: float
    worst_neighbour_id: str
    flagged_neb: bool
    per_neighbour: List[Dict[str, float]] = field(default_factory=list)


@dataclass
class Gate2Result:
    """Structured Gate 2 vetting output for one candidate."""
    tic_id: Optional[int]
    # Odd/even
    odd_depth_ppm: float
    even_depth_ppm: float
    odd_even_sigma: float
    flag_odd_even: bool
    # Secondary eclipse
    sec_phase: float
    sec_depth_ppm: float
    sec_snr: float
    flag_secondary: bool
    # Morphology (V vs U)
    ingress_frac: float
    t14_fit_hr: float
    v_vs_u_delta_chi2: float
    flag_v_shape: bool
    # Gaia neighbour dilution
    neb_result: Optional[NeighbourDilutionResult]
    flag_neb_blend: bool
    # Optional TPF centroid
    centroid_shift_px: Optional[float]
    centroid_shift_sigma: Optional[float]
    flag_centroid: bool
    # Red noise
    red_noise_beta: float
    # Overall disposition
    disposition: str
    # v2 diagnostics (defaulted for backwards compatibility)
    refined_period: float = 0.0
    refined_t_ref: float = 0.0
    sec_fap: float = 1.0
    odd_even_frac_diff: float = 0.0
    n_odd_clean: int = 0
    n_even_clean: int = 0
    implied_rp_rjup: Optional[float] = None
    concerns: List[str] = field(default_factory=list)
    neb_centroid: Optional[Any] = None


# ---------------------------------------------------------------------------
# 1. Exact Pont+2006 local-OOT boxcar red-noise beta
# ---------------------------------------------------------------------------

def estimate_boxcar_red_noise_beta(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    duration_days: float,
    period: float,
    t_ref: float,
) -> float:
    """
    Pont (2006) local-boxcar red-noise factor beta >= 1.0 evaluated on
    non-overlapping out-of-transit probes (masking primary and phase 0.5).
    """
    phase = ((time - t_ref + 0.5 * period) % period) / period
    d_pri = np.abs(phase - 0.5) * period
    d_sec = np.minimum(phase, 1.0 - phase) * period
    oot_mask = (d_pri > 0.75 * duration_days) & (d_sec > 0.75 * duration_days)

    t_o = time[oot_mask]
    f_o = flux[oot_mask]
    e_o = flux_err[oot_mask]
    if len(t_o) < 40:
        return 1.0

    inv_var = 1.0 / (e_o ** 2)
    cs_w = np.concatenate([[0.0], np.cumsum(inv_var)])
    cs_wf = np.concatenate([[0.0], np.cumsum(inv_var * f_o)])

    probes = np.arange(
        t_o[0] + 2.5 * duration_days, t_o[-1] - 2.5 * duration_days, 1.5 * duration_days
    )
    if len(probes) < 12:
        return 1.0

    hd = 0.5 * duration_days
    oi = 0.75 * duration_days
    oo = 2.5 * duration_days

    in_lo = np.searchsorted(t_o, probes - hd, side="left")
    in_hi = np.searchsorted(t_o, probes + hd, side="right")
    l_lo = np.searchsorted(t_o, probes - oo, side="left")
    l_hi = np.searchsorted(t_o, probes - oi, side="right")
    r_lo = np.searchsorted(t_o, probes + oi, side="left")
    r_hi = np.searchsorted(t_o, probes + oo, side="right")

    valid = ((in_hi - in_lo) >= 5) & ((l_hi - l_lo) >= 5) & ((r_hi - r_lo) >= 5)
    if np.sum(valid) < 10:
        return 1.0

    sw_in = cs_w[in_hi[valid]] - cs_w[in_lo[valid]]
    swf_in = cs_wf[in_hi[valid]] - cs_wf[in_lo[valid]]
    sw_oot = (cs_w[l_hi[valid]] - cs_w[l_lo[valid]]) + (cs_w[r_hi[valid]] - cs_w[r_lo[valid]])
    swf_oot = (cs_wf[l_hi[valid]] - cs_wf[l_lo[valid]]) + (cs_wf[r_hi[valid]] - cs_wf[r_lo[valid]])

    d_probe = (swf_oot / sw_oot) - (swf_in / sw_in)
    sig_white = np.sqrt((1.0 / sw_in) + (1.0 / sw_oot))
    z_probe = d_probe / sig_white

    beta = float(np.median(np.abs(z_probe - np.median(z_probe)))) / 0.67448975
    return float(max(1.0, beta))


# ---------------------------------------------------------------------------
# 2. Trapezoid model & local continuous ephemeris/duration refinement (H2 + H5)
# ---------------------------------------------------------------------------

def _trapezoid_model(
    phase_days: np.ndarray, depth: float, t14: float, f_ing: float, t_off: float = 0.0
) -> np.ndarray:
    """Symmetric trapezoid flux model: f_ing = T12 / (T14 / 2) in [0.02, 1.0]."""
    half_dur = 0.5 * t14
    t_ing = np.clip(f_ing, 0.02, 1.0) * half_dur
    half_flat = max(0.0, half_dur - t_ing)
    ap = np.abs(phase_days - t_off)
    dip = np.zeros_like(ap)
    dip[ap <= half_flat] = depth
    ing = (ap > half_flat) & (ap < half_dur)
    if t_ing > 1e-8:
        dip[ing] = depth * (half_dur - ap[ing]) / t_ing
    return 1.0 - dip


def refine_ephemeris_and_shape(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    period_init: float,
    t_ref_init: float,
    dur_init: float,
    depth_init_ppm: float,
    beta: float,
) -> Tuple[float, float, float, float, float, float]:
    """
    Jointly refine (period, t_ref, depth, t14, f_ing) around the coarse Gate 1
    grid solution using local-OOT normalized transit cutouts, plus compute
    delta_chi2 against a fixed U-shaped template (f_ing <= 0.25).

    Returns: (p_ref, t_ref, depth_frac, t14_fit, f_ing_fit, v_vs_u_delta_chi2)
    """
    phase0 = ((time - t_ref_init + 0.5 * period_init) % period_init) - 0.5 * period_init
    win = np.abs(phase0) <= 2.5 * dur_init
    if np.sum(win) < 25:
        return period_init, t_ref_init, depth_init_ppm * 1e-6, dur_init, 0.2, 0.0

    epoch_k = np.rint((time - t_ref_init) / period_init).astype(np.int64)
    t_all, f_all, e_all = [], [], []
    for k in np.unique(epoch_k[win]):
        km = (epoch_k == k) & win
        oot = km & (np.abs(phase0) >= 0.90 * dur_init)
        if np.sum(oot) < 8:
            continue
        med_oot = float(np.median(flux[oot]))
        if med_oot <= 0:
            continue
        t_all.append(time[km])
        f_all.append(flux[km] / med_oot)
        e_all.append((flux_err[km] * beta) / med_oot)

    if not t_all:
        return period_init, t_ref_init, depth_init_ppm * 1e-6, dur_init, 0.2, 0.0

    t_f = np.concatenate(t_all)
    f_f = np.concatenate(f_all)
    e_f = np.concatenate(e_all)

    span = max(float(t_f[-1] - t_f[0]), period_init)
    n_cyc = max(1.0, span / period_init)
    dp_bound = min(0.05 * period_init, (0.6 * dur_init) / n_cyc)
    dt_bound = min(0.5 * period_init, 0.75 * dur_init)
    d0 = max(depth_init_ppm * 1e-6, 1e-4)

    def resid(theta: np.ndarray) -> np.ndarray:
        dp, dt, d, t14, f_ing = theta
        p_c = period_init + dp
        t_c = t_ref_init + dt
        ph = ((t_f - t_c + 0.5 * p_c) % p_c) - 0.5 * p_c
        return (f_f - _trapezoid_model(ph, d, t14, f_ing, 0.0)) / e_f

    res_free = least_squares(
        resid,
        x0=[0.0, 0.0, d0, dur_init, 0.30],
        bounds=(
            [-dp_bound, -dt_bound, 0.0, 0.35 * dur_init, 0.02],
            [+dp_bound, +dt_bound, 0.5, 2.20 * dur_init, 1.00],
        ),
        max_nfev=250,
    )
    dp_f, dt_f, d_f, t14_f, f_ing_f = res_free.x
    chi2_free = float(np.sum(res_free.fun ** 2))

    # Fixed U-shape comparison (f_ing <= 0.25) at refined ephemeris
    res_u = least_squares(
        resid,
        x0=[dp_f, dt_f, max(d_f, 1e-4), t14_f, 0.15],
        bounds=(
            [-dp_bound, -dt_bound, 0.0, 0.35 * dur_init, 0.02],
            [+dp_bound, +dt_bound, 0.5, 2.20 * dur_init, 0.25],
        ),
        max_nfev=200,
    )
    chi2_u = float(np.sum(res_u.fun ** 2))
    dchi2 = chi2_u - chi2_free

    return (
        float(period_init + dp_f),
        float(t_ref_init + dt_f),
        float(d_f),
        float(t14_f),
        float(f_ing_f),
        float(dchi2),
    )


# ---------------------------------------------------------------------------
# 3. Clean per-transit depth extractor (rejects partial/gapped transits)
# ---------------------------------------------------------------------------

def _per_transit_depths_clean(
    time: np.ndarray,
    flux: np.ndarray,
    inv_var: np.ndarray,
    period: float,
    t_center: float,
    duration_days: float,
    cadence_days: float,
    min_in_coverage: float = 0.70,
    min_side_oot_pts: int = 5,
    parity: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Measure individual transit depths d_k and white-noise errors e_k, strictly
    rejecting partial transits near data gaps (requires >=70% expected in-transit
    cadences AND >=5 OOT points on BOTH left and right sides).
    """
    t_min, t_max = float(time[0]), float(time[-1])
    k_lo = int(math.floor((t_min - t_center) / period)) - 1
    k_hi = int(math.ceil((t_max - t_center) / period)) + 1
    ks = np.arange(k_lo, k_hi + 1, dtype=np.int64)
    if parity is not None:
        ks = ks[(ks % 2) == parity]
    if len(ks) == 0:
        return np.array([]), np.array([])

    mids = t_center + ks * period
    hd = 0.5 * duration_days
    oi = 0.75 * duration_days
    oo = 2.5 * duration_days

    cs_w = np.concatenate([[0.0], np.cumsum(inv_var)])
    cs_wf = np.concatenate([[0.0], np.cumsum(inv_var * flux)])

    in_lo = np.searchsorted(time, mids - hd, side="left")
    in_hi = np.searchsorted(time, mids + hd, side="right")
    l_lo = np.searchsorted(time, mids - oo, side="left")
    l_hi = np.searchsorted(time, mids - oi, side="right")
    r_lo = np.searchsorted(time, mids + oi, side="left")
    r_hi = np.searchsorted(time, mids + oo, side="right")

    expected_in = max(3.0, duration_days / max(cadence_days, 1e-6))
    min_in = max(3, int(round(min_in_coverage * expected_in)))

    sw_in = cs_w[in_hi] - cs_w[in_lo]
    sw_l = cs_w[l_hi] - cs_w[l_lo]
    sw_r = cs_w[r_hi] - cs_w[r_lo]

    valid = (
        ((in_hi - in_lo) >= min_in)
        & ((l_hi - l_lo) >= min_side_oot_pts)
        & ((r_hi - r_lo) >= min_side_oot_pts)
        & (sw_in > 0.0)
        & (sw_l > 0.0)
        & (sw_r > 0.0)
    )
    if not np.any(valid):
        return np.array([]), np.array([])

    sw_in = sw_in[valid]
    swf_in = (cs_wf[in_hi[valid]] - cs_wf[in_lo[valid]])
    sw_l = sw_l[valid]
    swf_l = (cs_wf[l_hi[valid]] - cs_wf[l_lo[valid]])
    sw_r = sw_r[valid]
    swf_r = (cs_wf[r_hi[valid]] - cs_wf[r_lo[valid]])

    oot_mean = 0.5 * ((swf_l / sw_l) + (swf_r / sw_r))
    oot_var = 0.25 * ((1.0 / sw_l) + (1.0 / sw_r))
    in_mean = swf_in / sw_in
    in_var = 1.0 / sw_in

    d_k = oot_mean - in_mean
    e_k = np.sqrt(in_var + oot_var)
    return d_k, e_k


# ---------------------------------------------------------------------------
# 4. Odd/Even (H1 fixed), Secondary Eclipse with empirical FAP + LOO (H3 fixed)
# ---------------------------------------------------------------------------

def check_odd_even_v2(
    time: np.ndarray,
    flux: np.ndarray,
    inv_var: np.ndarray,
    period: float,
    t_ref: float,
    duration_days: float,
    cadence_days: float,
    beta: float,
    sigma_threshold: float = 3.5,
    min_frac_diff: float = 0.20,
) -> Tuple[float, float, float, float, int, int, bool, Optional[str]]:
    """
    Empirical-scatter odd/even check on complete, two-sided-OOT transits.
    - Uses max(formal_beta_err, empirical_SEM_of_individual_transits) per parity.
    - Requires BOTH oe_sigma >= 3.5 AND fractional depth mismatch >= 20% AND
      at least 2 clean transits in each parity for a hard kill.
    """
    d_odd_k, e_odd_k = _per_transit_depths_clean(
        time, flux, inv_var, period, t_ref, duration_days, cadence_days, parity=1
    )
    d_even_k, e_even_k = _per_transit_depths_clean(
        time, flux, inv_var, period, t_ref, duration_days, cadence_days, parity=0
    )
    n_odd, n_even = len(d_odd_k), len(d_even_k)
    if n_odd == 0 or n_even == 0:
        return 0.0, 0.0, 0.0, 0.0, n_odd, n_even, False, None

    def _combine(dk: np.ndarray, ek: np.ndarray) -> Tuple[float, float]:
        w = 1.0 / (ek ** 2)
        mean = float(np.sum(w * dk) / np.sum(w))
        formal = beta * math.sqrt(1.0 / float(np.sum(w)))
        if len(dk) >= 2:
            emp_sem = float(np.std(dk, ddof=1) / math.sqrt(len(dk)))
            if len(dk) >= 4:
                mad_sem = (
                    float(np.median(np.abs(dk - np.median(dk)))) / 0.67448975
                ) / math.sqrt(len(dk))
                emp_sem = max(emp_sem, mad_sem)
            err = max(formal, emp_sem)
        else:
            err = math.hypot(formal, 0.08 * abs(mean))
        return mean, err

    m_odd, s_odd = _combine(d_odd_k, e_odd_k)
    m_even, s_even = _combine(d_even_k, e_even_k)

    denom_err = math.hypot(s_odd, s_even)
    oe_sigma = abs(m_odd - m_even) / denom_err if denom_err > 0 else 0.0
    max_d = max(abs(m_odd), abs(m_even), 1e-7)
    frac_diff = abs(m_odd - m_even) / max_d

    concern = None
    if min(n_odd, n_even) >= 2:
        flag = (oe_sigma >= sigma_threshold) and (frac_diff >= min_frac_diff)
    else:
        flag = False
        if (oe_sigma >= sigma_threshold) and (frac_diff >= 0.30):
            concern = f"odd_even_low_n (n={n_odd}/{n_even}, sigma={oe_sigma:.1f}, frac={frac_diff:.2f})"

    return m_odd * 1e6, m_even * 1e6, oe_sigma, frac_diff, n_odd, n_even, flag, concern


def _scan_secondary_grid(
    time: np.ndarray,
    flux: np.ndarray,
    inv_var: np.ndarray,
    period: float,
    t_ref: float,
    duration_days: float,
    phases: np.ndarray,
    beta: float,
    min_in_pts: int = 5,
) -> Tuple[float, float, float, float]:
    """
    Fast prefix-sum scan over secondary phases [0.30, 0.70] with strict
    positive-weight guards (safe when transits are zero-weighted for null FAP).
    Returns (best_phase, best_depth_frac, best_snr_red, loo_snr_red).
    """
    t_min, t_max = float(time[0]), float(time[-1])
    k_lo = int(math.floor((t_min - t_ref) / period)) - 1
    k_hi = int(math.ceil((t_max - t_ref) / period)) + 1
    ks = np.arange(k_lo, k_hi + 1, dtype=np.float64)

    mids = (t_ref + phases[:, None] * period) + ks[None, :] * period
    hd = 0.5 * duration_days
    oi = 0.75 * duration_days
    oo = 2.5 * duration_days

    cs_w = np.concatenate([[0.0], np.cumsum(inv_var)])
    cs_wf = np.concatenate([[0.0], np.cumsum(inv_var * flux)])

    in_lo = np.searchsorted(time, mids - hd, side="left")
    in_hi = np.searchsorted(time, mids + hd, side="right")
    l_lo = np.searchsorted(time, mids - oo, side="left")
    l_hi = np.searchsorted(time, mids - oi, side="right")
    r_lo = np.searchsorted(time, mids + oi, side="left")
    r_hi = np.searchsorted(time, mids + oo, side="right")

    raw_sw_in = cs_w[in_hi] - cs_w[in_lo]
    raw_sw_l = cs_w[l_hi] - cs_w[l_lo]
    raw_sw_r = cs_w[r_hi] - cs_w[r_lo]

    valid = (
        ((in_hi - in_lo) >= min_in_pts)
        & ((l_hi - l_lo) >= 5)
        & ((r_hi - r_lo) >= 5)
        & (raw_sw_in > 0.0)
        & (raw_sw_l > 0.0)
        & (raw_sw_r > 0.0)
    )
    sw_in = np.where(valid, raw_sw_in, 1.0)
    swf_in = np.where(valid, cs_wf[in_hi] - cs_wf[in_lo], 0.0)
    sw_l = np.where(valid, raw_sw_l, 1.0)
    swf_l = np.where(valid, cs_wf[l_hi] - cs_wf[l_lo], 0.0)
    sw_r = np.where(valid, raw_sw_r, 1.0)
    swf_r = np.where(valid, cs_wf[r_hi] - cs_wf[r_lo], 0.0)

    d_k = 0.5 * ((swf_l / sw_l) + (swf_r / sw_r)) - (swf_in / sw_in)
    v_k = (1.0 / sw_in) + 0.25 * ((1.0 / sw_l) + (1.0 / sw_r))
    iv_k = np.where(valid, 1.0 / v_k, 0.0)

    den = np.sum(iv_k, axis=1)
    num = np.sum(d_k * iv_k, axis=1)
    n_ep = np.sum(valid, axis=1)
    ok = (den > 0.0) & (n_ep >= 1)
    safe_den = np.where(ok, den, 1.0)
    depths = np.where(ok, num / safe_den, 0.0)
    snrs = np.where(ok, (depths * np.sqrt(safe_den)) / beta, 0.0)

    bi = int(np.argmax(snrs))
    best_snr = float(snrs[bi])
    best_d = float(depths[bi])
    best_phi = float(phases[bi])

    v_row = valid[bi]
    if int(np.sum(v_row)) >= 2:
        dk_row = d_k[bi, v_row]
        iv_row = iv_k[bi, v_row]
        drop_idx = int(np.argmax(dk_row))
        mask_loo = np.ones(len(dk_row), dtype=bool)
        mask_loo[drop_idx] = False
        den_loo = float(np.sum(iv_row[mask_loo]))
        num_loo = float(np.sum(dk_row[mask_loo] * iv_row[mask_loo]))
        loo_snr = (num_loo / math.sqrt(den_loo)) / beta if den_loo > 0 else 0.0
    else:
        loo_snr = 0.0

    return best_phi, best_d, best_snr, loo_snr


def check_secondary_eclipse_v2(
    time: np.ndarray,
    flux: np.ndarray,
    inv_var: np.ndarray,
    period: float,
    t_ref: float,
    duration_days: float,
    pri_depth_frac: float,
    beta: float,
    phase_min: float = 0.30,
    phase_max: float = 0.70,
    snr_threshold: float = 4.5,
    fap_threshold: float = 0.01,
    min_depth_ratio: float = 0.08,
    n_null_shifts: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float, float, bool]:
    """
    Secondary eclipse check with:
      1. Empirical FAP via primary+secondary-masked circular shifts + flux inversion
         over the EXACT same [0.30, 0.70] phase scan (kills ~100-trial look-elsewhere).
         Both shift and invert null counts >= 120 so min FAP = 1/121 < 0.01.
      2. Leave-one-out SNR >= 2.0 (kills single-glitch false alarms at low n_transits).
      3. Ratio guard 0.08 <= sec_depth / pri_depth <= 1.25.
    """
    if rng is None:
        rng = np.random.default_rng(123)

    step_phi = max(0.0025, (duration_days / 4.0) / period)
    phases = np.arange(phase_min, phase_max + 0.5 * step_phi, step_phi)

    best_phi, best_d, best_snr, loo_snr = _scan_secondary_grid(
        time, flux, inv_var, period, t_ref, duration_days, phases, beta
    )

    ph_pri = np.abs(((time - t_ref + 0.5 * period) % period) - 0.5 * period)
    ph_sec = np.abs(((time - (t_ref + best_phi * period) + 0.5 * period) % period) - 0.5 * period)
    iv_masked = inv_var.copy()
    iv_masked[(ph_pri <= 0.75 * duration_days) | (ph_sec <= 0.75 * duration_days)] = 0.0

    n_pts = len(flux)
    cadence = float(np.median(np.diff(time))) if n_pts > 1 else 200.0 / 86400.0
    min_shift = max(10, int(round(3.0 * duration_days / max(cadence, 1e-6))))
    if n_pts <= 2 * min_shift:
        min_shift = max(1, n_pts // 10)

    n_sh = max(120, n_null_shifts)
    shifts = rng.integers(min_shift, max(min_shift + 1, n_pts - min_shift), size=n_sh)
    null_shift = np.empty(n_sh)
    for j, s in enumerate(shifts):
        _, _, s_snr, _ = _scan_secondary_grid(
            time, np.roll(flux, int(s)), np.roll(iv_masked, int(s)),
            period, t_ref, duration_days, phases, beta,
        )
        null_shift[j] = s_snr
    fap_shift = float((1 + np.sum(null_shift >= best_snr)) / (1 + n_sh))

    flux_inv = 2.0 - flux
    n_inv = max(120, n_null_shifts // 2)
    inv_shifts = rng.integers(0, n_pts, size=n_inv)
    inv_shifts[0] = 0
    null_inv = np.empty(n_inv)
    for j, s in enumerate(inv_shifts):
        _, _, s_snr, _ = _scan_secondary_grid(
            time, np.roll(flux_inv, int(s)), np.roll(iv_masked, int(s)),
            period, t_ref, duration_days, phases, beta,
        )
        null_inv[j] = s_snr
    fap_inv = float((1 + np.sum(null_inv >= best_snr)) / (1 + n_inv))
    sec_fap = max(fap_shift, fap_inv)

    depth_ratio = best_d / max(pri_depth_frac, 1e-7)
    flag = (
        (best_snr >= snr_threshold)
        and (sec_fap <= fap_threshold)
        and (loo_snr >= 2.0)
        and (min_depth_ratio <= depth_ratio <= 1.25)
    )
    return best_phi, best_d * 1e6, best_snr, sec_fap, bool(flag)


# ---------------------------------------------------------------------------
# 5. Gaia neighbour dilution & optional TPF centroid
# ---------------------------------------------------------------------------

def check_gaia_neighbour_dilution(
    target_ra: float,
    target_dec: float,
    target_gmag: float,
    obs_depth_ppm: float,
    neighbours: Sequence[Any],
    search_radius_arcsec: float = 63.0,
    psf_sigma_arcsec: float = 18.0,
    max_eb_depth_frac: float = 0.50,
) -> NeighbourDilutionResult:
    """Compute required neighbour eclipse depth; flag if any neighbour <= 50%."""
    cos_dec = math.cos(math.radians(target_dec))
    obs_depth = max(obs_depth_ppm * 1e-6, 1e-7)

    parsed = []
    for nb in neighbours:
        if isinstance(nb, Neighbour):
            ra, dec, gmag, sid = nb.ra, nb.dec, nb.gmag, nb.source_id
        elif isinstance(nb, dict):
            ra, dec, gmag = float(nb["ra"]), float(nb["dec"]), float(nb["gmag"])
            sid = str(nb.get("source_id", ""))
        else:
            ra, dec, gmag = float(nb.ra), float(nb.dec), float(nb.gmag)
            sid = str(getattr(nb, "source_id", ""))

        sep = math.hypot((ra - target_ra) * cos_dec * 3600.0, (dec - target_dec) * 3600.0)
        if sep < 0.1 or sep > search_radius_arcsec:
            continue
        dmag = gmag - target_gmag
        fr = 10.0 ** (-0.4 * dmag)
        w = 1.0 if sep <= 10.5 else math.exp(-0.5 * ((sep - 10.5) / psf_sigma_arcsec) ** 2)
        parsed.append((sep, dmag, fr, w, sid, ra, dec))

    total_flux_norm = 1.0 + sum(p[3] * p[2] for p in parsed)
    per_nb, min_req, worst_sep, worst_dmag, worst_id, n_flagged = [], np.inf, np.nan, np.nan, "", 0

    for sep, dmag, fr, w, sid, ra, dec in parsed:
        eff_frac = (w * fr) / total_flux_norm
        req_depth = obs_depth / eff_frac if eff_frac > 0 else np.inf
        flagged = req_depth <= max_eb_depth_frac
        if flagged:
            n_flagged += 1
        if req_depth < min_req:
            min_req, worst_sep, worst_dmag, worst_id = req_depth, sep, dmag, sid
        per_nb.append(
            {
                "sep_arcsec": round(sep, 2),
                "dmag": round(dmag, 2),
                "weight": round(w, 3),
                "req_depth_frac": float(req_depth),
                "flagged": bool(flagged),
                "ra": ra,
                "dec": dec,
                "source_id": sid,
            }
        )

    return NeighbourDilutionResult(
        n_neighbours_checked=len(parsed),
        n_flagged_neb=n_flagged,
        min_required_depth_frac=float(min_req),
        worst_neighbour_sep_arcsec=float(worst_sep),
        worst_neighbour_dmag=float(worst_dmag),
        worst_neighbour_id=worst_id,
        flagged_neb=(n_flagged > 0),
        per_neighbour=per_nb,
    )


def check_tpf_centroid_offset(
    tpf_time: np.ndarray,
    tpf_flux_cube: np.ndarray,
    period: float,
    t_ref: float,
    duration_days: float,
    min_shift_px: float = 0.20,
    sigma_threshold: float = 3.5,
) -> Tuple[float, float, bool]:
    """Flux-weighted in-transit vs local-OOT centroid shift with >=0.20 px floor."""
    phase_d = np.abs(((tpf_time - t_ref + 0.5 * period) % period) - 0.5 * period)
    in_m = phase_d <= 0.5 * duration_days
    oot_m = (phase_d >= 0.75 * duration_days) & (phase_d <= 2.5 * duration_days)
    if np.sum(in_m) < 5 or np.sum(oot_m) < 15:
        return 0.0, 0.0, False

    h, w = tpf_flux_cube.shape[1], tpf_flux_cube.shape[2]
    yy, xx = np.mgrid[0:h, 0:w]
    tot = np.sum(tpf_flux_cube, axis=(1, 2))
    valid = np.isfinite(tot) & (tot > 0)
    cx = np.where(valid, np.sum(tpf_flux_cube * xx[None, :, :], axis=(1, 2)) / np.where(valid, tot, 1.0), np.nan)
    cy = np.where(valid, np.sum(tpf_flux_cube * yy[None, :, :], axis=(1, 2)) / np.where(valid, tot, 1.0), np.nan)

    in_v = in_m & np.isfinite(cx) & np.isfinite(cy)
    oot_v = oot_m & np.isfinite(cx) & np.isfinite(cy)
    if np.sum(in_v) < 5 or np.sum(oot_v) < 15:
        return 0.0, 0.0, False

    dx = float(np.median(cx[in_v]) - np.median(cx[oot_v]))
    dy = float(np.median(cy[in_v]) - np.median(cy[oot_v]))
    shift = math.hypot(dx, dy)
    sx = float(np.std(cx[oot_v])) * math.sqrt(1.0 / np.sum(in_v) + 1.0 / np.sum(oot_v))
    sy = float(np.std(cy[oot_v])) * math.sqrt(1.0 / np.sum(in_v) + 1.0 / np.sum(oot_v))
    sig = shift / max(math.hypot(sx, sy), 1e-6)
    return shift, sig, bool((shift >= min_shift_px) and (sig >= sigma_threshold))


# ---------------------------------------------------------------------------
# 6. Unified Gate 2 runner (exact signature preserved + optional R*)
# ---------------------------------------------------------------------------

def run_gate2(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    period: float,
    t_ref: float,
    duration_days: float,
    obs_depth_ppm: float,
    tic_id: Optional[int] = None,
    target_ra: Optional[float] = None,
    target_dec: Optional[float] = None,
    target_gmag: Optional[float] = None,
    neighbours: Optional[Sequence[Any]] = None,
    tpf_time: Optional[np.ndarray] = None,
    tpf_flux_cube: Optional[np.ndarray] = None,
    target_rstar_rsun: Optional[float] = None,
    diffimg_cutouts: Optional[Sequence[Any]] = None,
) -> Gate2Result:
    """Run all Gate 2 v2 astrophysical false-positive checks."""
    good = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
    time, flux, flux_err = time[good], flux[good], flux_err[good]
    order = np.argsort(time)
    time, flux, flux_err = time[order], flux[order], flux_err[order]

    med_f = float(np.median(flux))
    if med_f != 0:
        flux = flux / med_f
        flux_err = flux_err / abs(med_f)

    dt = np.diff(time)
    pos_dt = dt[dt > 0]
    cadence_d = float(np.median(pos_dt)) if len(pos_dt) > 0 else 200.0 / 86400.0

    cont = dt < 3.0 * cadence_d
    if np.sum(cont) >= 10:
        pt_scatter = float(np.median(np.abs(np.diff(flux)[cont]))) / (0.67448975 * math.sqrt(2.0))
        flux_err = np.maximum(flux_err, pt_scatter)
    inv_var = 1.0 / (flux_err ** 2)

    beta = estimate_boxcar_red_noise_beta(time, flux, flux_err, duration_days, period, t_ref)

    # Step 1: Refine (P, t_ref, depth, t14, f_ing) from coarse Gate 1 grid (H2 + H5)
    p_ref, t_ref_fit, d_fit, t14_fit, f_ing, dchi2 = refine_ephemeris_and_shape(
        time, flux, flux_err, period, t_ref, duration_days, obs_depth_ppm, beta
    )
    eff_depth_frac = max(d_fit, obs_depth_ppm * 1e-6, 1e-5)

    # Step 2: Empirical-scatter odd/even on complete, two-sided-OOT transits (H1)
    d_odd, d_even, oe_sig, oe_frac, n_odd, n_even, flag_oe, oe_concern = check_odd_even_v2(
        time, flux, inv_var, p_ref, t_ref_fit, t14_fit, cadence_d, beta
    )

    # Step 3: Secondary eclipse scan with empirical FAP + LOO glitch immunity (H3)
    sec_phi, sec_d, sec_snr, sec_fap, flag_sec = check_secondary_eclipse_v2(
        time, flux, inv_var, p_ref, t_ref_fit, t14_fit, eff_depth_frac, beta
    )

    # Step 4: V-shape morphology -> CONCERN unless implied Rp > 2.0 RJup (H4)
    concerns: List[str] = []
    if oe_concern:
        concerns.append(oe_concern)

    is_v_morph = (f_ing >= 0.75) and (dchi2 >= 9.0)
    implied_rp_rjup: Optional[float] = None
    if target_rstar_rsun is not None and target_rstar_rsun > 0:
        implied_rp_rjup = float(target_rstar_rsun * 9.731 * math.sqrt(eff_depth_frac))
        v_kills = is_v_morph and (implied_rp_rjup > 2.0)
    else:
        v_kills = is_v_morph and (eff_depth_frac > 0.04)

    if is_v_morph and not v_kills:
        concerns.append(f"grazing_v_shape (f_ing={f_ing:.2f}, dchi2={dchi2:.1f})")

    # Step 5: Gaia neighbour dilution
    neb_res = None
    flag_neb = False
    if (
        neighbours is not None
        and target_ra is not None
        and target_dec is not None
        and target_gmag is not None
    ):
        neb_res = check_gaia_neighbour_dilution(
            target_ra, target_dec, target_gmag, eff_depth_frac * 1e6, neighbours
        )
        flag_neb = neb_res.flagged_neb

    # Step 6: Optional TPF centroid
    c_shift, c_sig, flag_c = None, None, False
    if tpf_time is not None and tpf_flux_cube is not None:
        c_shift, c_sig, flag_c = check_tpf_centroid_offset(
            tpf_time, tpf_flux_cube, p_ref, t_ref_fit, t14_fit
        )

    # Amendment v1.2: a dilution-possible neighbour alone no longer kills; FAIL_NEB_BLEND needs
    # difference-image centroid evidence pointing at that neighbour (diffimg_centroid.py).
    neb_cen = None
    if neb_res is not None:
        from diffimg_centroid import evaluate_neb_centroid

        neb_cen = evaluate_neb_centroid(
            diffimg_cutouts or [], p_ref, t_ref_fit, t14_fit, target_ra, target_dec, neb_res.per_neighbour
        )
        flag_neb = neb_cen.kill_neb
        flag_c = flag_c or neb_cen.kill_uncatalogued
        concerns.extend(neb_cen.labels)

    if flag_oe or flag_sec:
        disp = "FAIL_EB_OE_SEC"
    elif flag_c:
        disp = "FAIL_CENTROID"
    elif flag_neb:
        disp = "FAIL_NEB_BLEND"
    elif v_kills:
        disp = "FAIL_V_SHAPE"
    else:
        disp = "PASS_PLANET_CANDIDATE"

    return Gate2Result(
        tic_id=tic_id,
        odd_depth_ppm=d_odd,
        even_depth_ppm=d_even,
        odd_even_sigma=oe_sig,
        flag_odd_even=flag_oe,
        sec_phase=sec_phi,
        sec_depth_ppm=sec_d,
        sec_snr=sec_snr,
        flag_secondary=flag_sec,
        ingress_frac=f_ing,
        t14_fit_hr=t14_fit * 24.0,
        v_vs_u_delta_chi2=dchi2,
        flag_v_shape=is_v_morph,
        neb_result=neb_res,
        flag_neb_blend=flag_neb,
        centroid_shift_px=c_shift,
        centroid_shift_sigma=c_sig,
        flag_centroid=flag_c,
        red_noise_beta=beta,
        disposition=disp,
        refined_period=p_ref,
        refined_t_ref=t_ref_fit,
        sec_fap=sec_fap,
        odd_even_frac_diff=oe_frac,
        n_odd_clean=n_odd,
        n_even_clean=n_even,
        implied_rp_rjup=implied_rp_rjup,
        concerns=concerns,
        neb_centroid=neb_cen,
    )


# ---------------------------------------------------------------------------
# 7. Stress benchmark reproducing real-data failure modes
# ---------------------------------------------------------------------------

def _sim_stress_lc(n_sectors: int = 2, white_ppm: float = 600.0, red_ppm: float = 220.0, rng=None):
    cad_d = 200.0 / 86400.0
    parts = []
    for s in range(n_sectors):
        t0 = 3400.0 + s * 28.0
        parts.append(np.arange(t0, t0 + 13.0, cad_d))
        parts.append(np.arange(t0 + 14.2, t0 + 27.4, cad_d))
    time = np.concatenate(parts)
    n = len(time)
    sw = white_ppm * 1e-6
    nw = rng.normal(0.0, sw, size=n)
    phi = math.exp(-cad_d / (6.0 / 24.0))
    si = (red_ppm * 1e-6) * math.sqrt(max(1e-12, 1.0 - phi ** 2))
    innov = rng.normal(0.0, si, size=n)
    nr = np.empty(n)
    v = 0.0
    for i in range(n):
        v = phi * v + innov[i]
        nr[i] = v
    flux = 1.0 + nw + nr

    # Inject 1 unclipped single-epoch residual downward glitch (like QLP/edge ramp)
    if rng.random() < 0.4:
        g_idx = int(rng.integers(200, n - 200))
        flux[g_idx : g_idx + 20] -= float(rng.uniform(800e-6, 2500e-6))

    return time, flux, np.full(n, sw)


def _inject_real_like(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    dur: float,
    depth_odd_ppm: float,
    depth_even_ppm: float,
    f_ing: float,
    per_transit_jitter_frac: float = 0.05,
    sec_depth_ppm: float = 0.0,
    sec_phase: float = 0.5,
    rng=None,
) -> np.ndarray:
    out = flux.copy()
    epoch_k = np.rint((time - t0) / period).astype(np.int64)
    phase_d = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    for k in np.unique(epoch_k):
        km = epoch_k == k
        base_d = depth_odd_ppm if (k % 2 == 1) else depth_even_ppm
        d_k = max(0.0, base_d * float(rng.normal(1.0, per_transit_jitter_frac)))
        out[km] *= _trapezoid_model(phase_d[km], d_k * 1e-6, dur, f_ing, 0.0)
    if sec_depth_ppm > 0:
        p_sec = ((time - (t0 + sec_phase * period) + 0.5 * period) % period) - 0.5 * period
        out *= _trapezoid_model(p_sec, sec_depth_ppm * 1e-6, dur, f_ing, 0.0)
    return out


def run_stress_benchmark(n_per_class: int = 30, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    ra0, dec0, g0 = 150.0, 20.0, 12.6

    classes = ["Planet_Stress", "Planet_Grazing", "EB_OE_Sec", "EB_VShape_Big", "Blended_NEB"]
    preds = ["PASS_PLANET_CANDIDATE", "FAIL_EB_OE_SEC", "FAIL_V_SHAPE", "FAIL_NEB_BLEND"]
    cm = {c: {p: 0 for p in preds} for c in classes}

    for cls in classes:
        for _ in range(n_per_class):
            is_oe_eb = (cls == "EB_OE_Sec") and (rng.random() >= 0.5)
            period = float(rng.uniform(2.5, 7.5)) if is_oe_eb else float(rng.uniform(2.8, 12.5))
            t0_true = 3400.0 + float(rng.uniform(0.5, period))
            dur_true = float(rng.uniform(2.2, 3.8)) / 24.0
            time, flux, ferr = _sim_stress_lc(n_sectors=2, white_ppm=600.0, red_ppm=220.0, rng=rng)

            dt_mis = float(rng.choice([-1.0, 1.0]) * rng.uniform(20.0, 35.0)) / (24.0 * 60.0)
            dp_mis = float(rng.uniform(-1.0, 1.0) * (10.0 / (24.0 * 60.0)) / max(1.0, 50.0 / period))
            dur_in = dur_true * float(rng.uniform(0.85, 1.15))

            rstar = 1.0
            if cls == "Planet_Stress":
                depth = float(rng.uniform(900.0, 14000.0))
                flux = _inject_real_like(time, flux, period, t0_true, dur_true, depth, depth, f_ing=0.18, rng=rng)
                nbs = [Neighbour(ra0 + 0.012, dec0 + 0.005, g0 + 6.0, "faint1")]
            elif cls == "Planet_Grazing":
                depth = float(rng.uniform(8000.0, 20000.0))
                flux = _inject_real_like(time, flux, period, t0_true, dur_true, depth, depth, f_ing=float(rng.uniform(0.78, 0.90)), rng=rng)
                nbs = [Neighbour(ra0 + 0.012, dec0 + 0.005, g0 + 6.0, "faint1")]
            elif cls == "EB_OE_Sec":
                depth = float(rng.uniform(1500.0, 6000.0))
                if not is_oe_eb:
                    sec_d = float(rng.uniform(0.30, 0.70)) * depth
                    sec_phi = float(rng.uniform(0.35, 0.65))
                    flux = _inject_real_like(time, flux, period, t0_true, dur_true, depth, depth, f_ing=0.25, sec_depth_ppm=sec_d, sec_phase=sec_phi, rng=rng)
                else:
                    flux = _inject_real_like(time, flux, period, t0_true, dur_true, depth, 0.55 * depth, f_ing=0.25, rng=rng)
                nbs = [Neighbour(ra0 + 0.012, dec0, g0 + 6.0, "faint1")]
            elif cls == "EB_VShape_Big":
                depth = float(rng.uniform(48000.0, 90000.0))
                flux = _inject_real_like(time, flux, period, t0_true, dur_true, depth, depth, f_ing=float(rng.uniform(0.85, 1.0)), rng=rng)
                nbs = [Neighbour(ra0 + 0.012, dec0, g0 + 6.0, "faint1")]
            else:
                depth = float(rng.uniform(1000.0, 3000.0))
                flux = _inject_real_like(time, flux, period, t0_true, dur_true, depth, depth, f_ing=0.25, rng=rng)
                sep_deg = float(rng.uniform(12.0, 26.0)) / 3600.0
                nbs = [Neighbour(ra0 + sep_deg, dec0, g0 + float(rng.uniform(1.0, 2.8)), "bright_neb")]

            res = run_gate2(
                time, flux, ferr, period + dp_mis, t0_true + dt_mis, dur_in, depth,
                target_ra=ra0, target_dec=dec0, target_gmag=g0, neighbours=nbs,
                target_rstar_rsun=rstar,
            )
            cm[cls][res.disposition] += 1

    print(f"Gate 2 v2 Stress Confusion Table (N={n_per_class}/class, +-20-35m mis-centred, 5% jitter, glitches)\n")
    header = f"{'True Class':<15} | {'PASS_PC':>8} | {'FAIL_OE_SEC':>11} | {'FAIL_V_SHP':>10} | {'FAIL_NEB':>8} | {'Target Metric':>13}"
    print(header)
    print("-" * len(header))
    for cls in classes:
        row = cm[cls]
        if cls.startswith("Planet"):
            metric = f"{100.0 * (n_per_class - row['PASS_PLANET_CANDIDATE']) / n_per_class:5.1f}% FP"
        else:
            metric = f"{100.0 * (n_per_class - row['PASS_PLANET_CANDIDATE']) / n_per_class:5.1f}% Det"
        print(
            f"{cls:<15} | {row['PASS_PLANET_CANDIDATE']:8d} | {row['FAIL_EB_OE_SEC']:11d} | "
            f"{row['FAIL_V_SHAPE']:10d} | {row['FAIL_NEB_BLEND']:8d} | {metric:>13}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gate 2 v2 astrophysical FP vetting.")
    parser.add_argument("--benchmark", action="store_true", help="Run stress benchmark.")
    parser.add_argument("--n-per-class", type=int, default=30, help="Trials per class.")
    args = parser.parse_args()
    run_stress_benchmark(n_per_class=args.n_per_class)