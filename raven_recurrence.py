#!/usr/bin/env python3
"""
raven_recurrence.py
Out-of-sample posterior-predictive transit recurrence search & injection-recovery
completeness harness for TESS FFI light curves (RAVEN S1-55 -> S56+ follow-up).

Core capabilities:
  1. Posterior-predictive (P, T0) window construction with exact epoch propagation.
  2. Exact O(G * M) vectorized prefix-sum matched-filter search with per-transit
     local out-of-transit (OOT) baseline subtraction and Pont+2006 red-noise scaling.
  3. Empirical False-Alarm Probability (FAP) via transit-masked circular phase-shifts
     & flux inversion evaluated inside the EXACT same search window (preserving red
     noise while avoiding self-contamination when sigma_T is a large fraction of P).
  4. Synthetic injection-recovery harness producing a calibrated completeness curve
     and null false-positive rate check.
  5. Optional MAST/lightkurve loader (`--tic`) for running on real TESS S56+ data.

Dependencies:
  - Core / synthetic mode: numpy (standard scientific Python)
  - Real MAST mode (--tic): lightkurve (pip install lightkurve)

Usage:
  python3 raven_recurrence.py --benchmark
  python3 raven_recurrence.py --tic 123456789 --period 5.1234 --period-err 0.00025 \
      --t0 1700.123 --t0-err 0.008 --duration-hr 2.8 --depth-ppm 850
"""

from __future__ import annotations

import argparse
import math
import time as pytime
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CandidatePrior:
    """RAVEN (or juliet) discovery ephemeris and transit shape prior."""
    period: float               # Orbital period P (days)
    period_err: float           # 1-sigma uncertainty on P (days)
    t0: float                   # Discovery mid-transit epoch T0 (BTJD, days)
    t0_err: float               # 1-sigma uncertainty on T0 (days)
    duration_days: float        # Transit duration T14 (days)
    depth_ppm: float            # Expected transit depth (ppm)
    depth_err_ppm: float = 0.0  # 1-sigma depth uncertainty (ppm), optional
    tic_id: Optional[int] = None


@dataclass
class SearchResult:
    """Output of a posterior-predictive recurrence search."""
    best_period: float
    best_t0: float
    best_t_ref: float
    depth_ppm: float
    depth_err_ppm: float
    snr_white: float
    snr_red: float
    red_noise_beta: float
    fap_shift: float
    fap_invert: float
    fap_combined: float
    n_transits_covered: int
    n_in_transit_pts: int
    n_grid_trials: int
    sigma_t_ref_hr: float
    depth_zscore: float
    passed_gate1: bool


# ---------------------------------------------------------------------------
# 1. Red-noise factor (Pont et al. 2006)
# ---------------------------------------------------------------------------

def estimate_red_noise_beta(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    duration_days: float,
    cadence_days: Optional[float] = None,
) -> float:
    """
    Estimate the Pont et al. (2006) red-noise inflation factor beta >= 1.0
    by comparing the empirical MAD-based scatter of duration-binned residuals
    against the white-noise expectation.
    """
    if len(time) < 20:
        return 1.0
    dt = np.diff(time)
    if cadence_days is None:
        pos = dt[dt > 0]
        cadence_days = float(np.median(pos)) if len(pos) > 0 else 200.0 / 86400.0

    # Robust point-to-point white-noise scatter via first differences
    df = np.diff(flux)
    contiguous = dt < 3.0 * cadence_days
    if np.sum(contiguous) < 10:
        return 1.0
    sigma_pt = float(np.median(np.abs(df[contiguous] - np.median(df[contiguous])))) / (
        0.67448975 * math.sqrt(2.0)
    )
    sigma_pt = max(sigma_pt, float(np.median(flux_err)), 1e-7)

    # Bin into non-overlapping duration-width chunks
    bin_ids = np.floor((time - time[0]) / duration_days).astype(np.int64)
    uniq, inv, counts = np.unique(bin_ids, return_inverse=True, return_counts=True)
    n_expected = max(1.0, duration_days / cadence_days)
    valid = counts >= max(3, int(0.5 * n_expected))
    if np.sum(valid) < 8:
        return 1.0

    bin_means = np.zeros(len(uniq), dtype=np.float64)
    np.add.at(bin_means, inv, flux)
    bin_means /= counts
    valid_means = bin_means[valid]
    valid_counts = counts[valid]

    # Local 5-bin running median detrend (matches local OOT baseline timescale)
    padded = np.pad(valid_means, 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 5)
    resid = valid_means - np.median(windows, axis=1)

    sigma_binned_emp = float(np.median(np.abs(resid - np.median(resid)))) / 0.67448975
    sigma_binned_white = sigma_pt / math.sqrt(float(np.median(valid_counts)))
    if sigma_binned_white <= 0:
        return 1.0
    return float(max(1.0, sigma_binned_emp / sigma_binned_white))


# ---------------------------------------------------------------------------
# 2. Posterior-predictive window builder & vectorized prefix-sum evaluator
# ---------------------------------------------------------------------------

def build_posterior_predictive_grid(
    prior: CandidatePrior,
    time: np.ndarray,
    n_sigma: float = 3.0,
    oversample: float = 5.0,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Build a decorrelated (period, t_ref) search grid inside the n_sigma
    posterior-predictive window at the mean out-of-sample epoch.

    Returns:
        t_ref_nom: nominal mid-transit time near median(time)
        sigma_t_ref: 1-sigma propagated timing uncertainty at t_ref_nom (days)
        p_grid: 1D array of trial periods (length G)
        tref_grid: 1D array of trial mid-transit times at reference epoch (length G)
    """
    t_mid_obs = float(np.median(time))
    k_ref = int(round((t_mid_obs - prior.t0) / prior.period))
    t_ref_nom = prior.t0 + k_ref * prior.period
    sigma_t_ref = math.hypot(prior.t0_err, abs(k_ref) * prior.period_err)

    half_win_t = min(n_sigma * sigma_t_ref, 0.5 * prior.period)
    step_t = max(prior.duration_days / oversample, 1e-4)
    n_t = max(1, int(math.ceil(half_win_t / step_t)))
    dt_vals = np.linspace(-half_win_t, half_win_t, 2 * n_t + 1)

    obs_span = float(time[-1] - time[0])
    n_cycles_obs = max(1.0, obs_span / prior.period)
    half_win_p = n_sigma * prior.period_err
    step_p = (prior.duration_days / oversample) / n_cycles_obs

    if half_win_p < 0.5 * step_p:
        dp_vals = np.array([0.0])
    else:
        n_p = int(math.ceil(half_win_p / step_p))
        dp_vals = np.linspace(-half_win_p, half_win_p, 2 * n_p + 1)

    p_list: List[float] = []
    tref_list: List[float] = []
    for dt_ref in dt_vals:
        valid_dp = []
        for dp in dp_vals:
            dt0 = dt_ref - k_ref * dp
            if prior.t0_err > 0 and prior.period_err > 0:
                chi2 = (dt0 / prior.t0_err) ** 2 + (dp / prior.period_err) ** 2
                if chi2 <= (n_sigma ** 2) + 1e-9:
                    valid_dp.append(dp)
            else:
                valid_dp.append(dp)
        if not valid_dp:
            dp_proj = np.clip(dt_ref / k_ref, -half_win_p, half_win_p) if k_ref != 0 else 0.0
            valid_dp = [float(dp_proj)]
        for dp in valid_dp:
            p_list.append(prior.period + dp)
            tref_list.append(t_ref_nom + dt_ref)

    return t_ref_nom, sigma_t_ref, np.asarray(p_list), np.asarray(tref_list)


def precompute_window_indices(
    time: np.ndarray,
    p_grid: np.ndarray,
    tref_grid: np.ndarray,
    duration_days: float,
) -> Dict[str, np.ndarray]:
    """
    Precompute exact sorted-array slice indices [lo, hi) for in-transit and
    left/right local OOT windows for every (P, t_ref) in the grid and every
    transit epoch covered by `time`. Enables O(G * M) evaluation across
    hundreds of null shifts without re-running searchsorted.
    """
    t_min, t_max = float(time[0]), float(time[-1])
    p_min = float(np.min(p_grid))
    k_lo = int(math.floor((t_min - float(np.max(tref_grid))) / p_min)) - 1
    k_hi = int(math.ceil((t_max - float(np.min(tref_grid))) / p_min)) + 1
    ks = np.arange(k_lo, k_hi + 1, dtype=np.float64)

    t_mid = tref_grid[:, None] + p_grid[:, None] * ks[None, :]
    hd = 0.5 * duration_days
    oot_in = 0.75 * duration_days
    oot_out = 2.5 * duration_days

    return {
        "in_lo": np.searchsorted(time, t_mid - hd, side="left"),
        "in_hi": np.searchsorted(time, t_mid + hd, side="right"),
        "l_lo": np.searchsorted(time, t_mid - oot_out, side="left"),
        "l_hi": np.searchsorted(time, t_mid - oot_in, side="right"),
        "r_lo": np.searchsorted(time, t_mid + oot_in, side="left"),
        "r_hi": np.searchsorted(time, t_mid + oot_out, side="right"),
    }


def evaluate_grid_prefix_sum(
    flux: np.ndarray,
    inv_var: np.ndarray,
    idx: Dict[str, np.ndarray],
    min_in_per_transit: int = 3,
    min_oot_per_transit: int = 10,
    min_total_in: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized exact per-transit local-OOT box-depth evaluation over all G grid
    trials simultaneously using prefix sums.
    Returns arrays of length G: (depth, depth_err_white, snr_white, n_transits, n_in_pts).
    """
    n = len(flux)
    cs_w = np.empty(n + 1, dtype=np.float64)
    cs_wf = np.empty(n + 1, dtype=np.float64)
    cs_w[0] = 0.0
    cs_wf[0] = 0.0
    np.cumsum(inv_var, out=cs_w[1:])
    np.cumsum(inv_var * flux, out=cs_wf[1:])

    in_lo, in_hi = idx["in_lo"], idx["in_hi"]
    l_lo, l_hi = idx["l_lo"], idx["l_hi"]
    r_lo, r_hi = idx["r_lo"], idx["r_hi"]

    n_in = in_hi - in_lo
    n_oot = (l_hi - l_lo) + (r_hi - r_lo)

    sw_in = cs_w[in_hi] - cs_w[in_lo]
    swf_in = cs_wf[in_hi] - cs_wf[in_lo]

    sw_oot = (cs_w[l_hi] - cs_w[l_lo]) + (cs_w[r_hi] - cs_w[r_lo])
    swf_oot = (cs_wf[l_hi] - cs_wf[l_lo]) + (cs_wf[r_hi] - cs_wf[r_lo])

    valid_k = (
        (n_in >= min_in_per_transit)
        & (n_oot >= min_oot_per_transit)
        & (sw_in > 0.0)
        & (sw_oot > 0.0)
    )

    safe_sw_in = np.where(valid_k, sw_in, 1.0)
    safe_sw_oot = np.where(valid_k, sw_oot, 1.0)
    d_k = (swf_oot / safe_sw_oot) - (swf_in / safe_sw_in)
    var_k = (1.0 / safe_sw_in) + (1.0 / safe_sw_oot)
    iv_k = np.where(valid_k, 1.0 / var_k, 0.0)

    den = np.sum(iv_k, axis=1)
    num = np.sum(d_k * iv_k, axis=1)
    n_tr = np.sum(valid_k, axis=1)
    tot_in = np.sum(np.where(valid_k, n_in, 0), axis=1)

    ok = (den > 0.0) & (n_tr >= 1) & (tot_in >= min_total_in)
    safe_den = np.where(ok, den, 1.0)
    depth = np.where(ok, num / safe_den, 0.0)
    depth_err = np.where(ok, np.sqrt(1.0 / safe_den), np.inf)
    snr = np.where(ok, depth / depth_err, 0.0)
    return depth, depth_err, snr, n_tr, tot_in


def run_recurrence_search(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    prior: CandidatePrior,
    n_sigma: float = 3.0,
    n_null_shifts: int = 250,
    snr_threshold: float = 5.0,
    fap_threshold: float = 0.01,
    max_depth_z: float = 3.5,
    rng: Optional[np.random.Generator] = None,
) -> SearchResult:
    """
    Execute the pre-registered Gate 1 posterior-predictive recurrence search
    with empirical FAP from transit-masked circular time-shifts + flux inversion.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    good = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
    time = np.asarray(time[good], dtype=np.float64)
    flux = np.asarray(flux[good], dtype=np.float64)
    flux_err = np.asarray(flux_err[good], dtype=np.float64)
    order = np.argsort(time)
    time, flux, flux_err = time[order], flux[order], flux_err[order]

    med_f = float(np.median(flux))
    if med_f != 0:
        flux = flux / med_f
        flux_err = flux_err / abs(med_f)

    inv_var = 1.0 / (flux_err ** 2)

    t_ref_nom, sigma_t_ref, p_grid, tref_grid = build_posterior_predictive_grid(
        prior, time, n_sigma=n_sigma
    )
    idx = precompute_window_indices(time, p_grid, tref_grid, prior.duration_days)

    depths, derrs_w, snrs_w, n_trs, tot_ins = evaluate_grid_prefix_sum(flux, inv_var, idx)
    best_i = int(np.argmax(snrs_w))
    p_best = float(p_grid[best_i])
    tref_best = float(tref_grid[best_i])
    d_best = float(depths[best_i])
    derr_w = float(derrs_w[best_i])
    snr_w = float(snrs_w[best_i])
    nt_best = int(n_trs[best_i])
    nin_best = int(tot_ins[best_i])

    # Local-boxcar red-noise beta (Neon, gate2.py), masked at the best-fit ephemeris
    from gate2 import estimate_boxcar_red_noise_beta

    beta = estimate_boxcar_red_noise_beta(time, flux, flux_err, prior.duration_days, p_best, tref_best)

    derr_red = derr_w * beta
    snr_red = snr_w / beta

    # Mask the best-fit candidate transits before circular-shift null generation
    # (prevents self-contamination when the 3-sigma window spans a large fraction of P)
    phase_best = np.abs(((time - tref_best + 0.5 * p_best) % p_best) - 0.5 * p_best)
    in_best = phase_best <= 0.65 * prior.duration_days
    flux_masked = flux.copy()
    iv_masked = inv_var.copy()
    iv_masked[in_best] = 0.0  # zero weight for masked transits

    # Empirical FAP 1: transit-masked circular phase-shifts (preserves red noise)
    n_pts = len(flux)
    cadence = float(np.median(np.diff(time))) if n_pts > 1 else 200.0 / 86400.0
    min_shift = max(10, int(round(3.0 * prior.duration_days / max(cadence, 1e-6))))
    if n_pts <= 2 * min_shift:
        min_shift = max(1, n_pts // 10)

    shifts = rng.integers(min_shift, max(min_shift + 1, n_pts - min_shift), size=n_null_shifts)
    null_shift_max = np.empty(n_null_shifts, dtype=np.float64)
    for j, s in enumerate(shifts):
        _, _, s_w, _, _ = evaluate_grid_prefix_sum(
            np.roll(flux_masked, int(s)), np.roll(iv_masked, int(s)), idx
        )
        null_shift_max[j] = float(np.max(s_w)) / beta
    fap_shift = float((1 + np.sum(null_shift_max >= snr_red)) / (1 + n_null_shifts))

    # Empirical FAP 2: flux inversion (2 - flux) + circular shifts (catches symmetric systematics)
    flux_inv = 2.0 - flux_masked
    n_inv = max(100, n_null_shifts // 2)
    inv_shifts = rng.integers(0, n_pts, size=n_inv)
    inv_shifts[0] = 0
    null_inv_max = np.empty(n_inv, dtype=np.float64)
    for j, s in enumerate(inv_shifts):
        _, _, s_w, _, _ = evaluate_grid_prefix_sum(
            np.roll(flux_inv, int(s)), np.roll(iv_masked, int(s)), idx
        )
        null_inv_max[j] = float(np.max(s_w)) / beta
    fap_invert = float((1 + np.sum(null_inv_max >= snr_red)) / (1 + n_inv))
    fap_combined = max(fap_shift, fap_invert)

    depth_ppm = d_best * 1e6
    depth_err_ppm = derr_red * 1e6
    comb_depth_err = math.hypot(depth_err_ppm, prior.depth_err_ppm)
    depth_z = (
        (depth_ppm - prior.depth_ppm) / comb_depth_err
        if (comb_depth_err > 0 and np.isfinite(comb_depth_err))
        else np.inf
    )

    k_ref = int(round((t_ref_nom - prior.t0) / prior.period))
    t0_best = tref_best - k_ref * p_best

    passed = (
        (snr_red >= snr_threshold)
        and (fap_combined <= fap_threshold)
        and (abs(depth_z) <= max_depth_z)
        and (nt_best >= 1)
    )

    return SearchResult(
        best_period=p_best,
        best_t0=t0_best,
        best_t_ref=tref_best,
        depth_ppm=depth_ppm,
        depth_err_ppm=depth_err_ppm,
        snr_white=snr_w,
        snr_red=snr_red,
        red_noise_beta=beta,
        fap_shift=fap_shift,
        fap_invert=fap_invert,
        fap_combined=fap_combined,
        n_transits_covered=nt_best,
        n_in_transit_pts=nin_best,
        n_grid_trials=len(p_grid),
        sigma_t_ref_hr=sigma_t_ref * 24.0,
        depth_zscore=depth_z,
        passed_gate1=passed,
    )


# ---------------------------------------------------------------------------
# 3. Synthetic TESS 200-s FFI generator & injection-recovery completeness harness
# ---------------------------------------------------------------------------

def generate_synthetic_tess_lc(
    t_start: float = 3400.0,
    n_sectors: int = 2,
    cadence_sec: float = 200.0,
    white_ppm: float = 1200.0,
    red_ppm: float = 300.0,
    red_tau_hr: float = 6.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate a TESS EM2/EM3 200-s FFI light curve (G ~ 12.6) with orbit
    downlink gaps (~1.2 d mid-sector) and AR(1) correlated red noise.
    """
    if rng is None:
        rng = np.random.default_rng()

    cadence_d = cadence_sec / 86400.0
    times_list = []
    for s in range(n_sectors):
        t0_s = t_start + s * 28.0
        times_list.append(np.arange(t0_s, t0_s + 13.0, cadence_d))
        times_list.append(np.arange(t0_s + 14.2, t0_s + 27.4, cadence_d))
    time = np.concatenate(times_list)
    n = len(time)

    sigma_w = white_ppm * 1e-6
    noise_w = rng.normal(0.0, sigma_w, size=n)

    phi = math.exp(-cadence_d / (red_tau_hr / 24.0))
    sigma_innov = (red_ppm * 1e-6) * math.sqrt(max(1e-12, 1.0 - phi ** 2))
    innov = rng.normal(0.0, sigma_innov, size=n)
    noise_r = np.empty(n, dtype=np.float64)
    val = 0.0
    for i in range(n):
        val = phi * val + innov[i]
        noise_r[i] = val

    flux = 1.0 + noise_w + noise_r
    flux_err = np.full(n, sigma_w, dtype=np.float64)
    return time, flux, flux_err


def inject_trapezoid_transit(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration_days: float,
    depth_ppm: float,
    ingress_frac: float = 0.15,
) -> np.ndarray:
    """Inject a symmetric trapezoidal transit into flux."""
    if depth_ppm <= 0:
        return flux.copy()
    depth = depth_ppm * 1e-6
    half_dur = 0.5 * duration_days
    half_flat = half_dur * (1.0 - 2.0 * ingress_frac)
    t_ing = max(1e-6, half_dur - half_flat)

    phase = np.abs(((time - t0 + 0.5 * period) % period) - 0.5 * period)
    dip = np.zeros_like(time)
    flat_mask = phase <= half_flat
    ing_mask = (phase > half_flat) & (phase < half_dur)
    dip[flat_mask] = depth
    dip[ing_mask] = depth * (half_dur - phase[ing_mask]) / t_ing
    return flux - dip


def run_injection_recovery_benchmark(
    snr_levels: Tuple[float, ...] = (0.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0),
    n_trials_per_level: int = 40,
    n_null_shifts: int = 200,
    seed: int = 2026,
) -> List[Dict[str, float]]:
    """
    Simulate RAVEN-like unfollowed candidates (P=6.42 d, T0=1800 BTJD, dur=3.0 h,
    out-of-sample S56+ at BTJD 3400 => ~250 cycles, sigma_T ~ 10.9 h) and measure
    completeness vs injected SNR + empirical null false-positive rate (SNR=0).
    """
    rng = np.random.default_rng(seed)

    p_nom = 6.4215
    p_err = 0.0018       # ~10.9 h 1-sigma timing drift over ~250 cycles
    t0_nom = 1800.25
    t0_err = 0.008       # ~11.5 min discovery epoch uncertainty
    dur_d = 3.0 / 24.0   # 3.0 hr
    white_ppm = 1200.0
    red_ppm = 300.0

    t_cal, f_cal, e_cal = generate_synthetic_tess_lc(
        t_start=3400.0, n_sectors=2, white_ppm=white_ppm, red_ppm=red_ppm, rng=rng
    )
    beta_cal = estimate_red_noise_beta(t_cal, f_cal, e_cal, dur_d)
    pts_per_transit = dur_d / (200.0 / 86400.0)
    n_transits_approx = 2 * 26.2 / p_nom
    sigma_depth_eff_ppm = (white_ppm * beta_cal) / math.sqrt(pts_per_transit * n_transits_approx)

    rows = []
    for target_snr in snr_levels:
        depth_ppm = target_snr * sigma_depth_eff_ppm
        recovered = 0
        rec_snrs = []
        rec_faps = []
        dt_errs_min = []

        for _ in range(n_trials_per_level):
            time, flux, flux_err = generate_synthetic_tess_lc(
                t_start=3400.0, n_sectors=2, white_ppm=white_ppm, red_ppm=red_ppm, rng=rng
            )
            p_true = float(rng.normal(p_nom, p_err))
            t0_true = float(rng.normal(t0_nom, t0_err))
            if target_snr > 0:
                flux = inject_trapezoid_transit(time, flux, p_true, t0_true, dur_d, depth_ppm)

            prior_depth = depth_ppm if target_snr > 0 else (6.0 * sigma_depth_eff_ppm)
            prior = CandidatePrior(
                period=p_nom,
                period_err=p_err,
                t0=t0_nom,
                t0_err=t0_err,
                duration_days=dur_d,
                depth_ppm=prior_depth,
                depth_err_ppm=0.20 * prior_depth,
            )

            res = run_recurrence_search(
                time,
                flux,
                flux_err,
                prior,
                n_sigma=3.0,
                n_null_shifts=n_null_shifts,
                snr_threshold=5.0,
                fap_threshold=0.01,
                max_depth_z=3.5,
                rng=rng,
            )

            if target_snr > 0:
                k_mid = round((res.best_t_ref - t0_true) / p_true)
                t_true_ref = t0_true + k_mid * p_true
                dt_min = abs(res.best_t_ref - t_true_ref) * 24.0 * 60.0
                if res.passed_gate1 and (dt_min <= 0.5 * dur_d * 24.0 * 60.0):
                    recovered += 1
                    dt_errs_min.append(dt_min)
            else:
                if res.passed_gate1:
                    recovered += 1

            rec_snrs.append(res.snr_red)
            rec_faps.append(res.fap_combined)

        rows.append(
            {
                "target_snr": float(target_snr),
                "depth_ppm": float(depth_ppm),
                "n_trials": n_trials_per_level,
                "recovered": recovered,
                "completeness": 100.0 * recovered / n_trials_per_level,
                "med_snr": float(np.median(rec_snrs)),
                "med_fap": float(np.median(rec_faps)),
                "med_dt_min": float(np.median(dt_errs_min)) if dt_errs_min else float("nan"),
                "beta_cal": beta_cal,
                "sigma_t_hr": res.sigma_t_ref_hr,
                "n_grid": res.n_grid_trials,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 4. Real MAST / lightkurve runner (for PI's laptop with internet access)
# ---------------------------------------------------------------------------

def load_mast_s56_plus(tic_id: int, authors: Tuple[str, ...] = ("TESS-SPOC", "QLP", "TGLC")):
    """
    Fetch and stitch TESS Sector >= 56 light curves from MAST via lightkurve.
    Tries preferred HLSP authors in order and returns (time, flux, flux_err, sectors, author).
    """
    import lightkurve as lk

    for author in authors:
        sr = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author=author)
        if len(sr) == 0:
            continue
        sec_nums = []
        keep_idx = []
        for idx, row in enumerate(sr.table):
            m_name = str(row["mission"])
            parts = m_name.split()
            sec = int(parts[-1]) if parts and parts[-1].isdigit() else -1
            if sec >= 56:
                keep_idx.append(idx)
                sec_nums.append(sec)
        if not keep_idx:
            continue
        lc_coll = sr[keep_idx].download_all()
        if lc_coll is None or len(lc_coll) == 0:
            continue
        lc = lc_coll.stitch().remove_nans()
        time = np.asarray(lc.time.value, dtype=np.float64)
        flux = np.asarray(lc.flux.value, dtype=np.float64)
        if lc.flux_err is not None and np.any(np.isfinite(lc.flux_err.value)):
            flux_err = np.asarray(lc.flux_err.value, dtype=np.float64)
        else:
            mad = float(np.median(np.abs(flux - np.median(flux)))) / 0.6745
            flux_err = np.full_like(flux, max(mad, 1e-4))
        return time, flux, flux_err, sorted(set(sec_nums)), author

    raise RuntimeError(f"No Sector >= 56 light curves found on MAST for TIC {tic_id} in {authors}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAVEN S56+ posterior-predictive recurrence search.")
    parser.add_argument("--benchmark", action="store_true", help="Run synthetic injection-recovery harness.")
    parser.add_argument("--trials", type=int, default=40, help="Trials per SNR bin in benchmark.")
    parser.add_argument("--null-shifts", type=int, default=200, help="Empirical FAP shift trials.")
    parser.add_argument("--tic", type=int, default=None, help="Run on real MAST S56+ data for a TIC ID.")
    parser.add_argument("--period", type=float, default=None, help="Prior period P (days).")
    parser.add_argument("--period-err", type=float, default=None, help="Prior 1-sigma period err (days).")
    parser.add_argument("--t0", type=float, default=None, help="Prior T0 (BTJD).")
    parser.add_argument("--t0-err", type=float, default=None, help="Prior 1-sigma T0 err (days).")
    parser.add_argument("--duration-hr", type=float, default=None, help="Prior transit duration (hours).")
    parser.add_argument("--depth-ppm", type=float, default=None, help="Prior transit depth (ppm).")
    args = parser.parse_args()

    if args.tic is not None:
        required = [args.period, args.period_err, args.t0, args.t0_err, args.duration_hr, args.depth_ppm]
        if any(v is None for v in required):
            raise SystemExit("When using --tic, provide --period, --period-err, --t0, --t0-err, --duration-hr, --depth-ppm.")
        time, flux, flux_err, sectors, author = load_mast_s56_plus(args.tic)
        prior = CandidatePrior(
            period=args.period,
            period_err=args.period_err,
            t0=args.t0,
            t0_err=args.t0_err,
            duration_days=args.duration_hr / 24.0,
            depth_ppm=args.depth_ppm,
            depth_err_ppm=0.2 * args.depth_ppm,
            tic_id=args.tic,
        )
        res = run_recurrence_search(time, flux, flux_err, prior, n_null_shifts=max(500, args.null_shifts))
        print(f"TIC {args.tic} | Author={author} | Sectors={sectors}")
        print(res)
        return

    t0_wall = pytime.time()
    rows = run_injection_recovery_benchmark(
        n_trials_per_level=args.trials, n_null_shifts=args.null_shifts
    )
    elapsed = pytime.time() - t0_wall
    print(
        f"RAVEN S56+ Synthetic Injection-Recovery Benchmark "
        f"(2 sectors 200s FFI, white=1200ppm, AR1 red=300ppm/6h, "
        f"beta={rows[0]['beta_cal']:.2f}, sigma_T={rows[0]['sigma_t_hr']:.1f}h, "
        f"grid={rows[0]['n_grid']} trials, runtime={elapsed:.2f}s)"
    )
    print(
        "Pre-registered Gate 1 cuts: SNR_red >= 5.0, FAP_combined <= 0.01, "
        "|z_depth| <= 3.5, |dt_mid| <= dur/2\n"
    )
    header = (
        f"{'Exp SNR':>7} | {'Depth (ppm)':>11} | {'Trials':>6} | {'Recov':>5} | "
        f"{'Comp (%)':>8} | {'Med SNR':>7} | {'Med FAP':>8} | {'Med |dt| (m)':>12}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        dt_str = f"{r['med_dt_min']:12.1f}" if np.isfinite(r["med_dt_min"]) else f"{'N/A':>12}"
        print(
            f"{r['target_snr']:7.1f} | {r['depth_ppm']:11.0f} | {r['n_trials']:6d} | "
            f"{r['recovered']:5d} | {r['completeness']:7.1f}% | {r['med_snr']:7.2f} | "
            f"{r['med_fap']:8.4f} | {dt_str}"
        )


if __name__ == "__main__":
    main()