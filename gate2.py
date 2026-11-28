#!/usr/bin/env python3
"""
gate2.py
Gate 2 astrophysical false-positive vetting module for RAVEN S56+ survivors.

Checks implemented:
  1. Odd/even transit depth difference (sigma_oe) with Pont+2006 local-boxcar
     red-noise scaling.
  2. Secondary eclipse search across orbital phase [0.30, 0.70] (catches both
     circular and eccentric EBs).
  3. Transit morphology (V vs U shape) via bounded trapezoid fit measuring
     ingress fraction f_ing = T12 / (T14 / 2) in [0.02, 1.0] plus delta-chi2
     vs a fixed U-shape template.
  4. Gaia DR3 neighbour dilution check: given a neighbour table (ra, dec, Gmag),
     computes the required eclipse depth delta_neb for each neighbour to mimic
     the observed transit depth under a TESS-like PSF aperture model, flagging
     if any neighbour can mimic the signal with delta_neb <= 50%.
  5. Optional Target Pixel File (TPF) flux-weighted centroid shift check during
     in-transit vs local out-of-transit cadences.

Dependencies:
  - numpy, scipy (standard scientific Python; no internet required)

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
    source_id: str = ""          # Optional Gaia DR3 source_id


@dataclass
class NeighbourDilutionResult:
    """Result of the Gaia neighbour dilution check."""
    n_neighbours_checked: int
    n_flagged_neb: int
    min_required_depth_frac: float      # smallest required neighbour eclipse depth
    worst_neighbour_sep_arcsec: float
    worst_neighbour_dmag: float
    worst_neighbour_id: str
    flagged_neb: bool                   # True if min_required_depth_frac <= 0.50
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
    ingress_frac: float          # T12 / (T14 / 2); ~0.15 = U-shape, ~1.0 = V-shape
    t14_fit_hr: float
    v_vs_u_delta_chi2: float     # chi2(U-fixed) - chi2(best); >0 means V fits better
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
    disposition: str             # PASS_PLANET_CANDIDATE | FAIL_EB_OE_SEC | FAIL_V_SHAPE | FAIL_NEB_BLEND | FAIL_CENTROID


# ---------------------------------------------------------------------------
# 1. Local-OOT red-noise beta (true empirical local-boxcar scatter, Pont+2006)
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
    Pont (2006) / local-boxcar red-noise factor beta >= 1.0 evaluated directly
    on the same [0.75, 2.5]*dur local-OOT boxcar estimator used for transits,
    strictly on out-of-transit cadences (masking phase 0 and phase 0.5).
    """
    phase = ((time - t_ref + 0.5 * period) % period) / period  # [0, 1)
    # Mask primary (near 0.5 in shifted phase? Wait: above maps t_ref -> 0.5)
    # Compute distance from primary (0.5) and circular secondary (0.0/1.0)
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

    # Non-overlapping probe centers spaced by 1.5 * duration_days
    probes = np.arange(t_o[0] + 2.5 * duration_days, t_o[-1] - 2.5 * duration_days, 1.5 * duration_days)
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

    valid = ((in_hi - in_lo) >= 5) & (((l_hi - l_lo) + (r_hi - r_lo)) >= 12)
    if np.sum(valid) < 10:
        return 1.0

    sw_in = cs_w[in_hi[valid]] - cs_w[in_lo[valid]]
    swf_in = cs_wf[in_hi[valid]] - cs_wf[in_lo[valid]]
    sw_oot = (cs_w[l_hi[valid]] - cs_w[l_lo[valid]]) + (cs_w[r_hi[valid]] - cs_w[r_lo[valid]])
    swf_oot = (cs_wf[l_hi[valid]] - cs_wf[l_lo[valid]]) + (cs_wf[r_hi[valid]] - cs_wf[r_lo[valid]])

    d_probe = (swf_oot / sw_oot) - (swf_in / sw_in)
    sig_white = np.sqrt((1.0 / sw_in) + (1.0 / sw_oot))
    z_probe = d_probe / sig_white

    # Robust MAD scatter of whitened local-boxcar depths: for pure white noise, std(z)=1
    beta = float(np.median(np.abs(z_probe - np.median(z_probe)))) / 0.67448975
    return float(max(1.0, beta))


# ---------------------------------------------------------------------------
# 2. Per-transit local-OOT depth helper
# ---------------------------------------------------------------------------

def _measure_epoch_depths(
    time: np.ndarray,
    flux: np.ndarray,
    inv_var: np.ndarray,
    period: float,
    t_center: float,
    duration_days: float,
    parity: Optional[int] = None,  # None=all, 0=even, 1=odd
) -> Tuple[float, float, int]:
    """Return (depth_frac, depth_err_white, n_transits) using local OOT baselines."""
    t_min, t_max = float(time[0]), float(time[-1])
    k_lo = int(math.floor((t_min - t_center) / period)) - 1
    k_hi = int(math.ceil((t_max - t_center) / period)) + 1
    ks = np.arange(k_lo, k_hi + 1, dtype=np.int64)
    if parity is not None:
        ks = ks[(ks % 2) == parity]
    if len(ks) == 0:
        return 0.0, np.inf, 0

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

    valid = ((in_hi - in_lo) >= 3) & (((l_hi - l_lo) + (r_hi - r_lo)) >= 10)
    if not np.any(valid):
        return 0.0, np.inf, 0

    sw_in = cs_w[in_hi[valid]] - cs_w[in_lo[valid]]
    swf_in = cs_wf[in_hi[valid]] - cs_wf[in_lo[valid]]
    sw_oot = (cs_w[l_hi[valid]] - cs_w[l_lo[valid]]) + (cs_w[r_hi[valid]] - cs_w[r_lo[valid]])
    swf_oot = (cs_wf[l_hi[valid]] - cs_wf[l_lo[valid]]) + (cs_wf[r_hi[valid]] - cs_wf[r_lo[valid]])

    d_k = (swf_oot / sw_oot) - (swf_in / sw_in)
    iv_k = 1.0 / ((1.0 / sw_in) + (1.0 / sw_oot))
    den = float(np.sum(iv_k))
    num = float(np.sum(d_k * iv_k))
    return num / den, math.sqrt(1.0 / den), int(np.sum(valid))


# ---------------------------------------------------------------------------
# 3. Odd/Even, Secondary Eclipse, Morphology (V vs U), Gaia Dilution, TPF
# ---------------------------------------------------------------------------

def check_odd_even(
    time: np.ndarray,
    flux: np.ndarray,
    inv_var: np.ndarray,
    period: float,
    t_ref: float,
    duration_days: float,
    beta: float,
    sigma_threshold: float = 3.0,
) -> Tuple[float, float, float, bool]:
    """Compare odd vs even transit depths; return (d_odd_ppm, d_even_ppm, sigma_oe, flag)."""
    d_odd, e_odd, n_odd = _measure_epoch_depths(time, flux, inv_var, period, t_ref, duration_days, parity=1)
    d_even, e_even, n_even = _measure_epoch_depths(time, flux, inv_var, period, t_ref, duration_days, parity=0)
    if n_odd == 0 or n_even == 0 or not (np.isfinite(e_odd) and np.isfinite(e_even)):
        return d_odd * 1e6, d_even * 1e6, 0.0, False
    err_comb = beta * math.hypot(e_odd, e_even)
    sigma_oe = abs(d_odd - d_even) / err_comb if err_comb > 0 else 0.0
    return d_odd * 1e6, d_even * 1e6, sigma_oe, (sigma_oe >= sigma_threshold)


def check_secondary_eclipse(
    time: np.ndarray,
    flux: np.ndarray,
    inv_var: np.ndarray,
    period: float,
    t_ref: float,
    duration_days: float,
    beta: float,
    phase_min: float = 0.30,
    phase_max: float = 0.70,
    snr_threshold: float = 4.0,
) -> Tuple[float, float, float, bool]:
    """Scan phases in [0.30, 0.70] for a secondary eclipse; return (phase, depth_ppm, snr, flag)."""
    step_phi = max(0.002, (duration_days / 4.0) / period)
    phases = np.arange(phase_min, phase_max + 0.5 * step_phi, step_phi)
    best_snr = -np.inf
    best_phi = 0.5
    best_d = 0.0
    for phi in phases:
        d, e_w, nt = _measure_epoch_depths(
            time, flux, inv_var, period, t_ref + phi * period, duration_days, parity=None
        )
        if nt >= 1 and np.isfinite(e_w) and e_w > 0:
            snr = d / (beta * e_w)
            if snr > best_snr:
                best_snr = snr
                best_phi = float(phi)
                best_d = float(d)
    if not np.isfinite(best_snr):
        best_snr = 0.0
    return best_phi, best_d * 1e6, float(best_snr), (best_snr >= snr_threshold)


def _trapezoid_model(phase_days: np.ndarray, depth: float, t14: float, f_ing: float, t_off: float) -> np.ndarray:
    """Symmetric trapezoid flux model: f_ing = T12 / (T14 / 2) in (0, 1]."""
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


def check_transit_shape(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    period: float,
    t_ref: float,
    duration_days: float,
    prior_depth_ppm: float,
    beta: float,
    v_ingress_threshold: float = 0.72,
    v_delta_chi2_threshold: float = 4.0,
) -> Tuple[float, float, float, bool]:
    """
    Fit a symmetric trapezoid to local-detrended phase-folded transits to separate
    U-shaped (planetary, f_ing ~ 0.1-0.4) from V-shaped (grazing EB, f_ing > 0.72).
    Returns: (ingress_frac, t14_fit_hr, v_vs_u_delta_chi2, flag_v_shape).
    """
    phase_d = ((time - t_ref + 0.5 * period) % period) - 0.5 * period
    win = np.abs(phase_d) <= 2.5 * duration_days
    if np.sum(win) < 25:
        return 0.2, duration_days * 24.0, 0.0, False

    # Subtract per-transit local OOT median so stacked fold is flat outside transit
    epoch_k = np.rint((time - t_ref) / period).astype(np.int64)
    p_all, f_all, e_all = [], [], []
    for k in np.unique(epoch_k[win]):
        km = (epoch_k == k) & win
        oot = km & (np.abs(phase_d) >= 0.75 * duration_days)
        if np.sum(oot) < 8:
            continue
        med_oot = float(np.median(flux[oot]))
        if med_oot <= 0:
            continue
        p_all.append(phase_d[km])
        f_all.append(flux[km] / med_oot)
        e_all.append((flux_err[km] * beta) / med_oot)

    if not p_all:
        return 0.2, duration_days * 24.0, 0.0, False

    p_f = np.concatenate(p_all)
    f_f = np.concatenate(f_all)
    e_f = np.concatenate(e_all)

    d0 = max(prior_depth_ppm * 1e-6, 1e-4)

    def resid_free(theta: np.ndarray) -> np.ndarray:
        return (f_f - _trapezoid_model(p_f, theta[0], theta[1], theta[2], theta[3])) / e_f

    # Free trapezoid fit: [depth, t14, f_ing, t_off]
    res_free = least_squares(
        resid_free,
        x0=[d0, duration_days, 0.35, 0.0],
        bounds=(
            [0.0, 0.3 * duration_days, 0.02, -0.3 * duration_days],
            [0.5, 2.5 * duration_days, 1.00, 0.3 * duration_days],
        ),
        max_nfev=200,
    )
    chi2_free = float(np.sum(res_free.fun ** 2))
    _, t14_fit, f_ing_fit, _ = res_free.x

    # Fixed U-shaped planetary comparison (f_ing <= 0.25)
    res_u = least_squares(
        resid_free,
        x0=[d0, duration_days, 0.15, 0.0],
        bounds=(
            [0.0, 0.3 * duration_days, 0.02, -0.3 * duration_days],
            [0.5, 2.5 * duration_days, 0.25, 0.3 * duration_days],
        ),
        max_nfev=200,
    )
    chi2_u = float(np.sum(res_u.fun ** 2))
    delta_chi2 = chi2_u - chi2_free  # >0 means V-shape fits better than U-shape

    flag_v = (f_ing_fit >= v_ingress_threshold) and (delta_chi2 >= v_delta_chi2_threshold)
    return float(f_ing_fit), float(t14_fit * 24.0), float(delta_chi2), bool(flag_v)


def check_gaia_neighbour_dilution(
    target_ra: float,
    target_dec: float,
    target_gmag: float,
    obs_depth_ppm: float,
    neighbours: Sequence[Any],
    search_radius_arcsec: float = 63.0,   # 3 TESS pixels
    psf_sigma_arcsec: float = 18.0,       # conservative TESS FFI aperture/PSF response
    max_eb_depth_frac: float = 0.50,      # equal-mass EB max physical eclipse depth = 50%
) -> NeighbourDilutionResult:
    """
    Given a target (ra, dec, Gmag), observed transit depth (ppm), and a Gaia DR3
    neighbour table (sequence of Neighbour objects or dicts/rows with ra, dec, gmag),
    compute for each neighbour the eclipse depth required to mimic obs_depth_ppm:

        delta_neb_i = delta_obs * (1 + sum_j w_j * F_j / F_target) / (w_i * F_i / F_target)

    where w_i = exp(-0.5 * (sep / psf_sigma)^2) for sep > 10.5" (half pixel) and
    w_i = 1.0 inside 10.5" (conservatively assumes full flux capture within 0.5 px).
    Flags if any neighbour can mimic the transit with eclipse depth <= 50%.
    """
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

        d_ra = (ra - target_ra) * cos_dec * 3600.0
        d_dec = (dec - target_dec) * 3600.0
        sep = math.hypot(d_ra, d_dec)
        if sep < 0.1 or sep > search_radius_arcsec:
            continue  # skip target itself or distant stars

        dmag = gmag - target_gmag
        flux_ratio = 10.0 ** (-0.4 * dmag)
        # Conservative aperture weight: 1.0 inside 10.5" (0.5 TESS px), Gaussian wing outside
        w = 1.0 if sep <= 10.5 else math.exp(-0.5 * ((sep - 10.5) / psf_sigma_arcsec) ** 2)
        parsed.append((sep, dmag, flux_ratio, w, sid))

    total_flux_norm = 1.0 + sum(w * fr for _, _, fr, w, _ in parsed)
    per_nb = []
    min_req = np.inf
    worst_sep = np.nan
    worst_dmag = np.nan
    worst_id = ""
    n_flagged = 0

    for sep, dmag, fr, w, sid in parsed:
        eff_frac = (w * fr) / total_flux_norm
        req_depth = obs_depth / eff_frac if eff_frac > 0 else np.inf
        flagged = req_depth <= max_eb_depth_frac
        if flagged:
            n_flagged += 1
        if req_depth < min_req:
            min_req = req_depth
            worst_sep = sep
            worst_dmag = dmag
            worst_id = sid
        per_nb.append(
            {
                "sep_arcsec": round(sep, 2),
                "dmag": round(dmag, 2),
                "weight": round(w, 3),
                "req_depth_frac": float(req_depth),
                "flagged": bool(flagged),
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
    tpf_flux_cube: np.ndarray,   # shape (N_cadences, H, W)
    period: float,
    t_ref: float,
    duration_days: float,
    min_shift_px: float = 0.20,  # exoVetter (2026) guardrail: ignore <0.2 px artifacts
    sigma_threshold: float = 3.5,
) -> Tuple[float, float, bool]:
    """
    Flux-weighted in-transit vs local-OOT centroid shift on a TPF cutout.
    Enforces the >=0.2 TESS-pixel floor (arXiv:2610.32949) to avoid false offsets.
    """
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
    flagged = (shift >= min_shift_px) and (sig >= sigma_threshold)
    return shift, sig, flagged


# ---------------------------------------------------------------------------
# 4. Unified Gate 2 runner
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
) -> Gate2Result:
    """Run all Gate 2 astrophysical false-positive checks and return a disposition."""
    good = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
    time, flux, flux_err = time[good], flux[good], flux_err[good]
    order = np.argsort(time)
    time, flux, flux_err = time[order], flux[order], flux_err[order]

    med_f = float(np.median(flux))
    if med_f != 0:
        flux = flux / med_f
        flux_err = flux_err / abs(med_f)
    inv_var = 1.0 / (flux_err ** 2)

    beta = estimate_boxcar_red_noise_beta(time, flux, flux_err, duration_days, period, t_ref)

    d_odd, d_even, oe_sig, flag_oe = check_odd_even(
        time, flux, inv_var, period, t_ref, duration_days, beta
    )
    sec_phi, sec_d, sec_snr, flag_sec = check_secondary_eclipse(
        time, flux, inv_var, period, t_ref, duration_days, beta
    )
    f_ing, t14_hr, dchi2, flag_v = check_transit_shape(
        time, flux, flux_err, period, t_ref, duration_days, obs_depth_ppm, beta
    )

    neb_res = None
    flag_neb = False
    if (
        neighbours is not None
        and target_ra is not None
        and target_dec is not None
        and target_gmag is not None
    ):
        neb_res = check_gaia_neighbour_dilution(
            target_ra, target_dec, target_gmag, obs_depth_ppm, neighbours
        )
        flag_neb = neb_res.flagged_neb

    c_shift, c_sig, flag_c = None, None, False
    if tpf_time is not None and tpf_flux_cube is not None:
        c_shift, c_sig, flag_c = check_tpf_centroid_offset(
            tpf_time, tpf_flux_cube, period, t_ref, duration_days
        )

    # Hierarchical disposition
    if flag_oe or flag_sec:
        disp = "FAIL_EB_OE_SEC"
    elif flag_c:
        disp = "FAIL_CENTROID"
    elif flag_neb:
        disp = "FAIL_NEB_BLEND"
    elif flag_v:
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
        t14_fit_hr=t14_hr,
        v_vs_u_delta_chi2=dchi2,
        flag_v_shape=flag_v,
        neb_result=neb_res,
        flag_neb_blend=flag_neb,
        centroid_shift_px=c_shift,
        centroid_shift_sigma=c_sig,
        flag_centroid=flag_c,
        red_noise_beta=beta,
        disposition=disp,
    )


# ---------------------------------------------------------------------------
# 5. Synthetic validation benchmark & confusion table
# ---------------------------------------------------------------------------

def _sim_lc(n_sectors: int = 2, white_ppm: float = 1000.0, red_ppm: float = 250.0, rng=None):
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
    return time, 1.0 + nw + nr, np.full(n, sw)


def _inject_signal(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    dur: float,
    depth_odd_ppm: float,
    depth_even_ppm: float,
    f_ing: float,
    sec_depth_ppm: float = 0.0,
    sec_phase: float = 0.5,
) -> np.ndarray:
    out = flux.copy()
    epoch_k = np.rint((time - t0) / period).astype(np.int64)
    phase_d = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    odd_m = (epoch_k % 2) == 1
    even_m = ~odd_m
    out[odd_m] *= _trapezoid_model(phase_d[odd_m], depth_odd_ppm * 1e-6, dur, f_ing, 0.0)
    out[even_m] *= _trapezoid_model(phase_d[even_m], depth_even_ppm * 1e-6, dur, f_ing, 0.0)
    if sec_depth_ppm > 0:
        p_sec = ((time - (t0 + sec_phase * period) + 0.5 * period) % period) - 0.5 * period
        out *= _trapezoid_model(p_sec, sec_depth_ppm * 1e-6, dur, f_ing, 0.0)
    return out


def run_synthetic_confusion_benchmark(n_per_class: int = 30, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    period = 4.35
    t0 = 3401.2
    dur = 3.0 / 24.0
    ra0, dec0, g0 = 150.0, 20.0, 12.6

    classes = ["Planet", "EB_OE_Sec", "EB_VShape", "Blended_NEB"]
    preds = ["PASS_PLANET_CANDIDATE", "FAIL_EB_OE_SEC", "FAIL_V_SHAPE", "FAIL_NEB_BLEND"]
    cm = {c: {p: 0 for p in preds} for c in classes}
    betas = []

    for cls in classes:
        for _ in range(n_per_class):
            time, flux, ferr = _sim_lc(n_sectors=2, white_ppm=1000.0, red_ppm=250.0, rng=rng)
            if cls == "Planet":
                depth = float(rng.uniform(700.0, 1800.0))
                flux = _inject_signal(time, flux, period, t0, dur, depth, depth, f_ing=0.15)
                # Only faint/distant Gaia neighbours (cannot mimic signal at <=50%)
                nbs = [
                    Neighbour(ra0 + 0.012, dec0 + 0.005, g0 + 5.5, "faint1"),
                    Neighbour(ra0 - 0.004, dec0 + 0.008, g0 + 6.5, "faint2"),
                ]
            elif cls == "EB_OE_Sec":
                depth = float(rng.uniform(1200.0, 3000.0))
                if rng.random() < 0.5:
                    # Secondary eclipse at eccentric or circular phase
                    sec_d = float(rng.uniform(0.35, 0.70)) * depth
                    sec_phi = float(rng.uniform(0.38, 0.62))
                    flux = _inject_signal(time, flux, period, t0, dur, depth, depth, f_ing=0.25, sec_depth_ppm=sec_d, sec_phase=sec_phi)
                else:
                    # Odd/even depth mismatch (period mis-halved)
                    flux = _inject_signal(time, flux, period, t0, dur, depth, 0.55 * depth, f_ing=0.25)
                nbs = [Neighbour(ra0 + 0.012, dec0, g0 + 6.0, "faint1")]
            elif cls == "EB_VShape":
                depth = float(rng.uniform(2500.0, 5000.0))
                flux = _inject_signal(time, flux, period, t0, dur, depth, depth, f_ing=float(rng.uniform(0.88, 1.0)))
                nbs = [Neighbour(ra0 + 0.012, dec0, g0 + 6.0, "faint1")]
            else:  # Blended_NEB
                depth = float(rng.uniform(800.0, 2000.0))
                flux = _inject_signal(time, flux, period, t0, dur, depth, depth, f_ing=0.25)
                # Bright enough neighbour within 12"-28" to produce depth at <=50% eclipse
                sep_deg = float(rng.uniform(12.0, 26.0)) / 3600.0
                nbs = [Neighbour(ra0 + sep_deg, dec0, g0 + float(rng.uniform(1.0, 3.0)), "bright_neb")]

            res = run_gate2(
                time, flux, ferr, period, t0, dur, depth,
                target_ra=ra0, target_dec=dec0, target_gmag=g0, neighbours=nbs,
            )
            betas.append(res.red_noise_beta)
            cm[cls][res.disposition] += 1

    print(f"Gate 2 Synthetic Confusion Table (N={n_per_class}/class, median boxcar beta={np.median(betas):.2f})\n")
    header = f"{'True Class':<13} | {'PASS_PC':>8} | {'FAIL_OE_SEC':>11} | {'FAIL_V_SHP':>10} | {'FAIL_NEB':>8} | {'Recall/Spec':>11}"
    print(header)
    print("-" * len(header))
    for cls in classes:
        row = cm[cls]
        if cls == "Planet":
            score = 100.0 * row["PASS_PLANET_CANDIDATE"] / n_per_class
        else:
            score = 100.0 * (n_per_class - row["PASS_PLANET_CANDIDATE"]) / n_per_class
        print(
            f"{cls:<13} | {row['PASS_PLANET_CANDIDATE']:8d} | {row['FAIL_EB_OE_SEC']:11d} | "
            f"{row['FAIL_V_SHAPE']:10d} | {row['FAIL_NEB_BLEND']:8d} | {score:10.1f}%"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gate 2 astrophysical FP vetting.")
    parser.add_argument("--benchmark", action="store_true", help="Run synthetic confusion benchmark.")
    parser.add_argument("--n-per-class", type=int, default=30, help="Trials per class.")
    args = parser.parse_args()
    run_synthetic_confusion_benchmark(n_per_class=args.n_per_class)