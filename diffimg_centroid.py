"""Difference-image centroid NEB test (PREREGISTRATION Amendment v1.2, criterion specified by Gemini Neon).

Per sector: difference image dI_k = 0.5(I_left + I_right) - I_in on a 7x7 substamp around the target's
WCS pixel for every complete, two-sided-OOT transit; stack the mean; require peak-pixel SNR >= 4; fit a
2D isotropic Gaussian [A, xc, yc, s in [0.6, 1.8] px, b]; convert the fitted centroid to a sky offset
from the target via the cutout WCS; inverse-variance combine across sectors;
sigma_eff = sqrt(sigma_fit^2 + 1.7"^2).

FAIL_NEB_BLEND needs all four for some Gaia neighbour j:
  1. dilution-possible (required eclipse depth <= 0.50) and 5.25" <= r_j <= 63"
  2. difference-image SNR >= 4
  3. d_star >= 5.25" and d_star / sigma_eff >= 3.5
  4. cos(theta_j) >= 0.70 and (d_star^2 - d_j^2) / sigma_eff^2 >= 9
FAIL_CENTROID (uncatalogued blend): d_star >= 10.5", z_star >= 5 and no Gaia neighbour satisfies 4.
"""
import glob
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import least_squares

STAMP = 7
SYS_FLOOR_ARCSEC = 1.7
MIN_SEP, MAX_SEP = 5.25, 63.0


@dataclass
class SectorCentroid:
    sector: int
    n_transits: int
    snr: float
    offset_arcsec: Optional[np.ndarray] = None
    cov_arcsec2: Optional[np.ndarray] = None


@dataclass
class NebCentroidResult:
    snr_max: float
    n_sectors_used: int
    d_star: float
    z_star: float
    sigma_eff: float
    offset_e_n: Optional[List[float]]
    kill_neb: bool
    kill_uncatalogued: bool
    killing_neighbour: str
    labels: List[str] = field(default_factory=list)
    sectors: List[SectorCentroid] = field(default_factory=list)


def load_cutouts(cut_dir):
    out = []
    for f in sorted(glob.glob(os.path.join(cut_dir, "*.fits"))):
        with fits.open(f) as h:
            d = h[1].data
            out.append({
                "sector": int(h[0].header.get("SECTOR", -1)),
                "time": np.asarray(d["TIME"], float),
                "flux": np.asarray(d["FLUX"], float),
                "quality": np.asarray(d["QUALITY"], int),
                "wcs": WCS(h[2].header),
            })
    return out


def _gauss(p, xx, yy):
    a, xc, yc, s, b = p
    return a * np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2 * s * s)) + b


def _sector_centroid(cut, period, t_ref, t14, ra0, dec0, reference="catalog", robust=False):
    t, cube, q = cut["time"], cut["flux"], cut["quality"]
    wcs = cut["wcs"]
    dump_t = t[(q & (32 | 128)) != 0]
    good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(cube), axis=(1, 2))
    t, cube = t[good], cube[good]
    if len(t) < 100:
        return SectorCentroid(cut["sector"], 0, 0.0)
    ny, nx = cube.shape[1:]
    px, py = wcs.world_to_pixel_values(ra0, dec0)
    h = STAMP // 2
    cx = int(np.clip(np.round(px), h, nx - 1 - h))
    cy = int(np.clip(np.round(py), h, ny - 1 - h))
    sub = cube[:, cy - h:cy + h + 1, cx - h:cx + h + 1]

    cad = float(np.median(np.diff(t)))
    sig_pix = 1.4826 * np.median(np.abs(np.diff(sub, axis=0) - np.median(np.diff(sub, axis=0), axis=0)), axis=0) / np.sqrt(2)

    n0, n1 = int(np.ceil((t[0] - t_ref) / period)), int(np.floor((t[-1] - t_ref) / period))
    dis, vars_, oot_frames = [], [], []
    for n in range(n0, n1 + 1):
        tc = t_ref + n * period
        dt = t - tc
        i_in = np.abs(dt) <= 0.5 * t14
        i_l = (dt >= -2.5 * t14) & (dt <= -0.75 * t14)
        i_r = (dt >= 0.75 * t14) & (dt <= 2.5 * t14)
        if i_in.sum() < 0.7 * t14 / cad or i_l.sum() < 5 or i_r.sum() < 5:
            continue
        if robust and np.any(np.abs(dump_t - tc) <= 2.5 * t14):
            continue
        dis.append(0.5 * (sub[i_l].mean(0) + sub[i_r].mean(0)) - sub[i_in].mean(0))
        oot_frames.append(sub[i_l | i_r])
        vars_.append(sig_pix ** 2 * (1.0 / i_in.sum() + 0.25 * (1.0 / i_l.sum() + 1.0 / i_r.sum())))
    if not dis:
        return SectorCentroid(cut["sector"], 0, 0.0)
    if robust and len(dis) >= 3:
        # Diagnostic only: drop the epoch most inconsistent with the mean of the others (leave-one-out),
        # if its reduced chi2 against them exceeds 4. Neutral to where the dimming source is.
        chi = []
        for k in range(len(dis)):
            rest = [dis[j] for j in range(len(dis)) if j != k]
            vr = np.sum([vars_[j] for j in range(len(dis)) if j != k], axis=0) / len(rest) ** 2
            chi.append(np.mean((dis[k] - np.mean(rest, axis=0)) ** 2 / (vars_[k] + vr)))
        k = int(np.argmax(chi))
        if chi[k] > 4.0:
            dis.pop(k); vars_.pop(k); oot_frames.pop(k)
    dI = np.mean(dis, axis=0)
    sI = np.sqrt(np.sum(vars_, axis=0)) / len(dis)
    snr_map = dI / sI
    snr = float(np.nanmax(snr_map))
    res = SectorCentroid(cut["sector"], len(dis), snr)
    if snr < 4.0:
        return res

    fitted = _fit_centroid(dI, sI, plane=robust)
    if fitted is None:
        return res
    (xc, yc), cov_pix = fitted
    xc, yc = xc + cx - h, yc + cy - h

    def sky_off(x, y):
        ra, dec = wcs.pixel_to_world_values(x, y)
        return np.array([(ra - ra0) * np.cos(np.radians(dec0)), dec - dec0]) * 3600.0

    def jac(x, y):
        o, eps = sky_off(x, y), 1e-3
        return np.column_stack([(sky_off(x + eps, y) - o) / eps, (sky_off(x, y + eps) - o) / eps])

    off = sky_off(xc, yc)
    J = jac(xc, yc)
    cov_sky = J @ cov_pix @ J.T
    if reference == "oot":
        # Diagnostic only (not in Amendment v1.2): offset of the difference-image centroid from the
        # out-of-transit direct-image centroid fitted with the same model, so PRF-model bias cancels.
        oot = np.concatenate(oot_frames)
        fo = _fit_centroid(oot.mean(0), sig_pix / np.sqrt(len(oot)), plane=robust)
        if fo is None:
            return res
        (xo, yo), cov_o = fo
        xo, yo = xo + cx - h, yo + cy - h
        off = off - sky_off(xo, yo)
        Jo = jac(xo, yo)
        cov_sky = cov_sky + Jo @ cov_o @ Jo.T
    res.offset_arcsec = off
    res.cov_arcsec2 = cov_sky
    return res


def _fit_centroid(img, err, plane=False):
    yy, xx = np.mgrid[0:STAMP, 0:STAMP].astype(float)
    iy, ix = np.unravel_index(np.nanargmax(img / err), img.shape)
    p0 = [max(img[iy, ix], 1e-6), ix, iy, 1.0, 0.0]
    lo = [0.0, -0.5, -0.5, 0.6, -np.inf]
    hi = [np.inf, STAMP - 0.5, STAMP - 0.5, 1.8, np.inf]
    if plane:
        p0 += [0.0, 0.0]; lo += [-np.inf, -np.inf]; hi += [np.inf, np.inf]
        model = lambda p: _gauss(p[:5], xx, yy) + p[5] * (xx - 3) + p[6] * (yy - 3)
    else:
        model = lambda p: _gauss(p, xx, yy)
    fit = least_squares(lambda p: ((model(p) - img) / err).ravel(), p0, bounds=(lo, hi))
    chi2nu = float(np.sum(fit.fun ** 2) / max(img.size - len(p0), 1))
    try:
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * chi2nu
    except np.linalg.LinAlgError:
        return None
    return (fit.x[1], fit.x[2]), cov[1:3, 1:3]


def evaluate_neb_centroid(cutouts, period, t_ref, t14, ra0, dec0, per_neighbour, reference="catalog", robust=False):
    """per_neighbour: gate2 dilution entries with ra, dec, source_id, req_depth_frac."""
    secs = [_sector_centroid(c, period, t_ref, t14, ra0, dec0, reference, robust) for c in cutouts]
    used = [s for s in secs if s.offset_arcsec is not None]
    snr_max = max([s.snr for s in secs], default=0.0)
    d_star = z_star = sigma_eff = np.nan
    off = None
    if used:
        W = sum(np.linalg.inv(s.cov_arcsec2) for s in used)
        C = np.linalg.inv(W)
        off = C @ sum(np.linalg.inv(s.cov_arcsec2) @ s.offset_arcsec for s in used)
        sigma_fit = float(np.sqrt(np.trace(C) / 2.0))
        sigma_eff = float(np.hypot(sigma_fit, SYS_FLOOR_ARCSEC))
        d_star = float(np.hypot(*off))
        z_star = d_star / sigma_eff

    cosd = np.cos(np.radians(dec0))
    kill, kill_by, any_match, labels = False, "", False, set()
    for nb in per_neighbour:
        r = np.array([(nb["ra"] - ra0) * cosd, nb["dec"] - dec0]) * 3600.0
        rr = float(np.hypot(*r))
        favours = False
        if off is not None and d_star > 0:
            d_j = float(np.hypot(*(off - r)))
            cos_t = float(off @ r / (d_star * rr))
            favours = cos_t >= 0.70 and (d_star ** 2 - d_j ** 2) / sigma_eff ** 2 >= 9.0
        any_match |= favours
        if nb["req_depth_frac"] > 0.50:
            continue
        resolvable = MIN_SEP <= rr <= MAX_SEP
        constrained = off is not None
        if resolvable and constrained and d_star >= MIN_SEP and z_star >= 3.5 and favours:
            kill, kill_by = True, nb["source_id"]
        elif not resolvable or not constrained:
            labels.add("NEB_NOT_EXCLUDED (needs SG1)")
        else:
            labels.add("NEB_CLEARED_BY_TESS_DIFFIMG")
    kill_unc = bool(off is not None and d_star >= 10.5 and z_star >= 5.0 and not any_match)
    if kill:
        labels = set()
    return NebCentroidResult(snr_max, len(used), d_star, z_star, sigma_eff,
                             None if off is None else [float(off[0]), float(off[1])],
                             kill, kill_unc, kill_by, sorted(labels), secs)
