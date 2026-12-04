"""Checks per candidate for the slow-change search (S5): what the change looks like outside Gaia's G band.

Each check turns one question into numbers that a natural explanation predicts differently:

- `colour`: depth in BP over depth in RP during the G episode (from `detect`). A grey occulter (a body much larger
  than the wavelength, or an opaque swarm) dims both equally, ratio 1. Interstellar-like dust dims BP more,
  ratio ~1.7 (DUST_BP_RP). A cooling star also dims BP more, so a ratio above 1 needs the infrared to tell
  dust from temperature.
- `wise_change`: NEOWISE W1 and W2 inside the episode's dates against before it (against all the visits outside
  only when fewer than three come before: a drop that never recovers is still faint afterwards, so the later
  visits would hide it). Grey blocking dims W1/W2 as much
  as G; dust in front dims them by only a few percent of that (WISE_OVER_G_DUST); dust that absorbs starlight
  and re-emits it at a few hundred kelvin brightens them (`reemission`). A change in the star itself dims W1/W2
  far less than G (Rayleigh-Jeans side).
- `wise_slope`: for a steady fade, the W1/W2 trend over the same years, to compare with Gaia's slope.
  Both NEOWISE errors come from the scatter between visits, which a handful of visits measures poorly: it is
  widened by Student's t for the visits it rests on, and held at or above WISE_FLOOR times the scatter within
  visits.
- `after`: ZTF from 2018 on, inside and past DR4's end (2020-01-20): did the change go on, stop or recover?
- `eclipse`: whether a strict-period eclipsing binary explains the dips (`ebfilter`, on G and ZTF together; Gaia
  alone is too sparse for it).
- `band_agreement`, `band_check`: whether G's change agrees with BP's and RP's. G's passband spans both, so any
  change in the source's own light changes G by a flux-weighted mix of the BP and RP changes,
  d_G = w d_BP + (1 - w) d_RP with w (BP's share of the G signal) in [0.1, 0.9] from M dwarfs to A stars, whatever
  the colour of the change (grey, dust, a cooler star, even BP down and RP up). G outside that range means the
  change is not in the source's light: either G alone moved (an instrument fault; a neighbour inside G's narrow
  window is inside BP and RP's too, so it cannot do this), or BP and RP moved and G did not (a neighbour inside BP
  and RP's 3.5 x 2.1 arcsec window but outside G's 0.7 x 2.1). The one real case that puts G outside is dilution:
  a constant neighbour in the BP/RP window shrinks their fractional changes, so G looks deeper. Stars with blended
  BP/RP transits are therefore not judged on that side (as `vetting.stage0`, docs/vetting.md §12).

Inputs are plain tables so each check can be fed from whichever archive answers on the day.
"""

import numpy as np
import pandas as pd
from scipy import stats

from cosmos_search.energy import budget

BTJD_T0_MJD = 56999.5          # epoch photometry times are BTJD = JD - 2457000 = MJD - 56999.5
DR4_END_MJD = 58868.0          # 2020-01-20
DUST_BP_RP = 1.7               # A_BP / A_RP for interstellar-like dust and a Sun-like star (Gaia EDR3 extinction law)
WISE_OVER_G_DUST = {"W1": 0.07, "W2": 0.05}   # A_W / A_G for interstellar-like dust, approximately
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP"
NEOWISE_RADIUS_ARCSEC = 3.0
WISE_FLOOR = 1.36    # scatter of NEOWISE visit means over their error from the exposures within each visit,
                     # median of 280 calibration stars (2026-10-30, docs/arms/slow-changes.md)
WISE_MIN_BEFORE = 3  # visits before an episode needed to use them alone as its baseline (NEOWISE: ~2 a year)


def colour(depth_bp, err_bp, depth_rp, err_rp):
    """dict(ratio, ratio_err, z_grey, z_dust): BP over RP fractional depth and how far it sits from grey (1) and
    from interstellar-like dust (DUST_BP_RP), in units of its error (first-order propagation)."""
    if not (np.isfinite(depth_bp) and np.isfinite(depth_rp)) or depth_rp <= 0:
        return {"ratio": np.nan, "ratio_err": np.nan, "z_grey": np.nan, "z_dust": np.nan}
    r = depth_bp / depth_rp
    e = abs(r) * np.hypot(err_bp / max(abs(depth_bp), 1e-12), err_rp / depth_rp)
    return {"ratio": float(r), "ratio_err": float(e), "z_grey": float((r - 1) / e) if e > 0 else np.nan,
            "z_dust": float((r - DUST_BP_RP) / e) if e > 0 else np.nan}


W_RANGE = (0.1, 0.9)    # BP's share of the G signal, M dwarfs to A stars (vetting.stage0)
BAND_K = 3.0            # errors outside the mixing range that make a verdict
BLEND_MAX = 0.05        # BP/RP blended-transit fraction below which a star counts as unblended (vetting.stage0)


def band_agreement(d_g, e_g, d_bp, e_bp, d_rp, e_rp, w_range=W_RANGE):
    """How far G's change lies outside the range of w d_BP + (1 - w) d_RP for w in w_range, in units of the
    combined error at the nearer end: positive when G changed more than any mix of BP and RP allows, negative when
    less, 0 inside, NaN when an input is missing. Changes in any consistent unit (depths, or minus slopes)."""
    d_g, e_g, d_bp, e_bp, d_rp, e_rp = (np.asarray(x, float) for x in (d_g, e_g, d_bp, e_bp, d_rp, e_rp))
    w0, w1 = w_range
    m0, m1 = w0 * d_bp + (1 - w0) * d_rp, w1 * d_bp + (1 - w1) * d_rp
    s0 = np.sqrt(e_g ** 2 + (w0 * e_bp) ** 2 + ((1 - w0) * e_rp) ** 2)
    s1 = np.sqrt(e_g ** 2 + (w1 * e_bp) ** 2 + ((1 - w1) * e_rp) ** 2)
    hi, s_hi = np.where(m0 >= m1, m0, m1), np.where(m0 >= m1, s0, s1)
    lo, s_lo = np.where(m0 >= m1, m1, m0), np.where(m0 >= m1, s1, s0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(d_g > hi, (d_g - hi) / s_hi, np.where(d_g < lo, (d_g - lo) / s_lo, 0.0))
    bad = ~(np.isfinite(d_g) & np.isfinite(d_bp) & np.isfinite(d_rp) & (s0 > 0) & (s1 > 0))
    return np.where(bad, np.nan, z)


def band_inputs(rows):
    """G, BP and RP changes and errors for each listed star, from the score that set its strength
    (`strength_by`): the episode's depths, minus the trends' slopes, or the repeated dip's depths, each over the
    transits measured in all three bands (`detect.same_transits`)."""
    by = rows["strength_by"].to_numpy()
    col = lambda c: rows[c].to_numpy(float) if c in rows else np.full(len(rows), np.nan)  # noqa: E731
    pick = {"episode": [(col(f"depth_{b}"), col(f"depth_{b}_err")) for b in ("g", "bp", "rp")],
            "trend": [(-col(f"slope_{b}"), col(f"slope_{b}_err")) for b in ("g", "bp", "rp")],
            "repeat": [(col(f"rep_depth_{b}"), col(f"rep_depth_{b}_err")) for b in ("g", "bp", "rp")]}
    pick = {k: [a for pair in v for a in pair] for k, v in pick.items()}
    out = [np.full(len(rows), np.nan) for _ in range(6)]
    for k, arrays in pick.items():
        m = by == k
        for o, a in zip(out, arrays):
            o[m] = a[m]
    return out


def band_check(rows, blend, k=BAND_K):
    """Per listed star: band_z (`band_agreement` on `band_inputs`) and band_verdict: "agree"; "g_only" (G changed
    more than BP and RP allow, on a star whose BP/RP transits are unblended: blend < BLEND_MAX); "bp_rp_only" (G
    changed less: the change is in BP and RP's wider window, a neighbour); "untested" (a band missing, or G
    deeper on a blended star or one with no blend count, where dilution can do that)."""
    z = band_agreement(*band_inputs(rows))
    blend = np.asarray(blend, float)
    v = np.full(len(z), "untested", dtype=object)
    v[np.abs(z) <= k] = "agree"
    v[(z > k) & (blend < BLEND_MAX)] = "g_only"
    v[z < -k] = "bp_rp_only"
    return pd.DataFrame({"band_z": z, "band_verdict": v}, index=rows.index)


EB_KEYS = ("explained", "periodic_unphysical", "delta_bits", "period", "duration_ok", "target_covered", "n_dip_epochs",
           "n_epochs")


def eclipse(g, ztf, source):
    """`ebfilter.decide` on a candidate's G epochs (t, flux) and ZTF epochs (band, t, flux, err; each ZTF object at
    its own median), with the deepest G epoch as the selected dip. source: phot_g_mean_mag, bp_rp, parallax,
    parallax_error (for the eclipse-duration limit). Returns {"eb_" + key: ...} for EB_KEYS and eb_bands."""
    from cosmos_search.ebfilter import decide
    from cosmos_search.vetting.candidate import LightCurve

    gt, gf = np.asarray(g["t"], float), np.asarray(g["flux"], float)
    lcs = [LightCurve("G", gt, gf, np.zeros(len(gt)))]
    for b, d in ztf.groupby("band") if len(ztf) else ():
        d = d.sort_values("t")
        lcs.append(LightCurve(str(b), d["t"].to_numpy(float), d["flux"].to_numpy(float), d["err"].to_numpy(float)))
    ok = np.isfinite(gf)
    t_target = float(gt[ok][np.argmin(gf[ok])]) if ok.any() else None
    v = decide.decide(lcs, source, t_target)
    out = {f"eb_{k}": v.get(k) for k in EB_KEYS}
    out["eb_bands"] = ",".join(v.get("bands", []))
    return out


def neowise_adql(ra, dec, radius_arcsec=NEOWISE_RADIUS_ARCSEC):
    """NEOWISE-R single exposures around (ra, dec) at IRSA. Positions should be propagated to ~2019 first."""
    return ("SELECT mjd, w1mpro, w1sigmpro, w2mpro, w2sigmpro, qual_frame, cc_flags, nb, qi_fact, saa_sep, "
            "moon_masked FROM neowiser_p1bs_psd WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {radius_arcsec / 3600:.7f})) = 1")


def neowise_clean(rows):
    """Good single exposures (quality frame > 0, no contamination flags in W1/W2, one component, qi_fact = 1,
    away from the SAA and the Moon) as mjd, band, flux (relative to the median) and err."""
    r = pd.DataFrame(rows)
    if not len(r):
        return pd.DataFrame(columns=["mjd", "band", "flux", "err"])
    cc = r["cc_flags"].astype(str).str.ljust(2, "0")
    ok = ((r["qual_frame"] > 0) & (r["nb"] == 1) & (r["qi_fact"] >= 1) & (r["saa_sep"] > 5)
          & (r["moon_masked"].astype(str).str[:2] == "00"))
    out = []
    for i, b in enumerate(("W1", "W2")):
        m, e = f"w{i + 1}mpro", f"w{i + 1}sigmpro"
        good = ok & (cc.str[i] == "0") & r[m].notna() & r[e].notna()
        mag = r.loc[good, m].to_numpy(float)
        if not len(mag):
            continue
        flux = 10 ** (-0.4 * (mag - np.median(mag)))
        out.append(pd.DataFrame({"mjd": r.loc[good, "mjd"].to_numpy(float), "band": b, "flux": flux,
                                 "err": flux * r.loc[good, e].to_numpy(float) * np.log(10) / 2.5}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["mjd", "band", "flux", "err"])


def _visits(mjd, flux, gap=30.0):
    """NEOWISE visits a field for a few days every ~6 months: mean flux per visit and its error from the scatter."""
    order = np.argsort(mjd)
    mjd, flux = mjd[order], flux[order]
    g = np.r_[0, np.cumsum(np.diff(mjd) > gap)]
    df = pd.DataFrame({"g": g, "mjd": mjd, "flux": flux})
    s = df.groupby("g").agg(mjd=("mjd", "mean"), flux=("flux", "mean"), sd=("flux", "std"), n=("flux", "size"))
    s["err"] = s["sd"] / np.sqrt(s["n"])
    return s[s["n"] >= 3].reset_index(drop=True)


def _scatter(sample_sd, visit_err, dof):
    """Visit-to-visit scatter: the sample's (from dof degrees of freedom), widened so that its 95% coverage is
    Gaussian's, but not below WISE_FLOOR times the typical within-visit error (which rests on every exposure)."""
    t_wide = float(stats.t.ppf(0.975, dof) / stats.norm.ppf(0.975))
    return max(float(sample_sd) * t_wide, WISE_FLOOR * float(np.median(visit_err)))


def wise_change(lc, t0_mjd, t1_mjd):
    """Per band: fractional change of the mean visit flux inside [t0, t1] against the median visit before t0, with
    its error (from the visit-to-visit scatter of those visits, so it includes the star's own slow variability;
    floored and widened as in the module notes, and counting the baseline median's own error). The baseline is all
    the visits outside [t0, t1] only when fewer than WISE_MIN_BEFORE come before t0: a drop that lasts past the end
    of Gaia's light curve is still faint in the later visits, and a baseline taken from them hides the change (it
    did, for every lasting drop, until 2026-12-04)."""
    out = {}
    for b in ("W1", "W2"):
        d = lc[lc["band"] == b]
        if len(d) < 6:
            out[b] = (np.nan, np.nan, 0)
            continue
        v = _visits(d["mjd"].to_numpy(float), d["flux"].to_numpy(float))
        inside = (v["mjd"] >= t0_mjd) & (v["mjd"] <= t1_mjd)
        ref = (v["mjd"] < t0_mjd).to_numpy()
        if ref.sum() < WISE_MIN_BEFORE:
            ref = ~inside.to_numpy()
        if inside.sum() < 1 or ref.sum() < 3:
            out[b] = (np.nan, np.nan, int(inside.sum()))
            continue
        n_in, n_out = int(inside.sum()), int(ref.sum())
        base = float(np.median(v.loc[ref, "flux"]))
        scatter = _scatter(np.std(v.loc[ref, "flux"], ddof=1), v.loc[ref, "err"], n_out - 1)
        err = scatter / base * np.sqrt(1 / n_in + np.pi / 2 / n_out)
        out[b] = (float(v.loc[inside, "flux"].mean() / base - 1), float(err), n_in)
    return out


def wise_slope(lc, t0_mjd, t1_mjd):
    """Per band: linear trend of the visit means inside [t0, t1], in fraction of the median per year, with its
    error from the residual scatter (floored and widened as in the module notes; None below 4 visits). For a steady fade, compare with Gaia's slope: grey
    blocking gives the same slope, dust in front WISE_OVER_G_DUST of it, a re-emitting shell the opposite sign."""
    out = {}
    for b in ("W1", "W2"):
        d = lc[(lc["band"] == b) & (lc["mjd"] >= t0_mjd) & (lc["mjd"] <= t1_mjd)]
        v = _visits(d["mjd"].to_numpy(float), d["flux"].to_numpy(float)) if len(d) else d
        if len(v) < 4:
            out[b] = (np.nan, np.nan, len(v))
            continue
        x = (v["mjd"].to_numpy() - v["mjd"].mean()) / 365.25
        med = np.median(v["flux"])
        y = v["flux"].to_numpy() / med
        slope, icpt = np.polyfit(x, y, 1)
        res = y - (slope * x + icpt)
        sd = _scatter(np.sqrt(np.sum(res ** 2) / (len(x) - 2)), v["err"] / med, len(x) - 2)
        err = sd / np.sqrt(np.sum(x ** 2))
        out[b] = (float(slope), float(err), len(v))
    return out


def reemission(delta, teff, temps=(300.0, 600.0, 1000.0)):
    """Fractional W1/W2 brightening if a shell absorbs a fraction delta of the star's light and re-emits it at
    each temperature (energy.budget, blackbody grains). dict band -> array over temps."""
    e = budget.excess_per_f(teff, np.asarray(temps, float))[0]
    return {b: delta * e[:, budget.BANDS.index(b)] for b in ("W1", "W2")}


def wise_predictions(delta, teff):
    """Expected fractional W1/W2 change for a G deficit delta under each explanation."""
    rem = reemission(delta, teff)
    return {b: {"grey": -delta, "dust_in_front": -delta * WISE_OVER_G_DUST[b],
                "dust_shell_300K": float(rem[b][0]), "dust_shell_1000K": float(rem[b][2])}
            for b in ("W1", "W2")}


def after(ztf, split_mjd=DR4_END_MJD):
    """Per ZTF band: median flux before and after split_mjd (each light curve normalised to its own median, so
    the change is a fraction) and the slope after it, in fraction per year. ztf: band, t (BTJD), flux."""
    out = {}
    for b, d in ztf.groupby("band"):
        mjd = d["t"].to_numpy(float) + 2457000.0 - 2400000.5
        f = d["flux"].to_numpy(float)
        pre, post = f[mjd < split_mjd], f[mjd >= split_mjd]
        if len(pre) < 10 or len(post) < 10:
            continue
        x = (mjd[mjd >= split_mjd] - split_mjd) / 365.25
        slope = float(np.polyfit(x, post, 1)[0]) if np.ptp(x) > 0.5 else np.nan
        out[b] = {"pre": float(np.median(pre)), "post": float(np.median(post)),
                  "change": float(np.median(post) / np.median(pre) - 1), "slope_post_per_yr": slope,
                  "n_pre": len(pre), "n_post": len(post)}
    return out
