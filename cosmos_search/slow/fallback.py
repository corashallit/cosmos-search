"""Which stars to fetch first when light curves only come one star at a time.

ESA's DR4 page names DataLink as the way to epoch photometry, and DataLink gives 0.3 to 1.5 light curves a second:
26,000 to 130,000 stars a day against 2 x 10^9 in the release. If the bulk files are late or absent, the search
cannot read every star (`summary`), so the order of fetching decides what it can find. Three lists, in order:

1. `watch`: stars DR3 already showed fading at its end (the DR3 trial's fading list: G < 17, a fade still under
   way, strength above 3, no eclipsing, pulsating or AGN class). Each carries a prediction written before DR4
   (`predict`), so DR4 confirms or refutes it star by star: the first hour's check of the whole chain.
2. `known`: the known answers (`known`: Boyajian's star, fading Gaia alerts, R CrB, UX Ori and DY Per stars).
3. `abbe`: on release day, stars brighter than a limit whose G Abbe value in `all_source_photometry` is in the
   lowest share of their magnitude bin (`abbe_adql`), then `clean`. Before release, the Abbe value computed from
   DR3's per-visit light curves was the right cut for smooth changes: on DR3's Andromeda field a 1% share picked
   most steady fades of 1% a year on quiet stars (docs/arms/slow-changes.md).

   DR4 publishes something else (found on release day, 2026-12-03). `phot_g_n_cal` counts CCD observations, 8.7
   per transit (417 stars against their DataLink light curves), and `phot_g_abbe_value` is the Abbe value of those
   CCD fluxes in time order. Eight of nine consecutive pairs are CCDs of one transit, seconds apart, so the value
   is about (CCD noise + one ninth of the variance between transits) / (CCD noise + variance between transits):
   it falls with how far the variance between transits stands above the CCD noise, and barely with how slowly
   the star changes (a star varying faster than its visits still reaches 1/9). On those 417 stars it did not
   correlate with the per-transit Abbe value of their light curves (r = -0.08; per-transit values 0.06 to 1.35,
   median 0.70). The lowest values go to stars with few transits (min_n was meant as 20 transits and let in 2),
   to close pairs (whose flux changes with the scan direction) and to known periodic variables: of the 20,000
   lowest with 30 or more transits, 38% have RUWE > 1.4, 53% ipd_frac_multi_peak > 10%, 33% duplicated_source,
   and 34% are DPAC LPVs. So the list keeps stars with `MIN_N_CAL` CCD observations (about 30 transits) and
   `clean` keeps single stars with no periodic class (`annotate_adql` fetches what it needs): 358 of those
   20,000, mostly unclassified, SOLARLIKE, YSO and RS CVn stars.

`scripts/slow_fallback.py` writes the lists.
"""

import numpy as np
import pandas as pd

from cosmos_search.slow import drift
from cosmos_search.slow.select import MIN_N_CAL

DR4_END_BTJD = 1868.5          # 2020-01-20, the last DR4 observation, in the light curves' time (JD - 2457000)
YEAR = 365.25
ABBE_COLUMNS = "source_id, phot_g_mean_mag, bp_rp, phot_g_n_cal, phot_g_abbe_value"
# DPAC classes (all_source_flags.phot_variable_best_class) whose light curves are explained already, or are not stars
PERIODIC_CLASSES = frozenset({"LPV", "RR", "ECL", "CEP", "DSCT|SXPHE", "ELL", "AGN", "GALAXY", "CV", "SDB", "WD",
                              "MICROLENSING", "SN", "ACYG", "BCEP", "SPB", "HB", "EP"})
ANNOTATE_COLUMNS = ("source_id", "phot_variable_best_class", "ruwe", "ipd_frac_multi_peak", "duplicated_source",
                    "parallax", "parallax_over_error")


def predict(watch, t_end=DR4_END_BTJD):
    """What DR4 should show for each DR3 watch-list star if its fade went on, from its DR3 trend (`slope`,
    fraction of flux a year; `slope_z`; `t_first`, `t_last`):

    - pred_slope: the same trend over DR4's span;
    - pred_change_since_dr3: the level at DR4's end against DR3's last visits, as a fraction (negative: fainter);
    - pred_slope_z: the trend's significance over DR4's span at the same scatter and cadence, which grows as the
      span to the power 1.5;
    - prediction: the same in words.

    `outcome` compares these with DR4's trend."""
    s, z = watch["slope"].to_numpy(float), watch["slope_z"].to_numpy(float)
    t0, t1 = watch["t_first"].to_numpy(float), watch["t_last"].to_numpy(float)
    years = (t_end - t1) / YEAR
    out = pd.DataFrame({"pred_slope": s, "pred_change_since_dr3": s * years,
                        "pred_slope_z": z * ((t_end - t0) / np.maximum(t1 - t0, 1.0)) ** 1.5}, index=watch.index)
    kind = watch["fade_kind"].to_numpy() if "fade_kind" in watch else np.full(len(watch), "")
    out["prediction"] = [
        (f"keeps fading at {-100 * a:.1f}% a year: {-100 * c:.1f}% fainter at DR4's end than at DR3's"
         if a < 0 else "DR3 trend not downward: the DR3 episode should still show in DR4's first three years")
        + ("; the drop DR3 saw is not recovered" if k == "drop" else "")
        for a, c, k in zip(s, out["pred_change_since_dr3"], kind)]
    return out


def outcome(pred_slope, slope, slope_err):
    """DR4's verdict on a watch-list prediction, from DR4's trend and its error: "continued" (at least half the
    predicted rate, and that far from zero by 3 errors), "slowed" (same sign, 3 errors from zero, under half the
    rate), "stopped" (within 3 errors of zero) or "reversed"."""
    p, s, e = (np.asarray(x, float) for x in (pred_slope, slope, slope_err))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = s / e
        same = np.sign(s) == np.sign(p)
        out = np.where(np.abs(z) < 3, "stopped", np.where(~same, "reversed",
                       np.where(np.abs(s) >= 0.5 * np.abs(p), "continued", "slowed")))
    return np.where(np.isfinite(z) & np.isfinite(p), out, "")


def abbe_sample_adql(n, table="gaiadr4.all_source_photometry", min_n=MIN_N_CAL, g_max=16.0):
    """A random sample of sources brighter than g_max (random_index_as is a random permutation), from which the
    Abbe cut per G bin is set on DR4's own stars."""
    return (f"SELECT {ABBE_COLUMNS}\nFROM {table}\n"
            f"WHERE random_index_as < {int(n)} AND phot_g_n_cal >= {min_n} AND phot_g_mean_mag < {g_max:g}")


def abbe_cuts(sample, share=0.01):
    """The G Abbe value below which `share` of the sample's stars lie, per G bin: gbin, abbe_max."""
    d = sample.assign(gbin=drift.star_cells(sample)["gbin"].to_numpy())
    return d.groupby("gbin")["phot_g_abbe_value"].quantile(share).rename("abbe_max").reset_index()


def abbe_adql(cuts, table="gaiadr4.all_source_photometry", min_n=MIN_N_CAL, source_id_range=None):
    """Stars whose G Abbe value is below their G bin's cut (`abbe_cuts`), optionally in a source_id range (a slice
    of the sky, `select.slice_ranges`). Column names follow the DR4 draft data model of 2026-06-26."""
    e = drift.G_EDGES
    bins = "\n     OR ".join(
        f"(phot_g_mean_mag >= {e[int(c.gbin)]:g} AND phot_g_mean_mag < {e[int(c.gbin) + 1]:g} "
        f"AND phot_g_abbe_value < {c.abbe_max:.5g})" for c in cuts.sort_values("gbin").itertuples())
    where = f"phot_g_n_cal >= {min_n}"
    if source_id_range is not None:
        where += f" AND source_id BETWEEN {int(source_id_range[0])} AND {int(source_id_range[1])}"
    return f"SELECT {ABBE_COLUMNS}\nFROM {table}\nWHERE {where}\n  AND ({bins})"


def annotate_adql(upload="ids", release="gaiadr4"):
    """Class, RUWE and blend flags for the stars of an uploaded table (TAP_UPLOAD.<upload>, column source_id).
    ESA's sync endpoint answered 5,000 ids in about 35 s on 2026-12-03; 20,000 with a third join timed out."""
    return (f"SELECT u.source_id, f.phot_variable_best_class, a.ruwe, a.ipd_frac_multi_peak, a.duplicated_source, "
            f"a.parallax, a.parallax_over_error\nFROM TAP_UPLOAD.{upload} AS u\n"
            f"JOIN {release}.all_source_flags AS f ON f.source_id = u.source_id\n"
            f"JOIN {release}.all_source_astrometry AS a ON a.source_id = u.source_id")


def clean(abbe, annot, min_n=MIN_N_CAL, ruwe_max=1.4, multi_peak_max=2):
    """The Abbe stars worth a light curve: at least `min_n` CCD observations, a BP - RP colour, an `annot` row
    (`annotate_adql`) with no class in PERIODIC_CLASSES, RUWE below `ruwe_max`, ipd_frac_multi_peak (percent) at most
    `multi_peak_max` and duplicated_source false. Inner join on source_id, so ids stay int64."""
    a = abbe[(abbe["phot_g_n_cal"] >= min_n) & abbe["bp_rp"].notna()]
    m = a.merge(annot[list(ANNOTATE_COLUMNS)], on="source_id", how="inner")
    cls = m["phot_variable_best_class"].fillna("").astype(str)
    keep = (~cls.isin(PERIODIC_CLASSES) & (m["ruwe"] < ruwe_max) & (m["ipd_frac_multi_peak"] <= multi_peak_max)
            & ~m["duplicated_source"].fillna(True).astype(bool))
    return m[keep.to_numpy()].reset_index(drop=True)


def ordered(watch=None, known=None, abbe=None):
    """One fetch order from the three lists: source_id, list, order, phot_g_mean_mag and each list's own columns.
    Watch-list stars brightest first, known answers as given, Abbe stars by how far below their bin's cut they
    are (smoothest first). A star keeps its first place."""
    parts = []
    if watch is not None and len(watch):
        w = pd.concat([watch, predict(watch)], axis=1).sort_values("phot_g_mean_mag")
        parts.append(w.assign(list="watch"))
    if known is not None and len(known):
        k = known[known["source_id"].notna()].copy()
        k["source_id"] = k["source_id"].astype(np.int64)
        if "phot_g_mean_mag" not in k and "g_mag" in k:
            k = k.rename(columns={"g_mag": "phot_g_mean_mag"})
        parts.append(k.assign(list="known"))
    if abbe is not None and len(abbe):
        a = abbe.copy()
        if "abbe_max" in a:
            a = a.assign(abbe_ratio=a["phot_g_abbe_value"] / a["abbe_max"]).sort_values("abbe_ratio")
        parts.append(a.assign(list="abbe"))
    if not parts:
        return pd.DataFrame(columns=["source_id", "list", "order"])
    out = pd.concat(parts, ignore_index=True).drop_duplicates("source_id").reset_index(drop=True)
    out.insert(1, "order", np.arange(len(out)))
    return out
