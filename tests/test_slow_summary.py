import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from cosmos_search.gaia import epoch
from cosmos_search.slow import detect, drift, kinds, period, rule_v3, search, summary

LEVEL6 = 2 ** 35 * 4 ** 6      # source_ids per level-6 HEALPix pixel


def shapes(rng, t, kind):
    """Fractional flux change of one star at times t."""
    x = (t - t.min()) / (t.max() - t.min())
    if kind == "fade":
        return -0.03 * x
    if kind == "rise":
        return 0.03 * x
    if kind == "dip":
        return -0.04 * ((x > 0.4) & (x < 0.6))
    if kind == "drop":
        return -0.04 * (x > 0.7)
    if kind == "jump":
        return 0.04 * (x > 0.7)
    if kind == "repeat":
        return -0.05 * ((t % 90.0) < 20.0)
    return np.zeros(len(t))


def lightcurves(rng, kinds_=("noise",) * 6, n_visits=45, span=1000.0, sigma=0.002, flux=3e4, sid0=1, bands=True,
                drop=0.1, extra=None):
    """Light curves (epoch.SCHEMA) of stars with the given shapes: two G epochs a visit, BP and RP on most transits,
    one star in ten with few visits. extra: {star index: factor on its BP and RP fluxes} (a neighbour's light)."""
    rows = []
    for i, kind in enumerate(kinds_):
        n = 4 if kind == "short" else n_visits
        tv = np.sort(rng.uniform(1700.0, 1700.0 + span, n))
        t = np.sort(np.r_[tv, tv + 0.074])
        tid = np.arange(len(t)) + 1000 * i
        y = shapes(rng, t, kind)
        for band, scale in (("G", 1.0), ("BP", 0.4), ("RP", 0.6)):
            if band != "G" and not bands:
                continue
            keep = np.ones(len(t), bool) if band == "G" else rng.random(len(t)) > drop
            if band != "G":
                scale *= (extra or {}).get(i, 1.0)
            f = flux * scale * (1 + y[keep] + rng.normal(0, sigma, keep.sum()))
            rows.append(pd.DataFrame({"source_id": sid0 + i, "band": band, "t": t[keep], "flux": f,
                                      "err": np.full(keep.sum(), flux * scale * sigma), "flags": 0,
                                      "transit_id": tid[keep], "fov": 1, "ccd_row": 1, "n_obs": 9}))
    df = pd.concat(rows, ignore_index=True)
    return pa.Table.from_pandas(df, schema=epoch.SCHEMA, preserve_index=False)


KINDS = ("noise", "fade", "rise", "dip", "drop", "jump", "repeat", "short", "noise", "noise", "fade", "dip")


def test_summary_equals_the_detector_on_every_star():
    rng = np.random.default_rng(1)
    lc = lightcurves(rng, KINDS * 4)
    ep, _ = summary.corrected_epochs(lc)
    s = summary.star_summary(lc).set_index("source_id")
    d = detect.star_features(ep).set_index("source_id")
    assert len(s) == len(KINDS) * 4 and len(d) == len(s) - 4          # the four short stars have no scores
    short = s.index.difference(d.index)
    assert s.loc[short, "sigma_visit"].isna().all() and (s.loc[short, "n_visits"] == 4).all()
    assert np.isfinite(s.loc[short, "g_mag"]).all()
    s = s.loc[d.index]
    for c in ("n_visits", "t_first", "t_last", "sigma_visit", "abbe", "s_fade", "s_rise", "dim_t0", "dim_t1",
              "rise_t0", "dim_depth"):
        np.testing.assert_allclose(s[c].to_numpy(float), d[c].to_numpy(float), rtol=1e-12, atol=1e-15, err_msg=c)
    for c in ("slope", "slope_z", "slope_err", "slope_g", "slope_g_err", "slope_bp", "slope_bp_err", "slope_rp",
              "slope_rp_err"):
        np.testing.assert_allclose(s[c].to_numpy(float), d[c].to_numpy(float), rtol=1e-9, atol=1e-13, err_msg=c)
    assert (s["fade_kind"] == d["fade_kind"]).all() and (s["rise_kind"] == d["rise_kind"]).all()
    assert set(s["fade_kind"]) >= {"dip", "fade", "drop"} and set(s["rise_kind"]) >= {"bump", "rise", "jump"}


def test_repeat_bound_is_never_below_the_period_search():
    rng = np.random.default_rng(2)
    lc = lightcurves(rng, KINDS * 4, n_visits=40)
    ep, _ = summary.corrected_epochs(lc)
    s = summary.star_summary(lc).set_index("source_id")
    p = period.star_features(ep).set_index("source_id")
    s = s.loc[p.index]
    assert len(p) > 40
    assert p["s_rep_any"].notna().all() and p["s_rep"].notna().sum() >= 8
    assert (p["s_rep_any"].to_numpy() <= s["rep_bound"].to_numpy()).all()          # the best window of any period
    assert (p["s_rep_bright"].to_numpy() <= s["rep_bound_bright"].to_numpy()).all()
    assert not (p["s_rep"].to_numpy() > s["rep_bound"].to_numpy()).any()           # NaN where no period qualifies
    # the bound is tight enough to be useful: within a factor of three of the score for repeated dips
    rep = s.index[(s.index - 1) % len(KINDS) == KINDS.index("repeat")]
    assert (p.loc[rep, "s_rep"] > 7).all() and (s.loc[rep, "rep_bound"] < 3 * p.loc[rep, "s_rep"]).all()


def test_magnitudes_and_cells_come_from_the_light_curve():
    rng = np.random.default_rng(3)
    zp = summary.ZERO_POINTS_DR4  # these light curves run past DR3's end, so they are read as DR4's
    lc = lightcurves(rng, ("noise",) * 3, flux=10 ** ((zp["G"] - 15.2) / 2.5))
    s = summary.star_summary(lc)
    assert s["g_mag"].to_numpy() == pytest.approx(15.2, abs=0.01)
    assert s["bp_rp"].to_numpy() == pytest.approx(zp["BP"] - zp["RP"] - 2.5 * np.log10(0.4 / 0.6), abs=0.01)
    assert (s["gbin"] == np.digitize(15.2, drift.G_EDGES[1:-1])).all()
    assert s["flux_ratio"].to_numpy() == pytest.approx(1.0, abs=0.002)        # (0.4 + 0.6) / 1 of the G flux
    more = summary.star_summary(lightcurves(rng, ("noise",) * 3, extra={1: 1.25}))
    assert more["flux_ratio"].to_numpy() == pytest.approx([1.0, 1.25, 1.0], abs=0.003)
    assert more["bp_rp"].to_numpy() == pytest.approx(s["bp_rp"].to_numpy(), abs=0.01)   # the colour is unchanged
    assert summary.star_summary(lightcurves(rng, ("noise",) * 2, bands=False))["flux_ratio"].isna().all()
    cells = pd.DataFrame({"gbin": np.int8(2), "cbin": np.int8(0)}, index=pd.Index([1], name="source_id"))
    s2 = summary.star_summary(lc, cells=cells)
    assert s2["gbin"].tolist() == [2, s["gbin"].iloc[1], s["gbin"].iloc[2]]   # a catalogue's cell where it has one


def test_drift_table_is_applied():
    rng = np.random.default_rng(4)
    lc = lightcurves(rng, ("noise",) * 60, sigma=0.001)
    ep, stars = summary.corrected_epochs(lc)
    cells = stars[["gbin", "cbin"]]
    shifted = ep.assign(frac=ep["frac"] + 0.01 * (ep["t"] - 2200.0) / 365.25)     # a shared +1% a year
    table = drift.fit(shifted, cells, min_stars=10)
    plain = summary.star_summary(lc)
    shifted_lc = lc.set_column(lc.schema.get_field_index("flux"), "flux", pa.array(
        np.asarray(lc["flux"]) * (1 + 0.01 * (np.asarray(lc["t"]) - 1700.0) / 365.25)))
    with_table = summary.star_summary(shifted_lc, table)
    assert np.median(summary.star_summary(shifted_lc)["slope"]) == pytest.approx(0.01, abs=0.001)
    assert np.median(with_table["slope"]) == pytest.approx(0.0, abs=0.0005)
    assert np.median(plain["slope"]) == pytest.approx(0.0, abs=0.0005)


def test_stored_summary_round_trips(tmp_path):
    rng = np.random.default_rng(5)
    s = summary.star_summary(lightcurves(rng, KINDS * 2))
    summary.write(s.assign(full=True, ref=True), tmp_path / "s.parquet", extra=("full", "ref"))
    back = summary.from_store(pd.read_parquet(tmp_path / "s.parquet"))
    assert (back["gbin"] == s["gbin"]).all() and (back["cbin"] == s["cbin"]).all()
    for c in ("slope", "slope_err", "s_fade", "s_rise", "sigma_visit", "abbe", "g_mag", "slope_bp", "flux_ratio"):
        np.testing.assert_allclose(back[c].to_numpy(float), s[c].to_numpy(float), rtol=2e-6, equal_nan=True, err_msg=c)
    np.testing.assert_allclose(back["slope_z"], s["slope_z"], rtol=1e-5, equal_nan=True)
    strong = s["s_fade"].to_numpy() >= summary.STORE_MIN_SCORE
    assert strong.any() and (~strong).any()
    assert (back.loc[strong, "fade_kind"] == s.loc[strong, "fade_kind"]).all()
    np.testing.assert_allclose(back.loc[strong, "dim_t0"], s.loc[strong, "dim_t0"], rtol=1e-6)
    assert back.loc[~strong, "dim_t0"].isna().all() and (back.loc[~strong, "fade_kind"] == "").all()
    np.testing.assert_allclose(back["rep_bound"], np.fmax(s["rep_bound"], s["rep_bound_bright"]), rtol=2e-6,
                               equal_nan=True)
    assert back["full"].all() and back["n_visits"].dtype == np.int16


def stars_frame(rng, n, pixel=0, g=(13.0, 13.4), offset=0.0, scatter=0.002, err=0.002):
    """A summary-like frame of n stars in one level-6 pixel."""
    sid = pixel * LEVEL6 + rng.integers(1, LEVEL6, n)
    slope = offset + rng.normal(0, scatter, n)
    return pd.DataFrame({"source_id": sid, "g_mag": rng.uniform(*g, n), "slope": slope, "slope_err": err,
                         "slope_z": slope / err})


def test_reference_removes_an_offset_shared_by_neighbours_of_similar_brightness():
    rng = np.random.default_rng(6)
    bright = stars_frame(rng, 400, pixel=3, g=(12.0, 12.49), offset=0.002)       # +0.2% a year, one error
    faint = stars_frame(rng, 400, pixel=3, g=(16.0, 16.49), offset=0.0)
    other = stars_frame(rng, 400, pixel=9, g=(12.0, 12.49), offset=-0.001)
    s = pd.concat([bright, faint, other], ignore_index=True)
    ref = summary.reference_table(s)
    out = summary.apply_reference(s, ref)
    assert (out["ref_level"] == 6).all() and (out["n_ref"] == 400).all()
    b = out.iloc[:400]
    assert np.median(b["slope_z_raw"]) == pytest.approx(1.0, abs=0.15)
    assert np.median(b["slope_z"]) == pytest.approx(0.0, abs=1e-9)
    assert b["slope_ref"].iloc[0] == pytest.approx(0.002, abs=0.0003)
    assert out.iloc[800:]["slope_ref"].iloc[0] == pytest.approx(-0.001, abs=0.0003)
    # the median's error is added to the star's own
    assert 0 < b["slope_ref_err"].iloc[0] < 0.0003
    z = (b["slope"] - b["slope_ref"]) / np.hypot(b["slope_err"], b["slope_ref_err"])
    np.testing.assert_allclose(b["slope_z"], z)


def test_reference_falls_back_to_coarser_pixels_and_keeps_a_fake_out():
    rng = np.random.default_rng(7)
    # 8 level-6 pixels of one level-5 pixel with 20 stars each: only the level-5 cell reaches 50
    s = pd.concat([stars_frame(rng, 20, pixel=k, offset=0.001) for k in range(4, 8)]
                  + [stars_frame(rng, 20, pixel=k, offset=0.001) for k in range(4, 8)], ignore_index=True)
    ref = summary.reference_table(s)
    out = summary.apply_reference(s, ref)
    assert (out["ref_level"] == 5).all() and (out["n_ref"] == 160).all()
    # a fake made from one of these stars, 3% a year fainter, is measured against the real stars' table
    fake = s.iloc[[0]].assign(slope=s["slope"].iloc[0] - 0.03, g_mag=20.9)
    got = summary.apply_reference(fake, ref, g_mag=s["g_mag"].iloc[[0]].to_numpy())
    assert got["slope_ref"].iloc[0] == out["slope_ref"].iloc[0]
    assert got["slope_z"].iloc[0] < -10
    # no cell at all: the unreferenced significance is kept
    lone = stars_frame(rng, 5, pixel=900)
    none = summary.apply_reference(lone, summary.reference_table(lone))
    assert (none["n_ref"] == 0).all() and (none["slope_z"] == none["slope_z_raw"]).all()


def test_reference_has_a_colour_term_that_adds_to_the_sky_cells():
    rng = np.random.default_rng(17)
    # Two pixels with different sky offsets. In each: 300 stars of middling colour and 120 red ones that brighten
    # 0.3% a year more (1.5 errors); 10 very red ones, too few for a colour row, and 5 stars without a colour.
    def pixel(k, sky):
        mid = stars_frame(rng, 300, pixel=k, offset=sky).assign(bp_rp=rng.uniform(0.85, 0.95, 300))
        red = stars_frame(rng, 120, pixel=k, offset=sky + 0.003).assign(bp_rp=rng.uniform(2.3, 2.5, 120))
        rare = stars_frame(rng, 10, pixel=k, offset=sky + 0.003).assign(bp_rp=3.4)
        blank = stars_frame(rng, 5, pixel=k, offset=sky).assign(bp_rp=np.nan)
        return pd.concat([mid, red, rare, blank], ignore_index=True).assign(group=np.repeat(
            ["mid", "red", "rare", "blank"], [300, 120, 10, 5]))
    s = pd.concat([pixel(3, 0.001), pixel(9, -0.002)], ignore_index=True)
    ref = summary.reference_table(s)
    sky, colour = ref[ref["level"] > summary.REF_COLOUR], ref[ref["level"] == summary.REF_COLOUR]
    assert (sky["crange"] == summary.REF_ALL_COLOURS).all() and sorted(colour["crange"]) == [2, 8]
    assert colour["n"].tolist() == [600, 240] or colour["n"].tolist() == [240, 600]
    out = summary.apply_reference(s, ref)
    assert (out["ref_level"] == 6).all() and (out["n_ref"] == 435).all()         # every star keeps its level-6 cell
    med = out.groupby("group")["slope_z"].median()
    assert abs(med["mid"]) < 0.05 and abs(med["red"]) < 0.05
    # without the colour term the sky cell's median sits between the two colours, and neither is at zero
    plain = summary.apply_reference(s, sky).groupby(s["group"])["slope_z"].median()
    assert plain["red"] > 0.9 and plain["mid"] < -0.1
    # too few of its colour for a row, or no colour: the sky cell alone
    alone = summary.apply_reference(s, sky)
    for g in ("rare", "blank"):
        np.testing.assert_allclose(out.loc[s["group"] == g, "slope_z"], alone.loc[s["group"] == g, "slope_z"])
    # the colour row's error adds to the sky cell's
    r = out[s["group"] == "red"]
    assert (r["slope_ref_err"] > alone.loc[s["group"] == "red", "slope_ref_err"]).all()
    # a frame without colours, and a table made before the colour term, give the sky cells alone
    np.testing.assert_allclose(summary.apply_reference(s.drop(columns="bp_rp"), ref)["slope_z"], alone["slope_z"])
    np.testing.assert_allclose(summary.apply_reference(s, sky.drop(columns="crange"))["slope_z"], alone["slope_z"])
    assert (summary.reference_table(s.drop(columns="bp_rp"))["level"] > summary.REF_COLOUR).all()
    # a fake is placed by its host's colour as well as its host's magnitude
    host = s[s["group"] == "red"].iloc[[0]]
    fake = host.assign(slope=host["slope"].iloc[0] - 0.03, g_mag=20.9, bp_rp=0.9)
    got = summary.apply_reference(fake, ref, g_mag=host["g_mag"].to_numpy(), bp_rp=host["bp_rp"].to_numpy())
    assert got["slope_ref"].iloc[0] == r["slope_ref"].iloc[0] and got["slope_z"].iloc[0] < -10
    # a whole-sky run: sky rows region by region, colour rows from a bounded sample of every file's residuals
    halves = [s[s["source_id"] < 5 * LEVEL6], s[s["source_id"] >= 5 * LEVEL6]]
    samples = [summary.residual_sample(h, per_cell=100) for h in halves]
    assert [len(x) for x in samples] == [215, 215]                               # 100 + 100 + 10 + 5 a file
    rows = summary.colour_rows(summary.bound_sample(pd.concat(samples, ignore_index=True), 10_000))
    by_parts = pd.concat([summary.reference_table(h, colours=False) for h in halves] + [rows], ignore_index=True)
    again = summary.apply_reference(s, by_parts).groupby(s["group"])["slope_z"].median()
    assert abs(again["mid"]) < 0.1 and abs(again["red"]) < 0.1


def test_reference_has_a_flux_excess_term_counted_from_the_stars_own_median_ratio():
    rng = np.random.default_rng(23)

    def ratio(colour, g):               # the median flux ratio rises with colour and sits higher for faint stars
        return 1.15 + 0.1 * colour + 0.05 * (g > 14)

    def group(n, pixel, g, excess, trend):
        d = stars_frame(rng, n, pixel=pixel, g=g, offset=0.001 + trend)
        d["bp_rp"] = rng.uniform(0.82, 0.98, n)
        d["flux_ratio"] = ratio(d["bp_rp"], d["g_mag"]) + excess + rng.normal(0, 0.001, n)
        return d
    # per pixel: 600 single stars; 150 with an excess of 0.15, whose trend is 0.3% a year lower (1.5 errors);
    # 20 with an excess of 0.7, too few for a row; fainter stars with a higher median ratio, 80 of them with the
    # same excess of 0.15 and a trend 0.6% a year lower; and 5 stars without a flux ratio
    parts, names = [], []
    for k in (3, 9):
        for name, n, g, excess, trend in (("single", 600, (13.0, 13.4), 0.0, 0.0), ("mixed", 150, (13.0, 13.4), 0.15, -0.003),
                                          ("rare", 20, (13.0, 13.4), 0.7, -0.01), ("faint", 300, (14.1, 14.4), 0.0, 0.0),
                                          ("faint mixed", 80, (14.1, 14.4), 0.15, -0.006), ("blank", 5, (13.0, 13.4), 0.0, 0.0)):
            parts.append(group(n, k, g, excess, trend))
            names += [name] * n
    s = pd.concat(parts, ignore_index=True).assign(group=names)
    s.loc[s["group"] == "blank", "flux_ratio"] = np.nan
    ref = summary.reference_table(s)
    locus, rows = ref[ref["level"] == summary.REF_LOCUS], ref[ref["level"] == summary.REF_EXCESS]
    assert len(locus) >= 6 and set(locus["grange"]) == set(summary._g_bin([13.2, 14.2]))
    # the excess is counted from the median ratio of the star's own magnitude and colour
    e = pd.Series(summary.flux_excess(ref, s["g_mag"], s["bp_rp"], s["flux_ratio"])).groupby(s["group"]).median()
    assert abs(e["single"]) < 0.003 and abs(e["faint"]) < 0.003
    assert e["mixed"] == pytest.approx(0.15, abs=0.005) and e["faint mixed"] == pytest.approx(0.15, abs=0.005)
    assert np.isnan(e["blank"])
    # rows: no excess and 0.1 to 0.2 in each magnitude bin; the 40 stars at 0.7 are too few
    assert sorted(rows["pix"]) == [4, 4, 8, 8] and (rows["n"] >= 50).all()
    out = summary.apply_reference(s, ref)
    med = out.groupby("group")["slope_z"].median()
    for g in ("single", "mixed", "faint", "faint mixed"):
        assert abs(med[g]) < 0.07, g
    np.testing.assert_allclose(out["flux_excess"], summary.flux_excess(ref, s["g_mag"], s["bp_rp"], s["flux_ratio"]))
    # the scatter of the ratio among stars of the same magnitude and colour step: the 0.001 the single stars were
    # given and the ratio's change across a step of colour
    assert 0.001 < out.loc[s["group"] == "single", "flux_excess_scatter"].median() < 0.004
    assert out.loc[s["group"] == "blank", "flux_excess_scatter"].isna().all()
    # without the flux-excess rows the mixed stars sit low
    before = ref[ref["level"] != summary.REF_EXCESS]
    plain = summary.apply_reference(s, before)
    low = plain.groupby("group")["slope_z"].median()
    assert low["mixed"] < -0.9 and low["faint mixed"] < -2.0
    # no row for its excess, or no flux ratio: the sky and colour rows alone
    for g in ("rare", "blank"):
        np.testing.assert_allclose(out.loc[s["group"] == g, "slope_z"], plain.loc[s["group"] == g, "slope_z"])
    # the row's error adds to the others'
    m = s["group"] == "mixed"
    assert (out.loc[m, "slope_ref_err"] > plain.loc[m, "slope_ref_err"]).all()
    # a frame without flux ratios, and a table made before them, behave as before
    old = summary.reference_table(s.drop(columns="flux_ratio"))
    assert (old["level"] >= summary.REF_COLOUR).all()
    got = summary.apply_reference(s.drop(columns="flux_ratio"), ref)
    np.testing.assert_allclose(got["slope_z"], plain["slope_z"])
    assert "flux_excess" not in got and "flux_excess" not in summary.apply_reference(s, old)
    np.testing.assert_allclose(summary.apply_reference(s, old)["slope_z"], plain["slope_z"])
    # and so does a frame with flux ratios when the flux-excess part is declined (the occurrence limit)
    declined = summary.apply_reference(s, ref, flux_ratio=False)
    np.testing.assert_allclose(declined["slope_z"], plain["slope_z"])
    assert "flux_excess" not in declined
    # a fake is placed by its host's flux ratio
    host = s[m].iloc[[0]]
    fake = host.assign(slope=host["slope"].iloc[0] - 0.03, flux_ratio=1.23)
    placed = summary.apply_reference(fake, ref, flux_ratio=host["flux_ratio"].to_numpy())
    assert placed["slope_ref"].iloc[0] == out.loc[m, "slope_ref"].iloc[0] and placed["slope_z"].iloc[0] < -10
    # a whole-sky run: median ratios from a sample of every file, then residual samples drawn by colour and by
    # excess, bounded as they are read
    halves = [s[s["source_id"] < 5 * LEVEL6], s[s["source_id"] >= 5 * LEVEL6]]
    steps = pd.concat([summary.locus_sample(h, per_cell=400) for h in halves], ignore_index=True)
    assert set(summary.locus_sample(steps, 400)["source_id"]) == set(summary.locus_sample(s, 400)["source_id"])
    coarse = summary.locus_rows(steps)
    samples = [summary.residual_sample(h, per_cell=100, coarse=coarse) for h in halves]
    for x in samples:
        assert x["by_colour"].sum() == 200                     # one colour range in two magnitude bins
        assert x.loc[x["by_excess"]].groupby([summary._g_bin(x.loc[x["by_excess"], "g_mag"]),
                                              summary.excess_range(x.loc[x["by_excess"], "excess"])]).size().max() == 100
    both = summary.bound_sample(pd.concat(samples, ignore_index=True), 150)
    whole = summary.bound_sample(pd.concat([summary.residual_sample(h, per_cell=10 ** 6, coarse=coarse) for h in halves],
                                           ignore_index=True), 150)
    assert both["by_colour"].sum() == 300                      # bounded again, 150 a cell
    assert set(both.loc[both["by_colour"], "source_id"]) == set(whole.loc[whole["by_colour"], "source_id"])
    full = summary.bound_sample(pd.concat(samples, ignore_index=True), 10_000)
    colour = summary.colour_rows(full)
    by_parts = pd.concat([summary.reference_table(h, colours=False) for h in halves]
                         + [coarse, colour, summary.excess_rows(full, colour)], ignore_index=True)
    again = summary.apply_reference(s, by_parts).groupby(s["group"])["slope_z"].median()
    for g in ("single", "mixed", "faint", "faint mixed"):
        assert abs(again[g]) < 0.15, g


def test_cell_sample_is_bounded_and_repeatable():
    rng = np.random.default_rng(8)
    s = pd.concat([stars_frame(rng, 500, pixel=1), stars_frame(rng, 30, pixel=70)], ignore_index=True)
    a = summary.cell_sample(s, level=6, per_cell=100)
    b = summary.cell_sample(s.sample(frac=1.0, random_state=1), level=6, per_cell=100)
    assert len(a) == 130 and set(a["source_id"]) == set(b["source_id"])
    again = summary.cell_sample(a, level=6, per_cell=100)
    assert set(again["source_id"]) == set(a["source_id"])                # sampling a sample changes nothing


def test_score_all_flags_the_stars_the_detector_on_every_star_flags():
    rng = np.random.default_rng(9)
    lc = lightcurves(rng, KINDS * 8 + ("noise",) * 60, flux=10 ** ((25.6874 - 14.2) / 2.5))
    thr, thr_p, table = rule_v3.load()
    summ, stats, keep = search.score_all(lc, table, thr, thr_p)
    assert len(summ) == len(KINDS) * 8 + 60
    assert summ["full"].sum() == len(stats) < len(summ)                   # the quiet majority needs no more
    ref = summary.reference_table(summ)
    new = search.merge(summary.apply_reference(summ, ref), stats)
    cells = summ.set_index("source_id")[["gbin", "cbin"]]
    old = search.score(lc, cells, table).merge(cells.reset_index(), on="source_id")
    old = summary.apply_reference(old.merge(summ[["source_id", "g_mag", "bp_rp"]], on="source_id"), ref)
    shared = rule_v3.shared(old)
    f_old = search.flag(old, shared_flags=shared).set_index("id")
    f_new = search.flag(new[new["sigma_visit"].notna()].reset_index(drop=True)).set_index("id").loc[f_old.index]
    for c in ("flagged", "early", "rising", "rising_rep", "shared_fade", "shared_rise"):
        assert (f_new[c].to_numpy() == f_old[c].to_numpy()).all(), c
    assert f_old["flagged"].sum() >= 24 and f_old["rising"].sum() >= 16
    assert (f_new.loc[f_old["flagged"], "by"] == f_old.loc[f_old["flagged"], "by"]).all()
    # light curves are kept for the fading stars, not for the brightening ones
    fading = f_old.index[f_old["flagged"]]
    assert set(fading) <= set(keep)
    rising_only = f_old.index[f_old["rising"] & ~f_old["flagged"] & (f_old["strength"] < 0.5)]
    assert len(rising_only) and not set(rising_only) & set(keep)


def test_period_search_runs_only_where_the_bound_allows():
    rng = np.random.default_rng(10)
    lc = lightcurves(rng, ("noise",) * 80 + ("repeat",) * 4, flux=10 ** ((25.6874 - 14.2) / 2.5))
    thr, thr_p, table = rule_v3.load()
    _, stats, _ = search.score_all(lc, table, thr, thr_p)
    n_searched = int(stats["s_rep_any"].notna().sum())
    assert 4 <= n_searched < 30
    rep = stats.set_index("source_id").loc[[81, 82, 83, 84], "s_rep"]
    assert (rep > thr_p["G<19"]).all()
    faint = lightcurves(rng, ("repeat",) * 4, flux=10 ** ((25.6874 - 17.0) / 2.5))
    _, st, _ = search.score_all(faint, table, thr, thr_p)
    assert "s_rep" not in st or st["s_rep"].isna().all()                  # fainter than PERIOD_G_MAX: not searched
    _, st, _ = search.score_all(faint, table, thr, thr_p, period_g_max=18.0)
    assert (st["s_rep"] > thr_p["G<19"]).all()


def test_star_kind_places_stars_on_the_colour_magnitude_diagram():
    g = pd.DataFrame({
        "phot_g_mean_mag": [12.0, 8.0, 15.0, 12.0, 17.0, 18.0, 12.0, 12.0, 19.5],
        "parallax":        [10.0, 10.0, 10.0, 1.0, 20.0, 0.5, np.nan, 10.0, 0.01],
        "parallax_error":  [0.02, 0.02, 0.02, 0.02, 0.05, 0.3, np.nan, 0.02, 0.5],
        "bp_rp":           [0.8, 0.2, 2.5, 1.2, 0.3, 1.0, 1.0, np.nan, 0.6]})
    still = np.array([False] * 8 + [True])
    k = kinds.star_kind(g, still)
    assert k.tolist() == ["FGK dwarf", "hot dwarf", "M dwarf", "giant or subgiant", "white dwarf or subluminous",
                          "parallax too uncertain", "no astrometry", "no colour", "no measurable motion"]
    assert kinds.absolute_magnitude(12.0, 10.0) == pytest.approx(7.0)
    assert set(k) <= set(kinds.READ_ORDER)
    # a flux excess above 0.05, and above twice the scatter of the ratio at the star's magnitude where that is
    # given, is a kind of its own, read after the other moving stars; an excess below zero is not
    excess = np.array([0.2, 0.04, -0.07, np.nan, 0.08, 0.08, 0.3, 0.0, 0.5])
    k = kinds.star_kind(g, still, excess)
    assert k.tolist() == ["flux excess", "hot dwarf", "M dwarf", "giant or subgiant", "flux excess",
                          "flux excess", "flux excess", "no colour", "no measurable motion"]
    scatter = np.array([0.003, 0.003, 0.003, 0.003, 0.03, 0.05, np.nan, 0.003, 0.003])
    k = kinds.star_kind(g, still, excess, scatter)
    assert k.tolist() == ["flux excess", "hot dwarf", "M dwarf", "giant or subgiant", "flux excess",
                          "parallax too uncertain", "flux excess", "no colour", "no measurable motion"]
    order = kinds.READ_ORDER.index
    assert order("no astrometry") < order("flux excess") < order("no measurable motion")
    # a second peak in more than 2% of the transits makes a close pair, whatever else the star is but still
    multi = np.array([5.0, 2.0, np.nan, 40.0, 0.0, 3.0, 2.1, 0.0, 50.0])
    k = kinds.star_kind(g, still, excess, scatter, multi)
    assert k.tolist() == ["close pair", "hot dwarf", "M dwarf", "close pair", "flux excess",
                          "close pair", "close pair", "no colour", "no measurable motion"]
    assert order("flux excess") < order("close pair") < order("no measurable motion")


def test_rank_measures_fades_against_the_same_kind_of_stars_brightening():
    rng = np.random.default_rng(11)
    n = 400
    # dwarfs: fades and brightenings equally common, plus three clear fades; giants: as many strong either way
    dwarf_f, dwarf_r = rng.exponential(0.5, n), rng.exponential(0.5, n)
    dwarf_f[:3] = [9.0, 8.0, 7.0]
    dwarf_r[:3] = 0.1
    giant_f, giant_r = rng.exponential(3.0, n), rng.exponential(3.0, n)
    giant_r[:5] = 60.0                                        # and their strongest changes are brightenings
    stars = pd.DataFrame({"kind": ["FGK dwarf"] * n + ["giant or subgiant"] * n,
                          "strength": np.r_[dwarf_f, giant_f], "rise_strength": np.r_[dwarf_r, giant_r],
                          "phot_g_mean_mag": rng.uniform(10, 18, 2 * n)})
    r = kinds.rank(stars)
    assert (r["q_kind"].iloc[:3] < 0.5).all()                 # 3 fades against no brightening that strong
    assert r["n_fade_kind"].iloc[2] == 3 and r["n_rise_kind"].iloc[2] == 0
    assert r["q_kind"].iloc[n:].min() > 0.5                   # giants: nothing stands clear of their brightenings
    order = r["read_order"].to_numpy()
    assert sorted(order[:3].tolist()) == [0, 1, 2]            # the three dwarfs come first
    assert order[:n].max() < order[n:].min()                  # every dwarf before any giant
    assert sorted(order.tolist()) == list(range(2 * n))
    classified = np.zeros(2 * n, bool)
    classified[0] = True
    r2 = kinds.rank(stars, classified=classified)
    assert r2["read_order"].iloc[0] > r2["read_order"].iloc[3:n].max()   # classified: after its kind's others
    # ties in q_kind (here every weak dwarf) go strongest first, then brightest
    weak = r.iloc[3:n].assign(f=dwarf_f[3:]).sort_values("read_order")
    same_q = weak[weak["q_kind"] == weak["q_kind"].iloc[0]]
    assert len(same_q) > 10 and same_q["f"].is_monotonic_decreasing
    # a class that names the population read (SOLARLIKE) explains nothing; an eclipsing binary explains a fade
    assert kinds.explained(["SOLARLIKE", "ECL", None, "", " solarlike", "S"]).tolist() == \
        [False, True, False, False, False, True]
    # the rising mirror reads the same way: past-threshold brightenings first, by kind, then strongest first
    rise = r["rise_order"].to_numpy()
    assert sorted(rise.tolist()) == list(range(2 * n))
    past = stars["rise_strength"].to_numpy() > 1
    assert rise[past].max() < rise[~past].min()
    dwarfs_past, giants_past = past & (np.arange(2 * n) < n), past & (np.arange(2 * n) >= n)
    assert rise[dwarfs_past].max() < rise[giants_past].min()                # dwarfs before the giants' 60s
    d = stars[dwarfs_past].assign(o=rise[dwarfs_past]).sort_values("o")
    assert d["rise_strength"].is_monotonic_decreasing
    c = kinds.counts(stars)
    assert c["FGK dwarf"]["5.0"]["fading"] == 3 and c["FGK dwarf"]["5.0"]["rising"] == 0


def test_own_test_drops_high_error_epochs_and_keeps_a_deep_dip_whole():
    rng = np.random.default_rng(12)
    t = np.sort(rng.uniform(0.0, 1000.0, 60))
    flux = 1e4 * (1 + rng.normal(0, 0.002, 60))
    err = np.full(60, 20.0)
    flux[30:33] *= 0.85                   # a 15% dimming over three epochs, with ordinary errors
    err[[10, 50]] = 70.0                  # two epochs with 3.5 times the median error
    sid, band = np.ones(60, np.int64), np.zeros(60, np.int64)
    assert np.flatnonzero(~drift.own_good(sid, band, err)).tolist() == [10, 50]
    two = err.copy()
    two[::3] = 70.0                       # a third of the epochs with large errors: two populations, all kept
    assert drift.own_good(sid, band, two).all()
    # normalise: DR3's marks and our own test are separate switches
    df = pd.DataFrame({"source_id": 1, "band": "G", "t": t, "flux": flux, "err": err, "flags": 0, "transit_id": 0,
                       "fov": 1, "ccd_row": 1, "n_obs": 9})
    df.loc[20, "flags"] = epoch.FLAG_VARI_REJECT
    lc = pa.Table.from_pandas(df, schema=epoch.SCHEMA, preserve_index=False)
    n = {(m, o): len(drift.normalise(lc, marks=m, own=o)) for m in (True, False) for o in (True, False)}
    assert n == {(True, True): 57, (True, False): 59, (False, True): 58, (False, False): 60}
    s = summary.star_summary(lc, marks=False)
    assert s["n_g"].iloc[0] == 58 and s["s_fade"].iloc[0] > 6          # the dip is still there, and found


def test_fallback_predictions_order_and_archive_query():
    from cosmos_search.slow import fallback
    from cosmos_search.targets import releases

    watch = pd.DataFrame({"source_id": [11, 12], "phot_g_mean_mag": [12.0, 9.0], "slope": [-0.02, -0.05],
                          "slope_z": [-6.0, -10.0], "t_first": [-100.0, -100.0], "t_last": [900.0, 900.0],
                          "fade_kind": ["fade", "drop"]})
    p = fallback.predict(watch)
    years = (fallback.DR4_END_BTJD - 900.0) / 365.25
    assert p["pred_change_since_dr3"].tolist() == pytest.approx([-0.02 * years, -0.05 * years])
    assert p["pred_slope_z"].iloc[0] == pytest.approx(-6.0 * (1968.5 / 1000.0) ** 1.5)
    assert "2.0% a year" in p["prediction"].iloc[0] and "not recovered" in p["prediction"].iloc[1]
    out = fallback.outcome([-0.02, -0.02, -0.02, -0.02, np.nan], [-0.015, -0.004, -0.001, 0.01, -0.02],
                           [0.001, 0.001, 0.001, 0.001, 0.001])
    assert out.tolist() == ["continued", "slowed", "stopped", "reversed", ""]
    known = pd.DataFrame({"source_id": [12, 20, None], "name": ["a", "b", "c"], "g_mag": [9.0, 15.5, 12.0]})
    abbe = pd.DataFrame({"source_id": [30, 31, 11], "phot_g_mean_mag": 14.0, "phot_g_abbe_value": [0.5, 0.2, 0.1],
                         "abbe_max": 0.6})
    lst = fallback.ordered(watch, known, abbe)
    assert lst["source_id"].tolist() == [12, 11, 20, 31, 30]            # brightest watch star first, no repeats
    assert lst["list"].tolist() == ["watch", "watch", "known", "abbe", "abbe"] and lst["order"].tolist() == [0, 1, 2, 3, 4]
    assert lst["phot_g_mean_mag"].iloc[2] == 15.5 and "g_mag" not in lst  # a known answer's G, in the list's column
    sample = pd.DataFrame({"source_id": np.arange(400), "phot_g_mean_mag": np.r_[np.full(200, 12.5), np.full(200, 15.5)],
                           "bp_rp": 1.0,
                           "phot_g_abbe_value": np.r_[np.linspace(0, 1, 200), np.linspace(0.5, 1, 200)]})
    cuts = fallback.abbe_cuts(sample, 0.1)
    assert cuts["abbe_max"].tolist() == pytest.approx([0.1, 0.55], abs=0.01)
    q = fallback.abbe_adql(cuts, source_id_range=(100, 200))
    assert "phot_g_abbe_value < 0.1" in q and "source_id BETWEEN 100 AND 200" in q and q.count("OR") == 1
    have = releases.draft_columns()["all_source_photometry"]
    for c in fallback.ABBE_COLUMNS.split(", ") + ["random_index_as"]:
        assert c in have, c


def _script(name):
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # so that worker processes can find the script's functions
    spec.loader.exec_module(mod)
    return mod


def test_checks_report_listed_stars_without_a_kept_light_curve(tmp_path):
    import pyarrow.parquet as pq

    sc = _script("slow_checks")
    rng = np.random.default_rng(5)
    kept, fetched = tmp_path / "kept", tmp_path / "datalink"
    kept.mkdir(), fetched.mkdir()
    pq.write_table(lightcurves(rng, ("noise",) * 3, sid0=1), kept / "part0.parquet")           # stars 1-3
    pq.write_table(lightcurves(rng, ("noise",) * 2, sid0=3), fetched / "part0.parquet")        # stars 3-4
    cand = pd.DataFrame({"source_id": [1, 2, 4, 9], "phot_g_mean_mag": [14.0, 18.5, 19.4, 19.8],
                         "strength": [3.0, 2.0, 5.0, 1.5], "by": "trend"})
    g = sc.g_epochs([str(kept)], cand["source_id"])
    assert set(g["source_id"]) == {1, 2}
    none = sc.without_lightcurve(cand, g)
    assert none["source_id"].tolist() == [4, 9] and none.columns.tolist() == ["source_id", "phot_g_mean_mag",
                                                                               "strength", "by"]
    both = sc.g_epochs([str(kept), str(fetched)], cand["source_id"])
    assert set(both["source_id"]) == {1, 2, 4} and len(both) == len(g) + (both["source_id"] == 4).sum()
    assert sc.without_lightcurve(cand, both)["source_id"].tolist() == [9]
    assert len(sc.without_lightcurve(cand, both.iloc[0:0])) == 4


def test_pass_flag_and_cuts_end_to_end(tmp_path):
    import json

    import pyarrow.parquet as pq

    ss = _script("slow_search")
    rng = np.random.default_rng(13)
    flux = 10 ** ((25.6874 - 14.2) / 2.5)
    lcdir = tmp_path / "lc"
    lcdir.mkdir()
    planted = {}
    for k in range(2):
        shapes_ = ("noise",) * 120 + ("fade", "dip", "rise", "short")
        sid0 = 1 + k * 1000
        # in the second file the star with the fade and one steady star have 30% more BP and RP flux than G predicts
        pq.write_table(lightcurves(rng, shapes_, flux=flux, sid0=sid0, extra={5: 1.3, 120: 1.3} if k else None),
                       lcdir / f"part{k}.parquet")
        planted.update({sid0 + 120: "fade", sid0 + 121: "dip", sid0 + 122: "rise"})
    run = tmp_path / "run"
    assert ss.main(["pass", "--out", str(run), "--lightcurves", str(lcdir), "--rule", str(rule_v3.RULE_DIR),
                    "--workers", "1"]) == 0
    done = [json.loads(p.read_text()) for p in sorted((run / "done").glob("*.json"))]
    assert [d["stars"] for d in done] == [124, 124] and all(d["with_scores"] == 123 for d in done)
    summ = pd.read_parquet(run / "summary" / "part0.parquet")
    assert len(summ) == 124 and summ["ref"].all() and 0 < summ["full"].sum() < 60
    kept = pq.read_table(run / "lightcurves" / "part0.parquet")
    assert {121, 122} <= set(np.asarray(kept["source_id"]).tolist()) and 123 not in set(np.asarray(kept["source_id"]).tolist())
    assert ss.main(["pass", "--out", str(run), "--lightcurves", str(lcdir), "--rule", str(rule_v3.RULE_DIR),
                    "--workers", "1"]) == 0                              # a second run has nothing left to do
    lists = tmp_path / "lists"
    assert ss.main(["flag", "--run", str(run), "--out", str(lists)]) == 0
    fading, rising = pd.read_parquet(lists / "fading.parquet"), pd.read_parquet(lists / "rising.parquet")
    fades = {i for i, s_ in planted.items() if s_ in ("fade", "dip")}
    assert fades <= set(fading["id"]) and len(fading) <= len(fades) + 2
    assert {i for i, s_ in planted.items() if s_ == "rise"} <= set(rising["id"])
    s = json.loads((lists / "summary.json").read_text())
    assert s["stars"] == 248 and s["by_magnitude"]["G<19"]["scored"] == 246
    assert abs(s["trend_offset_by_G"]["14-15"]["median_trend_z_against_neighbours"]) < 0.05
    by_excess = s["trend_offset_by_flux_excess"]
    assert by_excess["-0.006 to 0.006"]["stars"] == 244 and by_excess["0.2 to 0.5"] == {
        "stars": 2, "median_trend_z": pytest.approx(by_excess["0.2 to 0.5"]["median_trend_z"]),
        "median_trend_z_against_neighbours": pytest.approx(by_excess["0.2 to 0.5"]["median_trend_z_against_neighbours"]),
        "fading": 1, "rising": 0}
    assert fading.set_index("id")["flux_excess"].loc[1121] == pytest.approx(0.3, abs=0.01)
    assert abs(fading.set_index("id")["flux_excess"].loc[121]) < 0.006
    # the cuts step from a file of catalogue rows: kinds and reading order
    ids = pd.read_parquet(lists / "flags.parquet")["id"].to_numpy()
    gaia = pd.DataFrame({"source_id": ids, "parallax": 5.0, "parallax_error": 0.02, "pmra": 10.0, "pmra_error": 0.02,
                         "pmdec": -5.0, "pmdec_error": 0.02, "pmra_pmdec_corr": 0.0, "parallax_pmra_corr": 0.0,
                         "parallax_pmdec_corr": 0.0, "phot_g_mean_mag": 14.2, "bp_rp": 0.9,
                         "phot_bp_n_obs": 40, "phot_rp_n_obs": 40, "phot_bp_n_blended_transits": 0,
                         "phot_rp_n_blended_transits": 0, "best_class_name": None})
    gaia.loc[gaia["source_id"] == 121, "best_class_name"] = "RS"
    gaia.to_parquet(tmp_path / "gaia.parquet", index=False)
    gaia.iloc[1:].to_parquet(tmp_path / "short.parquet", index=False)
    with pytest.raises(SystemExit, match="no row for 1 of"):
        ss.main(["cuts", "--run", str(lists), "--gaia", str(tmp_path / "short.parquet")])
    assert ss.main(["cuts", "--run", str(lists), "--gaia", str(tmp_path / "gaia.parquet")]) == 0
    fading = pd.read_parquet(lists / "fading.parquet")
    assert not fading["still"].any()
    # the star with a flux excess is a kind of its own, read after the dwarfs; of those the classified one is last
    assert fading.set_index("id")["kind"].loc[1121] == "flux excess"
    assert (fading.loc[fading["id"] != 1121, "kind"] == "FGK dwarf").all()
    assert fading["read_order"].is_monotonic_increasing and fading["id"].tolist()[-2:] == [121, 1121]
    assert {"q_kind", "n_fade_kind", "n_rise_kind", "band_verdict", "vari_class"} <= set(fading.columns)
    c = json.loads((lists / "cuts_summary.json").read_text())
    assert c["fading_by_kind"]["FGK dwarf"]["listed"] == len(fading) - 1
    assert c["fading_by_kind"]["flux excess"]["listed"] == 1
    assert c["above_strength_by_kind"]["FGK dwarf"]["1.0"]["fading"] >= len(fades) - 1
    assert c["above_strength_by_kind"]["flux excess"]["1.0"]["fading"] == 1


def test_magnitudes_use_the_zero_points_of_the_release_the_epochs_come_from():
    import pandas as pd

    from cosmos_search.slow import summary

    assert summary.zero_points(898.0) is summary.ZERO_POINTS and summary.zero_points(np.nan) is summary.ZERO_POINTS
    assert summary.zero_points(1869.3) is summary.ZERO_POINTS_DR4
    # Boyajian's star's first DR4 transit: fluxes and the magnitudes DR4 publishes with them
    med = pd.DataFrame({0: [346329.75], 1: [199822.22], 2: [247264.89]}, index=[2081900940499099136])
    m = summary.magnitudes(med, summary.zero_points(1857.7))
    assert abs(m["g_mag"].iloc[0] - 11.774991) < 2e-4
    assert abs(m["bp_rp"].iloc[0] - (12.079729 - 11.291751)) < 2e-4


def test_fallback_clean_keeps_single_unclassified_stars_with_enough_ccd_epochs():
    """DR4's phot_g_n_cal counts CCD observations and its Abbe values are per CCD (release day 2026-12-03): the
    lowest go to few-transit stars, close pairs and periodic variables, so `clean` drops those."""
    from cosmos_search.slow import fallback

    big = 5523079113735745920
    abbe = pd.DataFrame({"source_id": np.array([big + k for k in range(8)], dtype=np.int64),
                         "phot_g_mean_mag": 14.0, "bp_rp": [1.0, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0],
                         "phot_g_n_cal": [500, 40, 500, 500, 500, 500, 500, 500], "phot_g_abbe_value": 0.05})
    annot = pd.DataFrame({"source_id": abbe["source_id"],
                          "phot_variable_best_class": ["", "", "", "LPV", "SOLARLIKE", "", "", None],
                          "ruwe": [1.0, 1.0, 1.0, 1.0, 1.1, 2.0, 1.0, 1.0],
                          "ipd_frac_multi_peak": [0, 0, 0, 0, 1, 0, 30, 0],
                          "duplicated_source": [False, False, False, False, False, False, False, True],
                          "parallax": 1.0, "parallax_over_error": 20.0})
    kept = fallback.clean(abbe, annot)
    assert kept["source_id"].tolist() == [big, big + 4]       # few epochs, no colour, LPV, RUWE, blend, duplicate out
    assert kept["source_id"].dtype == np.int64
    assert "phot_g_n_cal >= 260" in fallback.abbe_adql(fallback.abbe_cuts(abbe.assign(gbin=0), 0.5))
    assert "TAP_UPLOAD.ids" in fallback.annotate_adql() and "all_source_flags" in fallback.annotate_adql()


def test_events_let_a_machine_count_the_shared_date_test_like_one_table(tmp_path):
    """A pass split over machines: the stars another machine holds in a pixel at the edge of a file count in the
    shared-date test exactly as if every star were in one table."""
    ss = _script("slow_search")
    rng = np.random.default_rng(3)
    n = 400
    pix = np.repeat([0, 1, 2, 3], [200, 100, 50, 50])
    sid = pix.astype(np.int64) * 2 ** 47 + 1 + np.arange(n)
    t = pd.DataFrame({"source_id": sid, "sigma_visit": 0.002, "s_fade": rng.normal(0, 3, n),
                      "s_rise": rng.normal(0, 3, n), "dim_t0": rng.uniform(0, 1000, n),
                      "rise_t0": rng.uniform(0, 1000, n)})
    crowd = [140, 145, *range(152, 200, 6)]   # ten stars of pixel 0 step down on one date: two on machine A
    t.loc[crowd, "s_fade"], t.loc[crowd, "dim_t0"] = 10.0, 523.0
    t.loc[320, "s_fade"], t.loc[320, "dim_t0"] = 10.0, 523.0     # inside file 3's own sky, pixel 2
    files = {"f1": t.iloc[:150], "f2": t.iloc[150:280], "f3": t.iloc[280:]}   # A: f1 and f3, B: f2
    for k, d in files.items():
        d.to_parquet(tmp_path / f"{k}.parquet", index=False)
    e3 = ss.edge_events(tmp_path / "f3.parquet")
    assert set(drift.sky_pixel(e3["source_id"], 6)) <= {1, 3}       # pixel 2 is file 3's alone
    assert 320 + 1 + 2 * 2 ** 47 not in set(e3["source_id"])
    ev = pd.concat([ss.edge_events(tmp_path / f"{k}.parquet") for k in files], ignore_index=True)
    whole = rule_v3.shared(t)
    a = pd.concat([files["f1"], files["f3"]], ignore_index=True)
    on_a = ss.shared_with(a, ev)                                     # A's own rows in ev are left out
    pd.testing.assert_frame_equal(on_a, whole.iloc[np.r_[0:150, 280:400]].reset_index(drop=True))
    assert on_a["shared_fade"].iloc[[140, 145]].all()
    assert not rule_v3.shared(a)["shared_fade"].iloc[[140, 145]].any()   # without B's stars, A cannot tell
    b = files["f2"].reset_index(drop=True)
    pd.testing.assert_frame_equal(ss.shared_with(b, ev), whole.iloc[150:280].reset_index(drop=True))


def test_a_split_pass_flagged_with_events_and_combined_gives_the_lists_of_one_run(tmp_path):
    import json

    import pyarrow.parquet as pq

    ss = _script("slow_search")
    rng = np.random.default_rng(13)
    flux = 10 ** ((25.6874 - 14.2) / 2.5)
    lcdir = tmp_path / "lc"
    lcdir.mkdir()
    for k in range(2):
        pq.write_table(lightcurves(rng, ("noise",) * 120 + ("fade", "dip", "rise", "short"), flux=flux,
                                   sid0=1 + k * 1000), lcdir / f"part{k}.parquet")
        (tmp_path / f"lc{k}").mkdir()
        (tmp_path / f"lc{k}" / f"part{k}.parquet").symlink_to(lcdir / f"part{k}.parquet")
    rule = str(rule_v3.RULE_DIR)
    for name, src in (("run", lcdir), ("run0", tmp_path / "lc0"), ("run1", tmp_path / "lc1")):
        assert ss.main(["pass", "--out", str(tmp_path / name), "--lightcurves", str(src), "--rule", rule,
                        "--workers", "1"]) == 0
    assert ss.main(["flag", "--run", str(tmp_path / "run"), "--out", str(tmp_path / "L")]) == 0
    for k in range(2):
        assert ss.main(["events", "--run", str(tmp_path / f"run{k}"), "--out", str(tmp_path / "EV")]) == 0
    assert sorted(p.name for p in (tmp_path / "EV").iterdir()) == ["events-run0-000.parquet",
                                                                   "events-run1-000.parquet"]
    for k in range(2):
        assert ss.main(["flag", "--run", str(tmp_path / f"run{k}"), "--events", str(tmp_path / "EV"),
                        "--out", str(tmp_path / f"L{k}")]) == 0
    assert ss.main(["combine", "--runs", str(tmp_path / "L0"), str(tmp_path / "L1"),
                    "--out", str(tmp_path / "LC")]) == 0
    one, two = tmp_path / "L", tmp_path / "LC"
    for name in ("fading", "early", "rising"):
        assert set(pd.read_parquet(one / f"{name}.parquet")["id"]) == set(pd.read_parquet(two / f"{name}.parquet")["id"])
    f1 = pd.read_parquet(one / "flags.parquet").set_index("id")
    f2 = pd.read_parquet(two / "flags.parquet").set_index("id").loc[f1.index]
    assert (f1["shared_fade"] == f2["shared_fade"]).all() and (f1["shared_rise"] == f2["shared_rise"]).all()
    s1, s2 = (json.loads((d / "summary.json").read_text()) for d in (one, two))
    assert (s1["stars"], s1["with_scores"]) == (s2["stars"], s2["with_scores"]) == (248, 246)
    for grp, g in s1["by_magnitude"].items():
        for key in ("scored", "fading", "early", "rising", "fade_set_aside_shared_date"):
            assert s2["by_magnitude"][grp][key] == g[key]
    assert s2["trend_offset_by_G"]["14-15"]["stars"] == s1["trend_offset_by_G"]["14-15"]["stars"]
    ref = pd.read_parquet(two / "reference.parquet")
    assert not ref.duplicated(ss.REF_KEYS).any() and len(ref) <= len(pd.read_parquet(tmp_path / "L0" / "reference.parquet")) + len(pd.read_parquet(tmp_path / "L1" / "reference.parquet"))
    assert ss.main(["combine", "--runs", str(tmp_path / "L0"), str(tmp_path / "L0"), "--out", str(tmp_path / "X")]) == 1


def test_a_split_run_reranked_and_combined_reads_in_the_order_of_one_run(tmp_path):
    """cuts on each machine, rerank with every machine's rank inputs, keep the first stars, combine: the same
    q_kind for every star and the same reading order as cuts over one run."""
    import json
    import shutil

    import pyarrow.parquet as pq

    ss = _script("slow_search")
    rng = np.random.default_rng(29)
    flux = 10 ** ((25.6874 - 14.2) / 2.5)
    lcdir = tmp_path / "lc"
    lcdir.mkdir()
    shapes_ = ("noise",) * 60 + ("fade", "dip", "rise", "fade", "noise", "rise", "dip")
    for k in range(2):
        pq.write_table(lightcurves(rng, shapes_, flux=flux, sid0=1 + k * 1000), lcdir / f"part{k}.parquet")
        (tmp_path / f"lc{k}").mkdir()
        (tmp_path / f"lc{k}" / f"part{k}.parquet").symlink_to(lcdir / f"part{k}.parquet")
    rule = str(rule_v3.RULE_DIR)
    for name, src in (("run", lcdir), ("run0", tmp_path / "lc0"), ("run1", tmp_path / "lc1")):
        assert ss.main(["pass", "--out", str(tmp_path / name), "--lightcurves", str(src), "--rule", rule,
                        "--workers", "1"]) == 0
    for k in range(2):
        assert ss.main(["events", "--run", str(tmp_path / f"run{k}"), "--out", str(tmp_path / "EV")]) == 0
    assert ss.main(["flag", "--run", str(tmp_path / "run"), "--out", str(tmp_path / "L")]) == 0
    for k in range(2):
        assert ss.main(["flag", "--run", str(tmp_path / f"run{k}"), "--events", str(tmp_path / "EV"),
                        "--out", str(tmp_path / f"L{k}")]) == 0
    ids = pd.read_parquet(tmp_path / "L" / "flags.parquet")["id"].to_numpy()
    # kinds that differ across the two machines, so that each machine alone would rank its stars differently
    gaia = pd.DataFrame({"source_id": ids, "parallax": 5.0, "parallax_error": 0.02, "pmra": 10.0,
                         "pmra_error": 0.02, "pmdec": -5.0, "pmdec_error": 0.02, "pmra_pmdec_corr": 0.0,
                         "parallax_pmra_corr": 0.0, "parallax_pmdec_corr": 0.0,
                         "phot_g_mean_mag": 14.2 + 0.01 * np.arange(len(ids)), "bp_rp": 0.9, "phot_bp_n_obs": 40,
                         "phot_rp_n_obs": 40, "phot_bp_n_blended_transits": 0, "phot_rp_n_blended_transits": 0,
                         "best_class_name": None})
    gaia.loc[gaia.index % 3 == 0, "bp_rp"] = 2.6
    gaia.to_parquet(tmp_path / "gaia.parquet", index=False)
    ranks = tmp_path / "RANKS"
    ranks.mkdir()
    for d in ("L", "L0", "L1"):
        assert ss.main(["cuts", "--run", str(tmp_path / d), "--gaia", str(tmp_path / "gaia.parquet")]) == 0
        if d != "L":
            shutil.copy(tmp_path / d / "rank_input.parquet", ranks / f"rank-{d}.parquet")
    (tmp_path / "R1").mkdir()
    shutil.copy(ranks / "rank-L1.parquet", tmp_path / "R1")
    assert ss.main(["rerank", "--run", str(tmp_path / "L0"), "--inputs", str(tmp_path / "R1")]) == 1   # L0 is missing
    local = pd.concat([pd.read_parquet(tmp_path / f"L{k}" / "cuts.parquet") for k in range(2)]).set_index("id")
    for k in range(2):
        assert ss.main(["rerank", "--run", str(tmp_path / f"L{k}"), "--inputs", str(ranks),
                        "--out", str(tmp_path / f"K{k}"), "--keep", "5"]) == 0
    assert ss.main(["combine", "--runs", str(tmp_path / "K0"), str(tmp_path / "K1"), "--out", str(tmp_path / "LC")]) == 0
    one = pd.read_parquet(tmp_path / "L" / "fading.parquet")
    two = pd.read_parquet(tmp_path / "LC" / "fading.parquet")
    assert len(two) == min(5, len(one)) and two["id"].tolist() == one["id"].tolist()[:len(two)]
    assert (two["read_order"].to_numpy() == one["read_order"].to_numpy()[:len(two)]).all()
    full = pd.concat([pd.read_parquet(tmp_path / f"L{k}" / "cuts.parquet") for k in range(2)]).set_index("id")
    c1 = pd.read_parquet(tmp_path / "L" / "cuts.parquet").set_index("id")
    assert set(full.index) == set(c1.index) and len(one) > 5
    assert (local["q_kind"].loc[c1.index] != c1["q_kind"]).any()   # each machine alone counts differently
    for c in ("q_kind", "n_fade_kind", "n_rise_kind", "read_order", "rise_order"):
        assert (full[c].loc[c1.index].to_numpy() == c1[c].to_numpy()).all(), c
    rise1, rise2 = pd.read_parquet(tmp_path / "L" / "rising.parquet"), pd.read_parquet(tmp_path / "LC" / "rising.parquet")
    assert rise2["id"].tolist() == rise1["id"].tolist()[:len(rise2)] and len(rise2) == min(5, len(rise1))
    s1 = json.loads((tmp_path / "L" / "cuts_summary.json").read_text())
    s2 = json.loads((tmp_path / "LC" / "cuts_summary.json").read_text())
    assert s2["looked_up"] == s1["looked_up"] and s2["above_strength_by_kind"] == s1["above_strength_by_kind"]
    assert {k: v["q_kind_below_0.5"] for k, v in s2["fading_by_kind"].items()} == {
        k: v["q_kind_below_0.5"] for k, v in s1["fading_by_kind"].items()}
    flags = pd.read_parquet(tmp_path / "LC" / "flags.parquet")
    assert set(flags["id"]) == set(two["id"]) | set(rise2["id"]) | set(pd.read_parquet(tmp_path / "LC" / "early.parquet")["id"])
    # flag already leaves set-aside episodes out of the strength, so restrength changes nothing on today's runs
    assert ss.main(["restrength", "--run", str(tmp_path / "LC"), "--rule", rule]) == 0
    again = pd.read_parquet(tmp_path / "LC" / "fading.parquet")
    assert again["id"].tolist() == two["id"].tolist() and np.allclose(again["strength"], two["strength"])

    # close pairs on lists ranked before cuts gave that kind: read after the single stars, in the same places
    listed = set(again["id"]) | set(rise2["id"]) | set(pd.read_parquet(tmp_path / "LC" / "early.parquet")["id"])
    first = again["id"].iloc[0]
    ipd = pd.DataFrame({"source_id": sorted(listed), "ipd_frac_multi_peak": 0.0})
    pd.concat([ipd, pd.DataFrame({"source_id": [1], "ipd_frac_multi_peak": [0.0]})]).iloc[1:].to_parquet(
        tmp_path / "short.parquet", index=False)
    assert ss.main(["pairs", "--run", str(tmp_path / "LC"), "--gaia", str(tmp_path / "short.parquet")]) == 1
    ipd.loc[ipd["source_id"] == first, "ipd_frac_multi_peak"] = 30.0
    ipd.to_parquet(tmp_path / "ipd.parquet", index=False)
    assert ss.main(["pairs", "--run", str(tmp_path / "LC"), "--gaia", str(tmp_path / "ipd.parquet")]) == 0
    paired = pd.read_parquet(tmp_path / "LC" / "fading.parquet")
    assert paired["id"].tolist() == [*again["id"].iloc[1:], first]
    assert paired["read_order"].tolist() == again["read_order"].tolist()
    assert paired.set_index("id").loc[first, "kind"] == "close pair"
    assert pd.read_parquet(tmp_path / "LC" / "cuts.parquet").set_index("id").loc[first, "kind"] == "close pair"


def test_an_episode_the_shared_date_test_set_aside_gives_no_strength():
    st = pd.DataFrame({"gbin": [3, 3], "s_fade": [50.0, 50.0], "slope_z": [-1.0, -1.0], "s_rep": [np.nan, np.nan]})
    f, by = search.strengths(st, np.array([False, True]))
    assert f[0] > 5 and by[0] == "episode"
    assert f[1] < 1 and by[1] == "trend"
