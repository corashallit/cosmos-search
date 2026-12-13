import json, numpy as np, pandas as pd, pyarrow.dataset as ds, glob
OUT = "/home/user/cosmos-search/blog-data"
R = "/mnt/project-files/release-day/dr4-2026-12-02"
ZP = {"G": 25.6237, "BP": 25.3313, "RP": 24.7747}

stars = [
 (2081900940499099136, "Boyajian's star (KIC 8462852)", "known answer", True, "Known dusty dipper used as a check; DR4 dips -1.4 % (2017-06) and -1.7 % (2018-03), BP about twice as deep as RP"),
 (475267474518966528, "Star 475: steady fade, now recovering", "highlight", True, "Early-F star (7,330 K) reddened by dust; steady 1.58 %/yr fade over Gaia's span; dust-like infrared ratio; ZTF shows recovery since early 2020"),
 (2187270236465786112, "-20 % dip 2015-2019, recovered", "highlight", True, "Dust or a cooler (spotted) surface, undecided; W1 fell 0.18 of the G drop"),
 (548136615515059456, "-25 % dip, then +45 % in ZTF g", "highlight", True, "Likely an active (RS CVn-type) binary; dust fits the flat infrared better"),
 (5847248264412229760, "-20 % step and slide, still faint", "highlight", True, "Young star with a companion (DR3 young-star class, RUWE 1.92)"),
 (2088657787353103872, "-29 % fade 2017.7-2020", "spotted star", True, "Spotted, magnetically active surface: W1/G 0.36 vs 0.34 predicted; from the early per-star checks, not the blind review"),
 (395460423754833792, "26 % fade 2016-2019, ZTF saw it too", "unexplained", True, "Real dimming: ZTF, observing at the same time, saw the 2018 part of the fade (g 0.13 mag, r 0.12 mag; Gaia G 0.16 mag) and about half of that come back in 2020-21. Cause unknown. An early survey check had called it unseen because it compared ZTF with a step-shaped model of the fade"),
 (5967468449154291840, "Dips to -90 %, G deeper than BP and RP", "artefact", True, "Likely a processing artefact: G dims more than both BP and RP, which a real dimming cannot do"),
 (5523271700067655936, "20 % drop in 2017, still faint", "other standout", False, "Spotted active star; VSX RS CVn"),
 (5595157804654185472, "17 % slow drop 2015-2020", "other standout", False, "Reviewers: unexplained; VSX RS CVn (from Gaia DR3)"),
 (1982906587191490688, "8 % drop in 2017, flat after", "other standout", False, "Infrared dims about as much as visible (grey-like); needs a better infrared measurement"),
 (6054099279547063040, "25 % decline 2015-2018", "other standout", False, "Too faint for infrared; undecided"),
 (6071118688747339904, "25 % step down in late 2016", "other standout", False, "No other survey data"),
 (5697056075555061120, "Hot star, 10 % fall 2014-2015", "other standout", False, "Likely a Be star settling"),
 (1981089266289531264, "56 % dip in 2016", "other standout", False, "VSX: spotted star rotating every 0.55 d (ZTF)"),
]
ids = [s[0] for s in stars]

# light curves
k2 = sorted(glob.glob(f"{R}/bulk/K2/*/lightcurves/*.parquet"))
lc = ds.dataset(k2).to_table(filter=ds.field("source_id").isin(ids)).to_pandas()
lc = pd.concat([lc, pd.read_parquet(f"{R}/boyajian_dr4.parquet")], ignore_index=True)
lc["band"] = lc["band"].astype(str)
lc = lc[(lc.flux > 0) & np.isfinite(lc.flux)].copy()
lc["year"] = 2000 + (lc.t + 2457000 - 2451545.0) / 365.25
lc["mag"] = -2.5 * np.log10(lc.flux) + lc.band.map(ZP)
lc["mag_err"] = 1.0857362 * lc.err / lc.flux
lc["rel_flux"] = lc.flux / lc.groupby(["source_id", "band"]).flux.transform("median")
lc["rel_flux_err"] = lc.err / lc.groupby(["source_id", "band"]).flux.transform("median")
lc = lc.rename(columns={"t": "btjd", "err": "flux_err"})
lc["band"] = pd.Categorical(lc.band, ["G", "BP", "RP"])
lc = lc.sort_values(["source_id", "band", "btjd"])
cols = ["source_id", "band", "btjd", "year", "flux", "flux_err", "mag", "mag_err", "rel_flux", "rel_flux_err", "flags", "transit_id", "fov", "n_obs"]
lc = lc[cols]
lc.to_csv(f"{OUT}/lightcurves_dr4.csv", index=False, float_format="%.6f")
print(lc.groupby(["source_id", "band"], observed=True).size().unstack())
print("btjd range", lc.btjd.min(), lc.btjd.max(), "years", lc.year.min(), lc.year.max())

# ZTF for star 475
raw = pd.read_csv("ztf475_raw.csv")
raw = raw[raw.catflags == 0].copy()
raw["year"] = 2000 + (raw.mjd - 51544.5) / 365.25
raw[["expid", "mjd", "year", "mag", "magerr", "field", "ccdid", "qid"]].rename(columns={"magerr": "mag_err"}).to_csv(f"{OUT}/ztf_g_475267474518966528_raw.csv", index=False)
dif = pd.read_csv(f"{R}/star-475267474518966528/checks/target_differential.csv")
dif = dif.rename(columns={"target": "dmag_target", "near_twin": "dmag_target_vs_nearest_twin", "check_star": "dmag_check_star", "ncomp": "n_comparison_stars"})
dif["rel_flux_target"] = 10 ** (-0.4 * dif.dmag_target)
dif.to_csv(f"{OUT}/ztf_g_475267474518966528_differential.csv", index=False, float_format="%.6f")
print("ztf raw good", len(raw), "differential", len(dif))

# standout table
st = pd.read_csv("standouts_raw.csv")
meta = pd.DataFrame(stars, columns=["source_id", "label", "role", "named_in_post", "reading"])
st = meta.merge(st, on="source_id", how="left")
st["distance_pc"] = 1000 / st.parallax
lr, br = np.radians(st.l), np.radians(st.b)
st["x_pc"] = st.distance_pc * np.cos(br) * np.cos(lr)
st["y_pc"] = st.distance_pc * np.cos(br) * np.sin(lr)
st["z_pc"] = st.distance_pc * np.sin(br)
st["n_dr4_epochs_G"] = st.source_id.map(lc[lc.band == "G"].groupby("source_id").size())
st.to_csv(f"{OUT}/standouts.csv", index=False, float_format="%.6f")
print(st[["source_id", "role", "distance_pc", "phot_g_mean_mag"]])
st.to_pickle("standouts.pkl")
