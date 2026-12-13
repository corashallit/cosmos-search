"""ZTF g and r of Gaia DR4 395460423754833792, as served and relative to comparison stars on the same CCD quadrant.

Inputs: two IRSA ZTF light-curve downloads (catflags kept as served):
  ztf_target.csv  POS=CIRCLE 1.846752 51.646321 0.000556 (2 arcsec)
  ztf_field.csv   POS=CIRCLE 1.846752 51.646321 0.04, BANDNAME=g,r, MAG=15.5 18.5
from https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves (FORMAT=csv).
Run: python3 build_ztf395.py <dir with the two downloads>
"""
import sys
import numpy as np
import pandas as pd

OUT = "/home/user/cosmos-search/blog-data"
SID = 395460423754833792
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/user/blog/z395"
MIN_COMP = 5
GAIA_OVERLAP = (2018.15, 2020.06)   # ZTF's first season to Gaia DR4's last transit

tgt = pd.read_csv(f"{SRC}/ztf_raw.csv")
fld = pd.read_csv(f"{SRC}/ztf_field.csv")
tgt = tgt[(tgt.catflags == 0) & tgt.filtercode.isin(["zg", "zr"])].copy()
fld = fld[fld.catflags == 0].copy()
for d in (tgt, fld):
    d["year"] = 2000 + (d.mjd - 51544.5) / 365.25

raw = tgt.assign(filter=tgt.filtercode.str[1])[["expid", "mjd", "year", "filter", "mag", "magerr", "field", "ccdid",
                                                 "qid", "oid"]].rename(columns={"magerr": "mag_err"})
raw.sort_values(["filter", "mjd"]).to_csv(f"{OUT}/ztf_{SID}_raw.csv", index=False)

parts = []
for oid, t in tgt.groupby("oid"):
    f, field, ccd, q = t.filtercode.iloc[0], t.field.iloc[0], t.ccdid.iloc[0], t.qid.iloc[0]
    quad = fld[(fld.filtercode == f) & (fld.field == field) & (fld.ccdid == ccd) & (fld.qid == q)]
    quad = pd.concat([quad[quad.oid != oid], t[quad.columns.intersection(t.columns)]])
    s = quad.groupby("oid").agg(n=("mag", "size"), med=("mag", "median"))
    comp = s[(s.index != oid) & (s.n >= 0.7 * s.loc[oid, "n"]) & ((s.med - s.loc[oid, "med"]).abs() < 1.0)].index
    quad = quad[quad.oid.isin(list(comp) + [oid])].copy()
    quad["dm"] = quad.mag - quad.groupby("oid").mag.transform("median")
    piv = quad.pivot_table(index="expid", columns="oid", values="dm")
    scatter = piv[list(comp)].apply(lambda v: 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))))
    comp = list(scatter[scatter < 1.5 * scatter.median()].index)      # drop the noisiest (likely variable) ones
    if len(comp) < MIN_COMP + 1:
        continue
    check = scatter[comp].sort_values().index[len(comp) // 2]        # a typical comparison star, as a control
    others = [c for c in comp if c != check]
    zp = piv[comp].median(axis=1)
    r = pd.DataFrame({"dmag_target": piv[oid] - zp,
                      "dmag_check_star": piv[check] - piv[others].median(axis=1),
                      "n_comparison_stars": piv[comp].notna().sum(axis=1)}).dropna(subset=["dmag_target"])
    r = r[r.n_comparison_stars >= MIN_COMP]
    meta = t.set_index("expid")[["year", "field"]]
    r = r.join(meta).assign(filter=f[1], oid=oid)
    print(f, oid, "field", field, "comparison stars", len(comp), "points", len(r))
    parts.append(r.reset_index())

dif = pd.concat(parts, ignore_index=True)
dif["rel_flux_target"] = 10 ** (-0.4 * dif.dmag_target)

# Scale to Gaia: ZTF's median over the months it shares with Gaia DR4, set equal to Gaia G's median (rel_flux) then.
lc = pd.read_csv(f"{OUT}/lightcurves_dr4.csv")
g = lc[(lc.source_id == SID) & (lc.band == "G") & lc.year.between(*GAIA_OVERLAP)]
gaia_med = g.rel_flux.median()
dif["rel_flux_gaia_scale"] = np.nan
for f, x in dif.groupby("filter"):
    ov = x.year.between(*GAIA_OVERLAP)
    dif.loc[x.index, "rel_flux_gaia_scale"] = x.rel_flux_target / x.rel_flux_target[ov].median() * gaia_med
print("Gaia G median rel_flux over the overlap", round(gaia_med, 4))

cols = ["expid", "year", "filter", "field", "oid", "dmag_target", "dmag_check_star", "n_comparison_stars",
        "rel_flux_target", "rel_flux_gaia_scale"]
dif = dif[cols].sort_values(["filter", "year"])
dif.to_csv(f"{OUT}/ztf_{SID}_differential.csv", index=False, float_format="%.6f")

# Summary: half-year medians, ZTF beside Gaia
dif["half_year"] = np.floor(dif.year * 2) / 2
z = dif.pivot_table(index="half_year", columns="filter", values="dmag_target", aggfunc="median")
c = dif.pivot_table(index="half_year", columns="filter", values="dmag_check_star", aggfunc="median")
gg = lc[(lc.source_id == SID) & (lc.band == "G")].assign(half_year=lambda x: np.floor(x.year * 2) / 2)
summ = (pd.concat([z.add_prefix("ztf_"), c.add_prefix("check_")], axis=1) * 1000).round(0)
print("half-year medians, mmag (positive = fainter), beside Gaia G rel_flux")
print(summ.join(gg.groupby("half_year").rel_flux.median().round(3).rename("gaia_G"), how="outer").to_string())
