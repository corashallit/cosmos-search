"""Gaia DR4 RVS epoch spectra of 6840450861648293504 (TYC 5808-328-1, the star of the viral 865 nm claim).

Inputs:
  gold.parquet  ESA's RVS epoch-spectrum Golden Sample file holding the star:
                https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/RvsEpochSpectrumGoldenSample/data/region=B313/
                sector_001/RvsEpochSpectrumGoldenSample_B313_001_005.parquet (MD5 1aefef876de5261a11628e08a0c96023,
                as in that folder's _MD5SUM.txt)
  tdesc.csv     ESA TAP: SELECT * FROM gaiadr4.rvs_transit_description WHERE source_id = 6840450861648293504
Run: python3 build_rvs684.py <gold.parquet> <tdesc.csv>
"""
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = "/home/user/cosmos-search/blog-data"
SID = 6840450861648293504
SPIKES = {61549020668122675: "spike 1 (2016-11-14)", 64137114522928796: "spike 2 (2016-12-31)"}
LAM = 846.0 + 0.025 * np.arange(961)            # nm, DR4 rvs_epoch_spectrum grid
BJD0 = 2455197.5                                 # obs_time_rv = barycentric JD (TCB) - 2455197.5

gold = sys.argv[1] if len(sys.argv) > 1 else "/home/user/blog/rvsgold/gold.parquet"
tdesc = sys.argv[2] if len(sys.argv) > 2 else "/home/user/blog/s684/tdesc.csv"
d = pq.read_table(gold, filters=[("source_id", "=", SID)]).to_pandas()
d = d.sort_values("obs_time_rv").reset_index(drop=True)
bjd = d.obs_time_rv + BJD0
d["year"] = 2000 + (bjd - 2451545.0) / 365.25
d["date_utc"] = pd.to_datetime(bjd - 2440587.5, unit="D").dt.strftime("%Y-%m-%d %H:%M")  # TCB vs UTC: ~1 min

F = np.vstack(d.flux.values).astype(float)
E = np.vstack(d.flux_error.values).astype(float)
med = np.nanmedian(F, axis=0)
Z = (F - med) / E

# CCDs combined in each bin: combined_ccds, except where `index` lists fewer
N = np.repeat(d.combined_ccds.to_numpy()[:, None], 961, axis=1)
for i, (idx, cc) in enumerate(zip(d["index"], d.combined_ccd_in_index)):
    if idx is not None and len(idx):
        N[i, np.asarray(idx, int)] = np.asarray(cc, int)

j = np.nanargmax(Z, axis=1)
d["peak_wavelength_nm"] = LAM[j]
d["peak_sigma"] = Z[np.arange(len(d)), j]
d["peak_excess"] = F[np.arange(len(d)), j] - med[j]
d["rank_of_peak"] = d.peak_sigma.rank(ascending=False).astype(int)
k865 = int(np.argmin(np.abs(LAM - 865.575)))
d["sigma_at_865_575nm"] = Z[:, k865]
d["median_flux_error"] = np.nanmedian(E, axis=1)
d["spike"] = d.transit_id.map(SPIKES).fillna("")

long = pd.DataFrame({
    "transit_id": np.repeat(d.transit_id.to_numpy(), 961),
    "year": np.repeat(d.year.to_numpy(), 961),
    "wavelength_nm": np.tile(LAM, len(d)),
    "flux": F.ravel(), "flux_error": E.ravel(),
    "median_flux": np.tile(med, len(d)),
    "residual_sigma": Z.ravel(),
    "n_ccds": N.ravel(),
    "spike": np.repeat(d.spike.to_numpy(), 961),
})
long.to_csv(f"{OUT}/rvs_epoch_spectra_{SID}.csv", index=False, float_format="%.5f")

# One row per RVS transit, including the ones with no published spectrum
t = pd.read_csv(tdesc)
t = t[["transit_id", "is_ccd_valid", "ccd_invalid_reason", "ccd_used_in_combine"]]
summ = t.merge(d[["transit_id", "date_utc", "year", "obs_time_rv", "combined_ccds", "deblended_ccds",
                  "is_contaminated", "peak_wavelength_nm", "peak_sigma", "peak_excess", "rank_of_peak",
                  "sigma_at_865_575nm", "median_flux_error", "spike"]], on="transit_id", how="outer")
summ["has_epoch_spectrum"] = summ.obs_time_rv.notna()
for c in ("combined_ccds", "deblended_ccds", "rank_of_peak"):
    summ[c] = summ[c].astype("Int64")
summ = summ.sort_values(["has_epoch_spectrum", "year"], ascending=[False, True])
cols = ["transit_id", "date_utc", "year", "spike", "has_epoch_spectrum", "combined_ccds", "deblended_ccds",
        "is_contaminated", "is_ccd_valid", "ccd_invalid_reason", "ccd_used_in_combine", "peak_wavelength_nm",
        "peak_sigma", "peak_excess", "rank_of_peak", "sigma_at_865_575nm", "median_flux_error"]
summ[cols].to_csv(f"{OUT}/rvs_transits_{SID}.csv", index=False, float_format="%.4f")

print(len(d), "epoch spectra;", len(t), "RVS transits in rvs_transit_description;", len(long), "rows")
print(summ[cols].head(12).to_string())
print("transits with peak_sigma >= 3:", int((d.peak_sigma >= 3).sum()), "of", len(d))
print("sigma at 865.575 nm, other transits: max", round(d.loc[d.spike == "", "sigma_at_865_575nm"].max(), 2))
