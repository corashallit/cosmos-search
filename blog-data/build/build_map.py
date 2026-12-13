import numpy as np, pandas as pd, json
OUT = "/home/user/cosmos-search/blog-data"
m = pd.read_csv("map.csv")
st = pd.read_pickle("standouts.pkl")
def xyz(l, b, d):
    lr, br = np.radians(l), np.radians(b)
    return d*np.cos(br)*np.cos(lr), d*np.cos(br)*np.sin(lr), d*np.sin(br)
m["d"] = 1000 / m.parallax
print("dropped beyond 30 kpc:", int((m.d > 30000).sum()))
m = m[m.d <= 30000].reset_index(drop=True)
x, y, z = xyz(m.l.values, m.b.values, m.d.values)
sx, sy, sz = xyz(st.l.values, st.b.values, st.distance_pc.values)
X = np.concatenate([x, sx]); Y = np.concatenate([y, sy]); Z = np.concatenate([z, sz])
G = np.concatenate([m.phot_g_mean_mag.values, st.phot_g_mean_mag.values])
C = np.concatenate([m.bp_rp.values, st.bp_rp.values])
print("dist pc percentiles", np.percentile(m.d, [1, 10, 50, 90, 99, 100]).round(0))
assert np.all(np.abs(np.concatenate([X, Y, Z])) < 32767)
rec = np.empty((len(X), 5), dtype="<i2")
rec[:, 0] = np.round(X); rec[:, 1] = np.round(Y); rec[:, 2] = np.round(Z)
rec[:, 3] = np.round(G * 1000)
cc = np.round(C * 1000); cc[~np.isfinite(C)] = -32768
rec[:, 4] = np.clip(cc, -32768, 32767)
rec.tofile(f"{OUT}/stars_map_int16.bin")
n_bg = len(m)
st["map_index"] = np.arange(n_bg, n_bg + len(st))
cols = list(st.columns)
st.drop(columns=[]).to_csv(f"{OUT}/standouts.csv", index=False, float_format="%.6f")
smp = pd.DataFrame({"x_pc": X[:n_bg], "y_pc": Y[:n_bg], "z_pc": Z[:n_bg], "phot_g_mean_mag": G[:n_bg], "bp_rp": C[:n_bg]}).sample(100000, random_state=1)
smp.to_csv(f"{OUT}/stars_map_sample_100k.csv", index=False, float_format="%.2f")
meta = {"file": "stars_map_int16.bin", "dtype": "int16 little-endian", "record": ["x_pc", "y_pc", "z_pc", "g_mmag", "bp_rp_milli"],
        "record_bytes": 10, "n_stars": int(len(X)), "n_random_sample": int(n_bg), "standouts_first_index": int(n_bg),
        "missing_bp_rp": -32768, "frame": "heliocentric Galactic: +x toward the Galactic centre (l=0, b=0), +y toward l=90 deg, +z toward the north Galactic pole; parsecs",
        "decode": {"x_pc": "value", "y_pc": "value", "z_pc": "value", "phot_g_mean_mag": "value / 1000", "bp_rp": "value / 1000 (-32768 = missing)"},
        "selection": "SELECT l, b, parallax, phot_g_mean_mag, bp_rp FROM gaiadr4.gaia_source WHERE random_index < 15600000 AND parallax_over_error > 5 (then 1000/parallax <= 30,000 pc)",
        "distance": "1000 / parallax (parallax in mas); parallax_over_error > 5 keeps distance errors under about 20 %"}
json.dump(meta, open(f"{OUT}/stars_map_int16.json", "w"), indent=2)
print(meta["n_stars"], "missing bp_rp", int((rec[:, 4] == -32768).sum()))
print(st[["source_id", "map_index"]])
