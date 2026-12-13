import os, sys, time, requests
s = requests.Session()
s.post("https://gea.esac.esa.int/tap-server/login", data=dict(username=os.environ["GAIA_USER"], password=os.environ["GAIA_PASSWORD"]), timeout=60)
mode = sys.argv[1]; q = open(sys.argv[2]).read(); out = sys.argv[3]; fmt = sys.argv[4] if len(sys.argv) > 4 else "csv"
if mode == "sync":
    r = s.post("https://gea.esac.esa.int/tap-server/tap/sync", data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT=fmt, QUERY=q), timeout=600)
    open(out, "wb").write(r.content); print(r.status_code, len(r.content), file=sys.stderr); sys.exit(0)
r = s.post("https://gea.esac.esa.int/tap-server/tap/async", data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT=fmt, PHASE="RUN", QUERY=q), timeout=120, allow_redirects=False)
loc = r.headers.get("Location"); print("job", r.status_code, loc, file=sys.stderr)
for i in range(400):
    ph = s.get(loc + "/phase", timeout=60).text.strip()
    if ph in ("COMPLETED", "ERROR", "ABORTED"): break
    time.sleep(10)
print("phase", ph, file=sys.stderr)
if ph != "COMPLETED":
    print(s.get(loc + "/error", timeout=60).text[:2000], file=sys.stderr); sys.exit(1)
with s.get(loc + "/results/result", timeout=1800, stream=True) as r:
    n = 0
    with open(out, "wb") as f:
        for c in r.iter_content(1 << 20): f.write(c); n += len(c)
print("bytes", n, file=sys.stderr)
