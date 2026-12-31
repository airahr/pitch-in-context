# Pair diagnosis: in depth-2 trees (pairwise interactions only, 22% of the residual), which pairs carry the gain.
# Follows the second diagnosis: of the sequence residual (stack r5, 2024, design A).
# What: the first pass (_residual_surrogate.py, STACK=r5) says the probe's history correction
#       is still reproduced by "centroid" (53%) and "lags" (45%) features, although the r5 layer
#       already has additive surfaces of exactly these. So the residual is either
#       (a) in the same inputs, through interactions with the current pitch / count, or
#       (b) in inputs the layer lacks (movement centroid, lags 2-3, spread of the cloud).
# How:  boosted trees cross-fitted over two halves of the 2024 games, with interaction
#       constraints. H = history block, context blocks as in _baseline_surrogate.py.
#         gam inputs      only the inputs the r5 layer uses, free interactions
#         H | C           history and context may not interact
#         H x <block>     plus one context block allowed to interact with history
# Diagnostic only: trees never enter the stack. No 2025 data. About 40 minutes.
import numpy as np, pandas as pd, os, sys, time
from sklearn.ensemble import HistGradientBoostingRegressor
SMOKE = os.environ.get("SMOKE") == "1"
STACK = os.environ.get("STACK", "r2")
D = "data/processed/nn_probe_" + STACK + "/"
KEY = ["game_pk", "at_bat_number", "pitch_number"]
L = 24
tok = pd.read_csv(D + "pitches.csv")
tok = tok[tok.game_year == 2024]
tok = tok.sort_values(["game_pk", "pitcher", "batter", "at_bat_number", "pitch_number"]).reset_index(drop=True)
g = tok.groupby(["game_pk", "pitcher", "batter"], sort=False)
tok["n_hist"] = g.cumcount()
tok["n_pa"] = tok.groupby(["game_pk", "at_bat_number"], sort=False).cumcount()
tok["ptc"] = tok.pitch_type.astype("category").cat.codes
N = len(tok); pos = np.arange(N)
nh = tok.n_hist.to_numpy(); npa = tok.n_pa.to_numpy()
K = np.arange(1, L + 1)[None, :]
idx = np.clip(pos[:, None] - K, 0, None)
M = (K <= nh[:, None])                       # any earlier pitch, this game x pitcher x batter
MP = (K <= npa[:, None])                     # earlier pitch in this plate appearance
def H(c): return tok[c].to_numpy()[idx].astype(float)
cur = {c: tok[c].to_numpy().astype(float) for c in ["px", "pz", "dx", "dz", "velo", "pfx_x", "pfx_z"]}
hp = {c: H(c) for c in ["px", "pz", "dx", "dz", "velo", "pfx_x", "pfx_z", "out", "ptc", "pzn"]}
dpl = np.hypot(hp["px"] - cur["px"][:, None], hp["pz"] - cur["pz"][:, None])     # plate distance, inches
ddp = np.hypot(hp["dx"] - cur["dx"][:, None], hp["dz"] - cur["dz"][:, None])     # decision-point distance
swung = hp["out"] >= 2; ball = hp["out"] == 0; cstr = hp["out"] == 1
inz = (np.abs(hp["px"]) < 10) & (hp["pzn"] > 0) & (hp["pzn"] < 1)
def mmin(a, m): return np.where(m.any(1), np.where(m, a, np.inf).min(1), np.nan)
def mmean(a, m): return np.where(m.any(1), (a * m).sum(1) / np.maximum(m.sum(1), 1), np.nan)
def msd(a, m):
    mu = mmean(a, m); v = mmean((a - np.nan_to_num(mu)[:, None]) ** 2, m)
    return np.sqrt(v)
def kth(a, m, k):
    s = np.sort(np.where(m, a, np.inf), axis=1)[:, k - 1]
    return np.where(np.isfinite(s), s, np.nan)
F = {}
F["context"] = pd.DataFrame({
    "balls": tok.balls, "strikes": tok.strikes, "n_pa": npa, "n_prev": nh - npa,
    "px": cur["px"], "pz": cur["pz"], "pzn": tok.pzn, "dx": cur["dx"], "dz": cur["dz"],
    "velo": cur["velo"], "pfx_x": cur["pfx_x"], "pfx_z": cur["pfx_z"],
    "same_hand": tok.same_hand, "ptc": tok.ptc})
d = {}
for nm, cls in [("sw", swung), ("ball", ball), ("cstr", cstr)]:
    for sc, mk in [("pa", MP), ("all", M)]:
        m = mk & cls; comb = np.where(m, dpl / 17 + ddp / 7, np.inf); j = comb.argmin(1)
        ok = m.any(1); r = np.arange(N)
        d[f"nn_sep_{nm}_{sc}"] = np.where(ok, dpl[r, j], np.nan)
        d[f"nn_tun_{nm}_{sc}"] = np.where(ok, ddp[r, j], np.nan)
        for c in ["px", "pz", "dx", "dz"]:
            d[f"nn_d{c}_{nm}_{sc}"] = np.where(ok, cur[c] - hp[c][r, j], np.nan)
F["nearest"] = pd.DataFrame(d)               # what the champion already uses (should add ~0)
d = {}
for sc, mk in [("pa", MP), ("all", M)]:
    d[f"sep2_{sc}"] = kth(dpl, mk, 2); d[f"tun2_{sc}"] = kth(ddp, mk, 2)
    d[f"sep3_{sc}"] = kth(dpl, mk, 3); d[f"tun3_{sc}"] = kth(ddp, mk, 3)
    d[f"n_sep6_{sc}"] = ((dpl < 6) & mk).sum(1); d[f"n_tun3_{sc}"] = ((ddp < 3) & mk).sum(1)
    d[f"n_sep12_{sc}"] = ((dpl < 12) & mk).sum(1)
    d[f"mean_sep_{sc}"] = mmean(dpl, mk); d[f"mean_tun_{sc}"] = mmean(ddp, mk)
    d[f"n_sep6_sw_{sc}"] = ((dpl < 6) & mk & swung).sum(1)
    d[f"n_sep6_tk_{sc}"] = ((dpl < 6) & mk & ~swung).sum(1)
F["proximity"] = pd.DataFrame(d)             # beyond the single nearest pitch
d = {}
for sc, mk in [("pa", MP), ("all", M)]:
    for c in ["px", "pz", "dx", "dz", "velo", "pfx_x", "pfx_z"]:
        mu = mmean(hp[c], mk); d[f"cen_{c}_{sc}"] = mu; d[f"dev_{c}_{sc}"] = cur[c] - mu
    for c in ["px", "pz", "velo"]:
        d[f"sd_{c}_{sc}"] = msd(hp[c], mk)
    for nm, cls in [("sw", swung), ("tk", ~swung)]:
        for c in ["px", "pz"]:
            d[f"dev_{c}_{nm}_{sc}"] = cur[c] - mmean(hp[c], mk & cls)
F["centroid"] = pd.DataFrame(d)              # where the seen pitches sit as a cloud
d = {}
for k in [1, 2, 3]:
    ok = MP[:, k - 1]
    for c in ["px", "pz", "dx", "dz", "velo", "pfx_x", "pfx_z"]:
        d[f"lag{k}_d{c}"] = np.where(ok, cur[c] - hp[c][:, k - 1], np.nan)
    d[f"lag{k}_out"] = np.where(ok, hp["out"][:, k - 1], np.nan)
    d[f"lag{k}_same"] = np.where(ok, hp["ptc"][:, k - 1] == tok.ptc.to_numpy(), np.nan)
F["lags"] = pd.DataFrame(d)                  # order: the last three pitches of this PA
d = {}
for sc, mk in [("pa", MP), ("all", M)]:
    for nm, cls in [("sw", swung), ("whiff", hp["out"] == 2), ("ball", ball), ("cstr", cstr), ("inz", inz)]:
        d[f"n_{nm}_{sc}"] = (mk & cls).sum(1)
    d[f"n_chase_{sc}"] = (mk & swung & ~inz).sum(1); d[f"n_takez_{sc}"] = (mk & cstr).sum(1)
    d[f"swrate_{sc}"] = mmean(swung.astype(float), mk)
    d[f"swrate_inz_{sc}"] = mmean(swung.astype(float), mk & inz)
    d[f"swrate_out_{sc}"] = mmean(swung.astype(float), mk & ~inz)
F["tallies"] = pd.DataFrame(d)               # what the batter did with what he saw
d = {}
same = hp["ptc"] == tok.ptc.to_numpy()[:, None]
for sc, mk in [("pa", MP), ("all", M)]:
    d[f"n_same_{sc}"] = (mk & same).sum(1); d[f"frac_same_{sc}"] = mmean(same.astype(float), mk)
    d[f"n_same_sw_{sc}"] = (mk & same & swung).sum(1)
    s = np.sort(np.where(mk, hp["ptc"], -1), axis=1)
    d[f"ntypes_{sc}"] = ((s[:, 1:] != s[:, :-1]) & (s[:, 1:] >= 0)).sum(1) + (s[:, 0] >= 0)
    vmax = np.where(mk.any(1), np.where(mk, hp["velo"], -np.inf).max(1), np.nan)
    vmin = np.where(mk.any(1), np.where(mk, hp["velo"], np.inf).min(1), np.nan)
    d[f"dv_max_{sc}"] = cur["velo"] - vmax; d[f"dv_min_{sc}"] = cur["velo"] - vmin
F["mix"] = pd.DataFrame(d)                   # pitch mix seen: types and speed range
for k in F: F[k].index = tok.index
print({k: v.shape[1] for k, v in F.items()}, flush=True)


def ll(y, z): return np.logaddexp(0, z) - y * z
def fit_cv(X, c, half, depth=None):
    out = np.zeros(len(c))
    for h in (0, 1):
        tr, te = half != h, half == h
        m = HistGradientBoostingRegressor(max_iter=150 if SMOKE else 1500, learning_rate=0.08, max_depth=depth,
                                          max_leaf_nodes=63 if depth is None else 2 ** depth,
                                          min_samples_leaf=200, l2_regularization=1.0, early_stopping=True,
                                          validation_fraction=0.1, random_state=1)
        m.fit(X[tr], c[tr]); out[te] = m.predict(X[te])
    return out
CB = {"count": ["balls", "strikes"], "type": ["ptc"], "hand": ["same_hand"], "speed": ["velo"],
      "move": ["pfx_x", "pfx_z"], "plate": ["px", "pz", "pzn"], "decision": ["dx", "dz"], "length": ["n_pa", "n_prev"]}
cen = F["centroid"]; lag = F["lags"]
GAMH = [f"dev_{c}_{sc}" for c in ["px", "pz", "dx", "dz", "velo"] for sc in ["pa", "all"]] + \
       ["cen_px_all", "cen_pz_all"] + [f"dev_{c}_{nm}_all" for c in ["px", "pz"] for nm in ["sw", "tk"]] + \
       [f"lag1_d{c}" for c in ["px", "pz", "dx", "dz"]]
HX = pd.concat([cen, lag], axis=1)
SETS = {"gam": GAMH,
        "gam+move": GAMH + [c for c in HX.columns if "pfx" in c],
        "gam+lag23": GAMH + [c for c in HX.columns if c.startswith(("lag2", "lag3"))],
        "gam+lagout": GAMH + ["lag1_out", "lag1_same"],
        "gam+spread": GAMH + [c for c in HX.columns if c.startswith("sd_")],
        "all": list(HX.columns)}
rows = []
stage = "swing"
tg = pd.read_csv(D + f"target_{stage}.csv")
te = tg[tg.split == "test"].reset_index(drop=True)
te["f"] = np.load(f"models/nn_probe/pred_{stage}_A_eta_champ_full_" + STACK + ".npy")
te["n"] = np.load(f"models/nn_probe/pred_{stage}_A_eta_champ_none_" + STACK + ".npy")
tk = tok[KEY].copy(); tk["row"] = np.arange(N)
te = te.merge(tk, on=KEY, how="inner")
te = te[nh[te.row.to_numpy()] > 0].reset_index(drop=True)
if SMOKE: te = te[te.game_pk.isin(np.sort(te.game_pk.unique())[:300])].reset_index(drop=True)
r = te.row.to_numpy(); y = te.y.to_numpy(); c = (te.f - te.n).to_numpy(); nn_ = te.n.to_numpy()
rng = np.random.default_rng(2024); gm = te.game_pk.unique()
half = np.isin(te.game_pk, rng.choice(gm, len(gm) // 2, replace=False)).astype(int)
full_gain = (ll(y, te.f.to_numpy()) - ll(y, nn_)).mean()
print(f"==== {stage}: n {len(te)}, probe gain {full_gain:.6f}", flush=True)
CX = F["context"].iloc[r]
ccols = list(CX.columns)
# ---- which pairs: split gains of the children under each root, depth-2 trees ----------
hc = SETS["all"]; names = ccols + hc
X = np.hstack([CX.to_numpy(float), HX.iloc[r][hc].to_numpy(float)])
def fam(v):
    if v in ccols:
        for b, cs in CB.items():
            if v in cs: return "C:" + b
        return "C:other"
    if v.startswith("lag"): return "H:" + v[:4] + ("_move" if "pfx" in v else "_velo" if "velo" in v else "_out" if v.endswith(("out", "same")) else "_pos")
    if v.startswith("sd_"): return "H:spread"
    if v.startswith("cen_"): return "H:centre" + ("_move" if "pfx" in v else "_velo" if "velo" in v else "_pos")
    return "H:dev" + ("_move" if "pfx" in v else "_velo" if "velo" in v else "_pos") + ("_pa" if v.endswith("_pa") else "_all")
m = HistGradientBoostingRegressor(max_iter=150 if SMOKE else 1500, learning_rate=0.08, max_depth=2, max_leaf_nodes=4,
                                  min_samples_leaf=200, l2_regularization=1.0, early_stopping=True,
                                  validation_fraction=0.1, random_state=1).fit(X, c)
pair = {}; solo = {}
for it in m._predictors:
    nd = it[0].nodes
    if nd[0]["is_leaf"]: continue
    f0 = names[nd[0]["feature_idx"]]
    solo[f0] = solo.get(f0, 0) + nd[0]["gain"]
    for ch in (nd[0]["left"], nd[0]["right"]):
        if nd[ch]["is_leaf"]: continue
        f1 = names[nd[ch]["feature_idx"]]
        if f1 == f0: solo[f0] += nd[ch]["gain"]; continue
        k = tuple(sorted([f0, f1])); pair[k] = pair.get(k, 0) + nd[ch]["gain"]
tot = sum(pair.values())
pp = pd.DataFrame([(a, b, g / tot) for (a, b), g in pair.items()], columns=["a", "b", "share"]).sort_values("share", ascending=False)
print(f"trees {len(m._predictors)}, cross-feature child gain / all gain {tot / (tot + sum(solo.values())):.2f}")
print(pp.head(40).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
pp["fa"] = pp.a.map(fam); pp["fb"] = pp.b.map(fam)
pf = pp.assign(k=[" x ".join(sorted(t)) for t in zip(pp.fa, pp.fb)]).groupby("k").share.sum().sort_values(ascending=False)
print(pf.head(30).to_string(float_format=lambda x: f"{x:.3f}"))
pp.to_csv("output/tables/residual_surrogate_pairs_" + STACK + ("_smoke" if SMOKE else "") + ".csv", index=False)
print("Done", flush=True)
