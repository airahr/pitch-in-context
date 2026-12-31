# Surrogate diagnosis of the BASELINE hole (stack r3, 2024, design A).
# What: the probe that sees only the current pitch and the count (history = none) still beats
#       the r3 champion: swing -0.0022, whiff -0.0013. Its logit correction
#       c = (probe, none) - eta_champ is a function of 12 inputs only:
#       count (balls, strikes), pitch type, same hand, speed, movement (pfx_x, pfx_z),
#       plate location (px, pz, pzn) and decision-plane location (dx, dz).
#       Which inputs, and which interactions between them, carry it?
# How:  boosted trees cross-fitted over two halves of the 2024 games, reporting the share of
#       the probe's log loss gain recovered on held-out games. Interaction constraints decide
#       which input blocks may interact:
#         full        any interaction
#         additive    no interaction at all (= the GAM's marginal shapes are wrong)
#         within      interactions only inside each block
#         within+A:B  within, plus one pair of blocks
#         drop B      full trees without block B
# Diagnostic only: nothing here selects a specification. No 2025 data. About 40 minutes.
import numpy as np, pandas as pd, os, time, itertools
from sklearn.ensemble import HistGradientBoostingRegressor
SMOKE = os.environ.get("SMOKE") == "1"
HI = os.environ.get("PHASE") == "hi"     # higher-order block groups only
STACK = os.environ.get("STACK", "r3")
D = "data/processed/nn_probe_" + STACK + "/"
KEY = ["game_pk", "at_bat_number", "pitch_number"]
tok = pd.read_csv(D + "pitches.csv")
tok = tok[tok.game_year == 2024].copy()
tok["ptc"] = tok.pitch_type.astype("category").cat.codes
BLOCKS = {"count": ["balls", "strikes"], "type": ["ptc"], "hand": ["same_hand"], "speed": ["velo"],
          "move": ["pfx_x", "pfx_z"], "plate": ["px", "pz", "pzn"], "decision": ["dx", "dz"]}
COLS = [c for b in BLOCKS.values() for c in b]
IDX = {b: [COLS.index(c) for c in cs] for b, cs in BLOCKS.items()}


def ll(y, z): return np.logaddexp(0, z) - y * z


def fit_cv(X, c, half, cons=None):
    out = np.zeros(len(c))
    for h in (0, 1):
        tr, te = half != h, half == h
        m = HistGradientBoostingRegressor(max_iter=60 if SMOKE else 300, learning_rate=0.08,
                                          max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1, random_state=1,
                                          categorical_features=[COLS.index("ptc")],
                                          interaction_cst=cons)
        m.fit(X[tr], c[tr]); out[te] = m.predict(X[te])
    return out


rows = []
for stage in ["swing", "whiff"]:
    tg = pd.read_csv(D + f"target_{stage}.csv")
    te = tg[tg.split == "test"].reset_index(drop=True)
    te["n"] = np.load(f"models/nn_probe/pred_{stage}_A_eta_champ_none_" + STACK + ".npy")
    te = te.merge(tok[KEY + COLS + ["pitch_type"]], on=KEY, how="inner")
    if SMOKE: te = te[te.game_pk.isin(np.sort(te.game_pk.unique())[:300])].reset_index(drop=True)
    y = te.y.to_numpy(); e = te.eta_champ.to_numpy(); c = (te.n - te.eta_champ).to_numpy()
    X = te[COLS].to_numpy(float)
    rng = np.random.default_rng(2024); gm = te.game_pk.unique()
    half = np.isin(te.game_pk, rng.choice(gm, len(gm) // 2, replace=False)).astype(int)
    probe = (ll(y, te.n.to_numpy()) - ll(y, e)).mean()
    print(f"\n==== {stage}: n {len(te)}, probe gain {probe:.6f}, sd(c) {c.std():.3f}", flush=True)
    keep = {}

    def score(name, cons=None, cols=None):
        t0 = time.time()
        Xs = X if cols is None else X[:, cols]
        ch = fit_cv(Xs, c, half, cons) if cols is None else fit_cv_sub(Xs, c, half, cols)
        r2 = 1 - ((c - ch) ** 2).sum() / ((c - c.mean()) ** 2).sum()
        gain = (ll(y, e + ch) - ll(y, e)).mean()
        print(f"  {name:28s} R2 {r2:.3f}  gain {gain:.6f}  share {gain / probe:.2f}  ({time.time() - t0:.0f}s)", flush=True)
        rows.append(dict(stage=stage, model=name, r2=r2, gain=gain, share=gain / probe, probe_gain=probe))
        keep[name] = ch
        return gain

    def fit_cv_sub(Xs, c, half, cols):
        out = np.zeros(len(c)); cat = [i for i, j in enumerate(cols) if COLS[j] == "ptc"]
        for h in (0, 1):
            tr, tt = half != h, half == h
            m = HistGradientBoostingRegressor(max_iter=60 if SMOKE else 300, learning_rate=0.08,
                                              max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0,
                                              early_stopping=True, validation_fraction=0.1, random_state=1,
                                              categorical_features=cat or None)
            m.fit(Xs[tr], c[tr]); out[tt] = m.predict(Xs[tt])
        return out

    score("full")
    within = [IDX[b] for b in BLOCKS]
    if HI:   # higher-order: which 3-4 blocks, allowed to interact freely, carry the hole
        core = ["count", "move", "plate", "decision"]
        for k in (3, 4):
            for g in itertools.combinations(core, k):
                score("within+" + "*".join(g), cons=within + [sum((IDX[b] for b in g), [])])
        score("within+loc*move*count*speed", cons=within + [sum((IDX[b] for b in core + ["speed"]), [])])
        continue
    score("additive", cons="no_interactions")
    score("within blocks", cons=within)
    for a, b in itertools.combinations(BLOCKS, 2):
        score(f"within+{a}:{b}", cons=within + [IDX[a] + IDX[b]])
    for b in BLOCKS:
        score(f"drop {b}", cols=[j for j in range(len(COLS)) if j not in IDX[b]])
    # where the full surrogate's gain sits
    te["g"] = ll(y, e + keep["full"]) - ll(y, e)
    te["pg"] = ll(y, te.n.to_numpy()) - ll(y, e)
    te["cnt"] = te.balls.astype(str) + "-" + te.strikes.astype(str)
    te["zone"] = np.select([(te.px.abs() < 10) & te.pzn.between(0, 1),
                            (te.px.abs() < 16) & te.pzn.between(-0.4, 1.4)], ["in", "edge"], "out")
    for by in ["cnt", "zone", "pitch_type"]:
        tab = te.groupby(by).agg(n=("g", "size"), probe=("pg", "mean"), surrogate=("g", "mean"))
        tab["probe_total"] = tab.probe * tab.n / len(te)
        print(tab.sort_values("probe_total").to_string(float_format=lambda x: f"{x:.5f}"), flush=True)
pd.DataFrame(rows).to_csv("output/tables/baseline_surrogate_" + STACK + ("_hi" if HI else "") + ("_smoke" if SMOKE else "") + ".csv", index=False)
print("Done", flush=True)
