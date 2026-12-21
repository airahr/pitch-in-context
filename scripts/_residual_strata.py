# Where does the sequence information the champion misses sit? (r2 stack, 2024, design A)
# Per-pitch log loss gain of the probe (full history vs no history, both on the champion
# logit) split by simple descriptors of the history. No fitting; reads saved predictions.
import numpy as np, pandas as pd, sys
D = "data/processed/nn_probe_r2/"
KEY = ["game_pk", "at_bat_number", "pitch_number"]
tok = pd.read_csv(D + "pitches.csv")
tok = tok.sort_values(["game_pk", "pitcher", "batter", "at_bat_number", "pitch_number"]).reset_index(drop=True)
g = tok.groupby(["game_pk", "pitcher", "batter"], sort=False)
tok["n_hist"] = g.cumcount()                                   # earlier pitches, this pitcher, this game
tok["tf"] = g["at_bat_number"].transform(lambda s: s.rank(method="dense")).astype(int)
tok["swung"] = tok.out.isin([tok.out.max()]).astype(int)       # placeholder, replaced below
print("out codes:", tok.out.value_counts().to_dict(), flush=True)
pa = tok.groupby(["game_pk", "at_bat_number"], sort=False)
tok["n_pa"] = pa.cumcount()                                    # earlier pitches in this plate appearance
tok["n_prev_pa"] = tok.n_hist - tok.n_pa
tok["prev_type"] = pa["pitch_type"].shift(1)
tok["prev_out"] = pa["out"].shift(1)
tok["same_type"] = (tok.prev_type == tok.pitch_type).astype(float).where(tok.prev_type.notna())
tok["ntypes_pa"] = pa["pitch_type"].transform(lambda s: (~s.duplicated()).cumsum().shift(1))
def ll(y, z): return np.logaddexp(0, z) - y * z
out = []
for stage in ["swing", "whiff"]:
    tg = pd.read_csv(D + f"target_{stage}.csv").merge(tok, on=KEY, how="inner", suffixes=("", "_t"))
    te = tg[tg.split == "test"].reset_index(drop=True)
    f = np.load(f"models/nn_probe/pred_{stage}_A_eta_champ_full_r2.npy")
    n = np.load(f"models/nn_probe/pred_{stage}_A_eta_champ_none_r2.npy")
    assert len(f) == len(te)
    te["gain"] = ll(te.y.to_numpy(), f) - ll(te.y.to_numpy(), n)
    te["absd"] = np.abs(f - n)
    te["count"] = te.balls.astype(str) + "-" + te.strikes.astype(str)
    te["n_pa_c"] = te.n_pa.clip(upper=6); te["n_prev_c"] = pd.cut(te.n_prev_pa, [-1, 0, 4, 9, 99], labels=["0", "1-4", "5-9", "10+"])
    te["ntypes_c"] = te.ntypes_pa.clip(upper=4)
    print(f"\n==== {stage}: n {len(te)}, mean gain {te.gain.mean():.6f}, mean |dlogit| {te.absd.mean():.3f}")
    for v in ["n_pa_c", "n_prev_c", "tf", "count", "prev_out", "same_type", "ntypes_c", "pitch_type", "same_hand"]:
        t = te.groupby(v, observed=True).agg(n=("gain", "size"), gain=("gain", "mean"), absd=("absd", "mean")).reset_index()
        t["share"] = t.n * t.gain / (len(te) * te.gain.mean())
        t = t[t.n >= 2000] if v == "pitch_type" else t
        t.insert(0, "var", v); t.insert(0, "stage", stage); t = t.rename(columns={v: "level"})
        print(t.to_string(index=False, float_format=lambda x: f"{x:.5f}")); out.append(t)
    # noise floor: pitches with no history at all (the two networks see the same inputs)
    z = te[te.n_hist == 0]; nz = te[te.n_hist > 0]
    print(f"  no history at all: n {len(z)}, gain {z.gain.mean():.6f} | with history: n {len(nz)}, gain {nz.gain.mean():.6f}")
    t = nz.assign(first=nz.n_pa == 0).groupby("first").agg(n=("gain", "size"), gain=("gain", "mean"))
    print(t.to_string(float_format=lambda x: f"{x:.6f}"))
    t = nz[nz.n_pa > 0].groupby(["balls", "strikes"]).agg(n=("gain", "size"), gain=("gain", "mean")).gain.unstack()
    print(t.to_string(float_format=lambda x: f"{x:.5f}"))
pd.concat(out).to_csv("output/tables/residual_strata_r2.csv", index=False)
