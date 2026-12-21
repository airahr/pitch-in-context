# 09b_nn_probe.py
# Neural residual probe = the freeze certificate for the hand-built sequence
# summary. Inputs come from scripts/09a_nn_export.R.
#
# A small sequence network sees the RAW earlier pitches this batter got from
# this pitcher in this game (same PA and earlier PAs, most recent 24), each
# paired with the current pitch, and learns a correction delta to a FIXED
# offset: logit = offset + delta. Nothing else is learned.
#
# Four runs per stage and design tell the story:
#   offset   history   what the gain over the offset means
#   eta_G    none      baseline misfit visible from the current pitch alone
#   eta_G    full      + everything the net can get from the sequence
#   champ    none      champion misfit visible from the current pitch alone
#   champ    full      + sequence information the hand summary MISSED
# "sequence recovered"  = (eta_G, full) - (eta_G, none)   -> the probe's power,
#                         compared with the champion's own gain over eta_G
# "sequence missed"     = (champ, full) - (champ, none)   -> the certificate
#
# Designs
#   A  train 2023 train split, early-stop on 2023 valid, score 2024 once.
#      The champion was fit on those same 2023 rows, so its offset is slightly
#      in-sample there and out-of-sample in 2024.
#   B  2024 only, games split in half: train on half 1 (10% of its games for
#      early stopping), score half 2. The champion offset is out-of-sample
#      everywhere, at the price of half the training data.
#
# PHASE=decomp (after the main run): where does the missed information sit?
# Same probe on the champion offset, with the history restricted:
#   phys  earlier pitches' physics only (their outcomes and counts hidden)
#   outc  earlier pitches' outcomes and counts only (their physics hidden)
#   pa    only pitches of the current plate appearance
#   prev  only pitches of earlier plate appearances
#
# PHASE=placebo: is the missed information this batter's own experience, or
# just context about the pitcher today? History = "other": the last L pitches
# the same pitcher threw in this game to OTHER batters before this plate
# appearance. This batter never faced them, so whatever they add is pitcher
# context (arsenal, form, plan), not pitch-to-pitch memory.
#
# PHASE=situ: does the game situation matter? No history; the current pitch
# plus outs / runners / score+inning (each alone, then all), on both offsets.
# Judged against the no-history run without situation; a second seed of that
# run gives the noise floor of a single training run.
#
# Run:  python3 scripts/09b_nn_probe.py            (SMOKE=1 for 300 games, 2 epochs)
# Output: output/tables/nn_probe.csv (nn_probe_decomp.csv), models/nn_probe/pred_<run>.npy

import os, sys, time, itertools
import numpy as np, pandas as pd, torch, torch.nn as nn

SMOKE = bool(os.environ.get("SMOKE"))
DECOMP = os.environ.get("PHASE") == "decomp"
SITU = os.environ.get("PHASE") == "situ"
PLACEBO = os.environ.get("PHASE") == "placebo"
SITU_SETS = {"outs": [0], "runners": [1, 2, 3], "score": [4, 5, 6], "situ": [0, 1, 2, 3, 4, 5, 6]}
STACK = os.environ.get("STACK", "")        # "r1" = repaired baseline + refit champion (13a/13b)
SFX = ("_" + STACK if STACK else "") + ("_smoke" if SMOKE else "")
L = 24                       # earlier pitches seen
EPOCHS = 2 if SMOKE else 15
PATIENCE = 2
BATCH = 4096
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
os.makedirs("models/nn_probe", exist_ok=True)
OUT = f"output/tables/nn_probe{'_decomp' if DECOMP else '_situ' if SITU else '_placebo' if PLACEBO else ''}{SFX}.csv"
D = "data/processed/nn_probe" + ("_" + STACK if STACK else "") + "/"
KEY = ["game_pk", "at_bat_number", "pitch_number"]
print("device", DEV, "| smoke", SMOKE, flush=True)

# ---- tokens: every tracked pitch, ordered inside (game, pitcher, batter) ------
tok = pd.read_csv(D + "pitches.csv")
if SMOKE:
    g = np.random.default_rng(1).choice(tok.game_pk.unique(), 300, replace=False)
    tok = tok[tok.game_pk.isin(g)]
tok = tok.sort_values(["game_pk", "pitcher", "batter", "at_bat_number", "pitch_number"]).reset_index(drop=True)
tok["pos"] = np.arange(len(tok))
grp = tok.groupby(["game_pk", "pitcher", "batter"], sort=False)["pos"].transform("min").to_numpy()
tok["ptype"] = tok.pitch_type.astype("category").cat.codes.clip(lower=0)
NUM = ["velo", "pfx_x", "pfx_z", "px", "pz", "pzn", "dx", "dz"]
ref = tok[tok.game_year == 2023]
Z = ((tok[NUM] - ref[NUM].mean()) / ref[NUM].std()).to_numpy(np.float32)
T_num = torch.tensor(Z, device=DEV)
T_type = torch.tensor(tok.ptype.to_numpy(), dtype=torch.long, device=DEV)
T_out = torch.tensor(tok.out.to_numpy(), dtype=torch.long, device=DEV)
T_cnt = torch.tensor((tok.balls * 3 + tok.strikes).clip(0, 11).to_numpy(), dtype=torch.long, device=DEV)
T_ab = torch.tensor(tok.at_bat_number.to_numpy(), dtype=torch.long, device=DEV)
T_sh = torch.tensor(tok.same_hand.to_numpy(np.float32), device=DEV)
T_grp = torch.tensor(grp, dtype=torch.long, device=DEV)
T_situ = torch.tensor(np.column_stack([tok.outs / 2, tok.on1, tok.on2, tok.on3,
                                       tok.score_diff.clip(-6, 6) / 6, tok.inning.clip(upper=10) / 10,
                                       tok.bottom]).astype(np.float32), device=DEV)
N_TYPE = int(tok.ptype.max()) + 1
BACK = torch.arange(L, 0, -1, device=DEV)            # L .. 1 pitches back
T_oth = None
if PLACEBO:      # per plate appearance: last L pitches of this pitcher, this game, to other batters, earlier PAs
    oth = np.full((len(tok), L), -1, dtype=np.int32)
    st = tok.sort_values(["game_pk", "pitcher", "at_bat_number", "pitch_number"])
    for _, g in st.groupby(["game_pk", "pitcher"], sort=False):
        ab = g.at_bat_number.to_numpy(); bt = g.batter.to_numpy(); ps = g.pos.to_numpy()
        for a in np.unique(ab):
            cur = ab == a
            cand = ps[(ab < a) & (bt != bt[cur][0])][-L:]
            if len(cand):
                oth[ps[cur], L - len(cand):] = cand
    T_oth = torch.tensor(oth, dtype=torch.long, device=DEV)
    print("placebo history: share of pitches with any", round(float((oth[:, -1] >= 0).mean()), 3), flush=True)


class Probe(nn.Module):
    """phi(earlier pitch, current pitch, their differences) -> GRU -> delta."""

    def __init__(self, hist, h=64):
        super().__init__()
        self.situ = SITU_SETS.get(hist, [])        # situation-only runs carry no history
        hist = "none" if self.situ else hist
        self.hist = hist
        self.e_type = nn.Embedding(N_TYPE, 6)
        self.e_out = nn.Embedding(6, 4)
        self.e_cnt = nn.Embedding(12, 4)
        cur_in = len(NUM) + 6 + 4 + 1 + len(self.situ)
        self.cur = nn.Sequential(nn.Linear(cur_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        tok_in = len(NUM) * 2 + 6 + 4 + 4 + 3 + h   # prev, diff, type, outcome, count, flags, current
        self.phi = nn.Sequential(nn.Linear(tok_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.gru = nn.GRU(h, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h * (3 if hist != "none" else 1), h), nn.ReLU(), nn.Linear(h, 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)   # start at the offset

    def forward(self, pos):
        c = self.cur(torch.cat([T_num[pos], self.e_type(T_type[pos]), self.e_cnt(T_cnt[pos]),
                                T_sh[pos, None], T_situ[pos][:, self.situ]], 1))
        if self.hist == "none":
            return self.head(c).squeeze(1)
        idx = pos[:, None] - BACK[None, :]
        mask = (idx >= T_grp[pos][:, None]).float()
        if self.hist == "other":
            idx = T_oth[pos]; mask = (idx >= 0).float()
        idx = idx.clamp(min=0)
        same_pa = (T_ab[idx] == T_ab[pos][:, None]).float()
        if self.hist == "pa":
            mask = mask * same_pa
        if self.hist == "prev":
            mask = mask * (1 - same_pa)
        ph = 0.0 if self.hist == "outc" else 1.0     # show physics of earlier pitches
        oc = 0.0 if self.hist == "phys" else 1.0     # show outcomes / counts of earlier pitches
        x = torch.cat([ph * T_num[idx], ph * (T_num[pos][:, None, :] - T_num[idx]),
                       ph * self.e_type(T_type[idx]), oc * self.e_out(T_out[idx]), oc * self.e_cnt(T_cnt[idx]),
                       same_pa[..., None],
                       ph * (T_type[idx] == T_type[pos][:, None]).float()[..., None],      # same pitch type
                       (BACK[None, :].float() / L).expand(len(pos), L)[..., None],    # how far back
                       c[:, None, :].expand(-1, L, -1)], 2)
        hseq = self.phi(x) * mask[..., None]
        _, hn = self.gru(hseq)
        pooled = hseq.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(torch.cat([c, hn[0], pooled], 1)).squeeze(1)


def ll_rows(y, logit):
    return np.logaddexp(0, logit) - y * logit


def predict(model, pos, off):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(pos), 16384):
            out.append((off[i:i + 16384] + model(pos[i:i + 16384])).float().cpu().numpy())
    return np.concatenate(out)


def train(hist, tr, va, seed=1):
    seed = 2 if hist == "none2" else seed
    torch.manual_seed(seed)
    model = Probe("none" if hist == "none2" else hist).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad = np.inf, None, 0
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(tr["pos"]), device=DEV)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            loss = lossf(tr["off"][b] + model(tr["pos"][b]), tr["y"][b])
            opt.zero_grad(); loss.backward(); opt.step()
        v = ll_rows(va["ynp"], predict(model, va["pos"], va["off"])).mean()
        print(f"    epoch {ep + 1}: valid ll {v:.6f} (offset {va['base']:.6f})", flush=True)
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


def cis(dv, game, bat, pit, B=2000):
    rng = np.random.default_rng(1)
    gi = pd.factorize(game)[0]; ng = gi.max() + 1
    s = np.bincount(gi, dv, ng); n = np.bincount(gi, minlength=ng)
    w = rng.multinomial(ng, np.ones(ng) / ng, size=B)
    gq = np.quantile((w @ s) / (w @ n), [.025, .975])
    bi = pd.factorize(bat)[0]; pi = pd.factorize(pit)[0]
    st = np.empty(B)
    for b in range(B):
        ww = rng.poisson(1, bi.max() + 1)[bi] * rng.poisson(1, pi.max() + 1)[pi]
        st[b] = (ww * dv).sum() / ww.sum()
    return gq, np.quantile(st, [.025, .975])


rows = []
for stage in ["swing", "whiff"]:
    tg = pd.read_csv(D + f"target_{stage}.csv").merge(tok[KEY + ["pos"]], on=KEY, how="inner")
    print(f"\n==== {stage}: {len(tg)} modelled pitches ====", flush=True)
    games24 = np.sort(tg.game_pk[tg.split == "test"].unique())
    rng = np.random.default_rng(2024); rng.shuffle(games24)
    h1, h2 = games24[:len(games24) // 2], games24[len(games24) // 2:]
    es = h1[:len(h1) // 10]
    parts = {
        "A": dict(tr=tg.split == "train", va=tg.split == "valid", te=tg.split == "test"),
        "B": dict(tr=tg.game_pk.isin(h1[len(es):]), va=tg.game_pk.isin(es), te=tg.game_pk.isin(h2)),
    }
    runs = (itertools.product(["A", "B"], ["eta_G", "eta_champ"], ["none2"] + list(SITU_SETS)) if SITU else
            itertools.product(["A", "B"], ["eta_champ"], ["other"]) if PLACEBO else
            itertools.product(["A", "B"], ["eta_champ"], ["phys", "outc", "pa", "prev"]) if DECOMP
            else itertools.product(["A", "B"], ["eta_G", "eta_champ"], ["none", "full"]))
    for design, offc, hist in runs:
        name = f"{stage}_{design}_{offc}_{hist}"
        P = parts[design]

        def pack(m):
            s = tg[m.to_numpy() if hasattr(m, "to_numpy") else m]
            return dict(pos=torch.tensor(s.pos.to_numpy(), device=DEV),
                        off=torch.tensor(s[offc].to_numpy(np.float32), device=DEV),
                        y=torch.tensor(s.y.to_numpy(np.float32), device=DEV),
                        ynp=s.y.to_numpy(np.float64), base=ll_rows(s.y.to_numpy(), s[offc].to_numpy()).mean(),
                        df=s)
        tr, va, te = pack(P["tr"]), pack(P["va"]), pack(P["te"])
        print(f"  {name}: train {len(tr['pos'])}, valid {len(va['pos'])}, test {len(te['pos'])}", flush=True)
        t0 = time.time()
        model = train(hist, tr, va)
        lg = predict(model, te["pos"], te["off"])
        np.save(f"models/nn_probe/pred_{name}{SFX}.npy", lg)
        s = te["df"]
        dv = ll_rows(te["ynp"], lg) - ll_rows(te["ynp"], s[offc].to_numpy())
        gq, tq = cis(dv, s.game_pk.to_numpy(), s.batter.to_numpy(), s.pitcher.to_numpy(), 200 if SMOKE else 2000)
        rows.append(dict(stage=stage, design=design, offset=offc, history=hist,
                         n_test=len(dv), ll_offset=te["base"], diff=dv.mean(),
                         game_lo=gq[0], game_hi=gq[1], twoway_lo=tq[0], twoway_hi=tq[1],
                         champ_gain_same_rows=(ll_rows(te["ynp"], s.eta_champ.to_numpy())
                                               - ll_rows(te["ynp"], s.eta_G.to_numpy())).mean(),
                         minutes=(time.time() - t0) / 60))
        r = rows[-1]
        print(f"  -> {name}: diff {r['diff']:.7f} | game [{gq[0]:.7f}, {gq[1]:.7f}] | "
              f"twoway [{tq[0]:.7f}, {tq[1]:.7f}] | {r['minutes']:.1f} min", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)

    # the two differences that matter, with paired CIs on the same test rows
    for design in ["A", "B"]:
        s = tg[parts[design]["te"].to_numpy()]
        y = s.y.to_numpy(np.float64)
        cmp = ([(o, h, f"{o}: {h} vs no situation") for o in ["eta_G", "eta_champ"] for h in ["none2"] + list(SITU_SETS)] if SITU else
               [("eta_champ", "other", "pitches to OTHER batters (placebo)")] if PLACEBO else
               [("eta_champ", h, f"missed, history = {h}") for h in ["phys", "outc", "pa", "prev"]] if DECOMP else
               [("eta_G", "full", "sequence recovered by the net"), ("eta_champ", "full", "sequence missed by the champion")])
        for offc, hmode, label in cmp:
            f = np.load(f"models/nn_probe/pred_{stage}_{design}_{offc}_{hmode}{SFX}.npy")
            n0 = np.load(f"models/nn_probe/pred_{stage}_{design}_{offc}_none{SFX}.npy")
            dv = ll_rows(y, f) - ll_rows(y, n0)
            gq, tq = cis(dv, s.game_pk.to_numpy(), s.batter.to_numpy(), s.pitcher.to_numpy(), 200 if SMOKE else 2000)
            rows.append(dict(stage=stage, design=design, offset=offc, history=f"{hmode} - none",
                             n_test=len(dv), diff=dv.mean(), game_lo=gq[0], game_hi=gq[1],
                             twoway_lo=tq[0], twoway_hi=tq[1]))
            print(f"  ** {stage} {design} {label}: {dv.mean():.7f} | game [{gq[0]:.7f}, {gq[1]:.7f}] | "
                  f"twoway [{tq[0]:.7f}, {tq[1]:.7f}]", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)

print("\nDone.", flush=True)
