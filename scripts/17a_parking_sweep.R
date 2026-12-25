# 17a_parking_sweep.R
# Parked candidates, re-tested together on the current stack.
# Why: the parked items were each tested once, at different times, on different
# bases (old champion, r1, ...). They may share information with each other and
# with the new seen-cloud layer. Here every one of them is judged by the same
# protocol on the same base: r2 champion + the kept 16a/16b swing layer
# (whiff: the r2 champion alone, since 16a/16b kept nothing there).
# Candidates, in this order (forward selection, each on top of earlier keepers):
#   pa_resid   s(cumulative champion swing residual inside the PA)          (15a)
#   pdn        pitcher-day memory: nearest swung pitch of ANOTHER batter,
#              same game / pitcher / batter side, te(tun, sep)               (11d)
#   pa_recency cloud deviation from the previous PA's pitches vs from the
#              PAs before it (same pitcher), plate and decision coordinates  (parking: pnn recency)
#   repeat     "the same pitch again": counts of earlier pitches of this
#              batter-pitcher pair in this game that were close at BOTH the
#              decision point (< 3 in) and the plate (< 6 in), by what happened
#              to them: whiffed 1 / 2+, swung 1 / 2+, taken 1 / 2+ (dummies)  (parking: T5)
#   zone_cloud zone-weighted cloud (whiff only; on swing it is in the base)  (16b swap result)
# Not here: swungz arm-coordinate recoding (needs a champion refit, not an offset layer);
# batter-day state (kept separate from the sequence effect by design, 15a).
# Protocol as 16a/16b: fit on the 2023 selection half, judge on 2023 valid (keep iff the
# game-bootstrap CI excludes 0), final fit on all 2023, one 2024 score (game + two-way CI).
# No 2025 data.
# Output: output/tables/parking_sweep_{selection,final}.csv, models/seencloud/fit_<stage>_park.rds
# Runtime ~1.5 h (single process). SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/champion.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
KEY   <- CHAMPION$key
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
llv <- function(y, e) log1p(exp(e)) - y * e

cols <- c(KEY, "split", "y", "batter", "pitcher", "eta_champ")
T <- lapply(c(swing = "swing", whiff = "whiff"), function(s) readRDS(CHAMPION_R2$tab[[s]])[, ..cols])
p <- fread("data/processed/nn_probe/pitches.csv", select = c(KEY, "batter", "pitcher", "px", "pz", "pzn", "dx", "dz", "velo", "balls", "strikes", "out"))
pd <- readRDS("models/audit_ci/11d_extra.rds")[, c(KEY, "has_pdn", "pdn_tun", "pdn_sep"), with = FALSE]
if (SMOKE) { set.seed(1); g <- sample(unique(T$swing$game_pk), 300); T <- lapply(T, function(x) x[game_pk %in% g]); p <- p[game_pk %in% g]; pd <- pd[game_pk %in% g] }

# ---- seen-cloud features (same definitions as 16a/16b) ---------------------------------
setorder(p, game_pk, pitcher, batter, at_bat_number, pitch_number)
G <- c("game_pk", "pitcher", "batter")
p[, sw := as.numeric(out %in% 2:4)][, tk := as.numeric(out %in% 0:1)][, wh := as.numeric(out == 2)]
p[, n_all := seq_len(.N) - 1L, by = G][, n_pa := seq_len(.N) - 1L, by = .(game_pk, at_bat_number)]
p[, `:=`(n_sw = cumsum(sw) - sw, n_tk = cumsum(tk) - tk), by = G]
for (v in c("px", "pz", "dx", "dz", "velo")) {
  p[, (paste0("cen_", v)) := (cumsum(get(v)) - get(v)) / pmax(n_all, 1L), by = G]
  p[, (paste0("dev_", v, "_all")) := get(v) - get(paste0("cen_", v))]
  p[, (paste0("dev_", v, "_pa")) := get(v) - (cumsum(get(v)) - get(v)) / pmax(n_pa, 1L), by = .(game_pk, at_bat_number)]
  p[, (paste0("lag1_", v)) := get(v) - shift(get(v), 1), by = .(game_pk, at_bat_number)]
}
for (v in c("px", "pz")) {
  p[, (paste0("dev_", v, "_sw")) := get(v) - (cumsum(get(v) * sw) - get(v) * sw) / pmax(n_sw, 1), by = G]
  p[, (paste0("dev_", v, "_tk")) := get(v) - (cumsum(get(v) * tk) - get(v) * tk) / pmax(n_tk, 1), by = G]
}
p[, d_out := sqrt(pmax(abs(px) - 10, 0)^2 + (pmax(pzn - 1, -pzn, 0) * 24)^2)]
p[, wz := exp(-d_out / 6)]
for (v in c("px", "pz", "dx", "dz"))
  p[, (paste0("dev_", v, "_wz")) := get(v) - (cumsum(get(v) * wz) - get(v) * wz) / pmax(cumsum(wz) - wz, 1e-9), by = G]

# ---- PA-scale recency: previous PA's centroid vs the earlier PAs' centroid ------------
pa <- p[, .(spx = sum(px), spz = sum(pz), sdx = sum(dx), sdz = sum(dz), n = .N), by = c(G, "at_bat_number")]
setorder(pa, game_pk, pitcher, batter, at_bat_number)
pa[, k := seq_len(.N), by = G]
for (v in c("px", "pz", "dx", "dz")) {
  s <- paste0("s", v)
  pa[, (paste0("pp_", v)) := shift(get(s)) / shift(n), by = G]                        # previous PA
  pa[, (paste0("ep_", v)) := (cumsum(get(s)) - get(s) - fcoalesce(shift(get(s)), 0)) /
                             pmax(cumsum(n) - n - fcoalesce(shift(n), 0L), 1L), by = G]  # PAs before it
}
pa[, `:=`(has_pp = as.numeric(k >= 2), has_ep = as.numeric(k >= 3))]
p <- merge(p, pa[, c(G, "at_bat_number", "has_pp", "has_ep", grep("^(pp|ep)_", names(pa), value = TRUE)), with = FALSE],
           by = c(G, "at_bat_number"))
for (v in c("px", "pz", "dx", "dz")) {
  p[, (paste0("dev_", v, "_pp")) := get(v) - get(paste0("pp_", v))]
  p[, (paste0("dev_", v, "_ep")) := get(v) - get(paste0("ep_", v))]
}

# ---- "the same pitch again": close at both the decision point and the plate -----------
setorder(p, game_pk, pitcher, batter, at_bat_number, pitch_number)
p[, idx := seq_len(.N), by = G]
prv <- p[, .(game_pk, pitcher, batter, pidx = idx, ppx = px, ppz = pz, pdx = dx, pdz = dz, psw = sw, pwh = wh, ptk = tk)]
cur <- p[, .(game_pk, pitcher, batter, idx, px, pz, dx, dz)]
games  <- unique(cur$game_pk)
chunks <- split(games, ceiling(seq_along(games) / 400))
rep_ct <- rbindlist(lapply(chunks, function(gs) {
  j <- prv[game_pk %in% gs][cur[game_pk %in% gs], on = .(game_pk, pitcher, batter, pidx < idx), nomatch = 0L, allow.cartesian = TRUE,
        .(game_pk, pitcher, batter, idx = i.idx,
          near = sqrt((i.dx - x.pdx)^2 + (i.dz - x.pdz)^2) < 3 & sqrt((i.px - x.ppx)^2 + (i.pz - x.ppz)^2) < 6,
          psw = x.psw, pwh = x.pwh, ptk = x.ptk)]
  j[near == TRUE, .(r_wh = sum(pwh), r_sw = sum(psw), r_tk = sum(ptk)), by = .(game_pk, pitcher, batter, idx)]
}))
p <- merge(p, rep_ct, by = c(G, "idx"), all.x = TRUE)
for (v in c("r_wh", "r_sw", "r_tk")) set(p, which(is.na(p[[v]])), v, 0)
p[, `:=`(wh1 = as.numeric(r_wh == 1), wh2 = as.numeric(r_wh >= 2), sw1 = as.numeric(r_sw == 1), sw2 = as.numeric(r_sw >= 2),
         tk1 = as.numeric(r_tk == 1), tk2 = as.numeric(r_tk >= 2))]
cat(sprintf("repeat shares: whiffed-same 1x %.4f 2x+ %.4f | swung-same 1x %.4f 2x+ %.4f | taken-same 1x %.4f 2x+ %.4f\n",
            mean(p$wh1), mean(p$wh2), mean(p$sw1), mean(p$sw2), mean(p$tk1), mean(p$tk2)))
cat(sprintf("PA recency coverage: has previous PA %.3f | has earlier PAs too %.3f\n", mean(p$has_pp), mean(p$has_ep)))

p[, `:=`(has_all = as.numeric(n_all > 0), has_pa = as.numeric(n_pa > 0), has_l1 = as.numeric(n_pa >= 1),
         has_sw = as.numeric(n_sw > 0), has_tk = as.numeric(n_tk > 0))]
fv <- grep("^dev_|^lag1_|^cen_", names(p), value = TRUE)
for (v in fv) set(p, which(is.na(p[[v]])), v, 0)
for (v in grep("_all$|^cen_|_wz$", fv, value = TRUE)) set(p, which(p$has_all == 0), v, 0)
for (v in grep("_pa$", fv, value = TRUE)) set(p, which(p$has_pa == 0), v, 0)
for (v in grep("_sw$", fv, value = TRUE)) set(p, which(p$has_sw == 0), v, 0)
for (v in grep("_tk$", fv, value = TRUE)) set(p, which(p$has_tk == 0), v, 0)
for (v in grep("_pp$", fv, value = TRUE)) set(p, which(p$has_pp == 0), v, 0)
for (v in grep("_ep$", fv, value = TRUE)) set(p, which(p$has_ep == 0), v, 0)
hv <- c("has_all", "has_pa", "has_l1", "has_sw", "has_tk", "has_pp", "has_ep", "wh1", "wh2", "sw1", "sw2", "tk1", "tk2")
feat <- p[, c(KEY, "px", "pz", "dx", "dz", fv, hv), with = FALSE]

# ---- within-PA champion residual (15a) ------------------------------------------------
r <- T$swing[, .(game_pk, at_bat_number, pitch_number, batter, r_sw = y - plogis(eta_champ))]
setorder(r, game_pk, batter, at_bat_number, pitch_number)
r[, `:=`(pa_sum = cumsum(r_sw) - r_sw, pa_n = seq_len(.N) - 1L), by = .(game_pk, batter, at_bat_number)]
r[, `:=`(pa_res = pa_sum / (pa_n + 3), has_pr = as.numeric(pa_n > 0))]
feat <- merge(merge(feat, r[, c(KEY, "pa_res", "has_pr"), with = FALSE], by = KEY, all.x = TRUE), pd, by = KEY, all.x = TRUE)
for (v in c("pa_res", "has_pr", "has_pdn")) set(feat, which(is.na(feat[[v]])), v, 0)
for (v in c("pdn_tun", "pdn_sep")) set(feat, which(is.na(feat[[v]])), v, median(feat[[v]], na.rm = TRUE))
fv <- c(fv, "pa_res", "pdn_tun", "pdn_sep")

te2 <- function(a, b, by, k = 6) sprintf("te(%s, %s, by = %s, k = c(%d, %d))", a, b, by, k, k)
ti2 <- function(a, b, by) sprintf("ti(%s, %s, by = %s, k = c(5, 5))", a, b, by)
BASE_SWING <- c(te2("dev_px_pa", "dev_pz_pa", "has_pa"), te2("dev_dx_pa", "dev_dz_pa", "has_pa"),
                te2("dev_px_all", "dev_pz_all", "has_all"), te2("dev_dx_all", "dev_dz_all", "has_all"),
                "s(dev_velo_pa, by = has_pa, k = 8)", "s(dev_velo_all, by = has_all, k = 8)",
                te2("lag1_px", "lag1_pz", "has_l1"), te2("lag1_dx", "lag1_dz", "has_l1"),
                te2("cen_px", "cen_pz", "has_all"), ti2("px", "dev_px_all", "has_all"), ti2("pz", "dev_pz_all", "has_all"),
                ti2("px", "dev_pz_all", "has_all"), ti2("pz", "dev_px_all", "has_all"),
                ti2("dx", "dev_dx_all", "has_all"), ti2("dz", "dev_dz_all", "has_all"),
                te2("dev_px_sw", "dev_pz_sw", "has_sw"), te2("dev_px_tk", "dev_pz_tk", "has_tk"),
                te2("dev_px_wz", "dev_pz_wz", "has_all"), te2("dev_dx_wz", "dev_dz_wz", "has_all"))
BLOCKS <- list(
  pa_resid   = "s(pa_res, by = has_pr, k = 8)",
  pdn        = te2("pdn_tun", "pdn_sep", "has_pdn"),
  pa_recency = c(te2("dev_px_pp", "dev_pz_pp", "has_pp"), te2("dev_dx_pp", "dev_dz_pp", "has_pp"),
                 te2("dev_px_ep", "dev_pz_ep", "has_ep"), te2("dev_dx_ep", "dev_dz_ep", "has_ep")),
  `repeat`   = "wh1 + wh2 + sw1 + sw2 + tk1 + tk2",
  zone_cloud = c(te2("dev_px_wz", "dev_pz_wz", "has_all"), te2("dev_dx_wz", "dev_dz_wz", "has_all")))
BASES <- list(swing = BASE_SWING, whiff = character(0))
CANDS <- list(swing = setdiff(names(BLOCKS), "zone_cloud"), whiff = names(BLOCKS))

SEL <- list(); FIN <- list()
for (stage in c("swing", "whiff")) {
  cat("\n====", stage, "====\n")
  sel <- readRDS(sprintf("data/processed/%s_baseline_repair_eta.rds", stage))[, c(KEY, "in_sel"), with = FALSE]
  t <- merge(merge(T[[stage]], feat, by = KEY), sel, by = KEY)
  stopifnot(nrow(t) >= 0.999 * nrow(T[[stage]]))
  for (v in c(fv, "px", "pz", "dx", "dz")) { q <- quantile(t[[v]][t$split != "test"], c(.005, .995)); set(t, j = v, value = pmin(pmax(t[[v]], q[1]), q[2])) }
  va <- t$split == "valid"
  BASE <- BASES[[stage]]
  fit_pred <- function(blocks, rows, save = NULL) {
    terms <- c(BASE, unlist(BLOCKS[blocks]))
    if (!length(terms)) return(t$eta_champ)
    fit <- bam(as.formula(paste("y ~ offset(eta_champ) +", paste(terms, collapse = " + "))), family = binomial,
               data = t[rows], discrete = TRUE)
    if (!is.null(save)) saveRDS(fit, save)
    as.numeric(predict(fit, t, type = "link"))
  }
  kept <- character(0); eta_base <- fit_pred(character(0), t$in_sel); eta_prev <- eta_base
  for (bl in CANDS[[stage]]) {
    t0 <- Sys.time(); eta_new <- fit_pred(c(kept, bl), t$in_sel)
    b <- bootstrap_ll_diff(t$y[va], plogis(eta_new[va]), plogis(eta_prev[va]), t$game_pk[va])
    keep <- b[[3]] < 0 || nzchar(Sys.getenv("FORCE"))
    cat(sprintf("[%s] + %-10s (valid): %.6f [%.6f, %.6f] -> %s  (%.1f min)\n", stage, bl, b[[1]], b[[2]], b[[3]],
                if (keep) "keep" else "drop", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    SEL[[paste(stage, bl)]] <- data.table(stage = stage, block = bl, diff_valid = b[[1]], ci_low = b[[2]], ci_high = b[[3]], kept = keep)
    if (keep) { kept <- c(kept, bl); eta_prev <- eta_new }
    fwrite(rbindlist(SEL), paste0("output/tables/parking_sweep_selection", sfx, ".csv"))
  }
  b <- bootstrap_ll_diff(t$y[va], plogis(eta_prev[va]), plogis(eta_base[va]), t$game_pk[va])
  cat(sprintf("[%s] kept {%s} vs base (valid): %.6f [%.6f, %.6f]\n", stage, paste(kept, collapse = ", "), b[[1]], b[[2]], b[[3]]))
  if (length(kept)) {
    save <- sprintf("models/seencloud/fit_%s_park%s.rds", stage, sfx)
    t[, eta_new := fit_pred(kept, t$split != "test", save)]
    t[, eta_b := fit_pred(character(0), t$split != "test")]
    te <- t[split == "test"]
    for (cmp in list(c("eta_b", "base"), c("eta_champ", "champion"))) {
      if (cmp[2] == "base" && !length(BASE)) next
      dv <- llv(te$y, te$eta_new) - llv(te$y, te[[cmp[1]]])
      bg <- bootstrap_ll_diff(te$y, plogis(te$eta_new), plogis(te[[cmp[1]]]), te$game_pk)
      tw <- pigeon_ci(dv, te$batter, te$pitcher, if (SMOKE) 200 else 2000)
      cat(sprintf("[%s] 2024 (%s) vs %s: %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n",
                  stage, paste(kept, collapse = "+"), cmp[2], mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
      FIN[[paste(stage, cmp[2])]] <- data.table(stage = stage, blocks = paste(kept, collapse = "+"), versus = cmp[2], n_2024 = nrow(te),
                                                diff = mean(dv), game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
    }
    fwrite(rbindlist(FIN), paste0("output/tables/parking_sweep_final", sfx, ".csv"))
    s <- summary(readRDS(save)); if (length(s$s.table)) print(round(s$s.table, 3))
    if ("repeat" %in% kept) print(round(s$p.table, 4))
  }
}
cat("Done.\n")
