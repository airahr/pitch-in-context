# 16b_cloud_interactions.R
# Which interaction carries the sequence residual? (swing first, whiff alongside)
# Why: with the same "cloud of pitches seen" summaries, boosted trees recover -0.003 of
# the probe's gain but the additive surfaces of 16a only -0.0004. So the effect of the
# cloud depends on something else. Candidates, each judged on top of the previous keepers
# (base = r2 champion + the 16a blocks, refitted here on the selection half):
#   A cnt_cloud   game-level cloud deviation surfaces split by count group
#                 (balls 0 / 1 / 2+  x  two strikes no / yes = 6 groups)
#   B cnt_lag1    lag-1 difference vector surfaces split by the same 6 groups
#   C n_cloud     cloud deviation split by how many pitches were seen (1 / 2-3 / 4+)
#   D loc_cloud   centroid main surface + ti(current position, deviation) terms
#                 (ti only, so the current-position direction is not spanned: T3c lesson)
#   E out_cloud   separate centroids of swung-at pitches and of taken pitches
# Weighted centroids (user question 2026-12-23: should the "centre of what was seen" weight
# recent pitches more and far-out-of-zone pitches less? but waste pitches can be deliberate):
#   F rec_cloud   recency-weighted centroid, weight 0.85^(pitches ago) (08c's lambda)
#   G zone_cloud  zone-weighted centroid, weight exp(-distance outside the zone / 6 in)
#   H zone_split  separate centroids of in-zone and out-of-zone pitches (lets the data set
#                 the relative weight instead of fixing it)
#   I waste_cloud centroid of out-of-zone pitches thrown with two strikes and <= 1 ball
#                 (the deliberate waste / set-up pitch), with its own indicator
# F-I are judged incrementally like A-E, and F, G also head-to-head as a REPLACEMENT for
# the unweighted game-level centroid in the base (does weighting beat equal weights?).
# Protocol as 16a: fit on the 2023 selection half, judge on 2023 valid (keep iff the
# game-bootstrap CI excludes 0), final fit on all 2023, one 2024 score. No 2025 data.
# Output: output/tables/cloud_inter_{selection,final}.csv, models/seencloud/fit_<stage>_inter.rds
# Runtime ~2 h (single process). SMOKE=1: 300 games.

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
if (SMOKE) { set.seed(1); g <- sample(unique(T$swing$game_pk), 300); T <- lapply(T, function(x) x[game_pk %in% g]); p <- p[game_pk %in% g] }

setorder(p, game_pk, pitcher, batter, at_bat_number, pitch_number)
G <- c("game_pk", "pitcher", "batter")
p[, sw := as.numeric(out %in% 2:4)][, tk := as.numeric(out %in% 0:1)]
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
LAM <- 0.85
ewm_prev <- function(x, lam) {                        # weighted mean of earlier values, weight lam^(i-j-1)
  s <- stats::filter(x, lam, method = "recursive"); w <- stats::filter(rep(1, length(x)), lam, method = "recursive")
  out <- c(NA, (s / w)[-length(x)]); as.numeric(out)
}
p[, d_out := sqrt(pmax(abs(px) - 10, 0)^2 + (pmax(pzn - 1, -pzn, 0) * 24)^2)]   # inches outside the zone (approx.)
p[, `:=`(wz = exp(-d_out / 6), inz = as.numeric(d_out == 0), ooz = as.numeric(d_out > 0),
         wst = as.numeric(d_out > 2 & strikes == 2 & balls <= 1))]
p[, `:=`(n_in = cumsum(inz) - inz, n_oz = cumsum(ooz) - ooz, n_ws = cumsum(wst) - wst), by = G]
for (v in c("px", "pz", "dx", "dz")) {
  p[, (paste0("dev_", v, "_rec")) := get(v) - ewm_prev(get(v), LAM), by = G]
  p[, (paste0("dev_", v, "_wz")) := get(v) - (cumsum(get(v) * wz) - get(v) * wz) / pmax(cumsum(wz) - wz, 1e-9), by = G]
  p[, (paste0("dev_", v, "_in")) := get(v) - (cumsum(get(v) * inz) - get(v) * inz) / pmax(n_in, 1), by = G]
  p[, (paste0("dev_", v, "_oz")) := get(v) - (cumsum(get(v) * ooz) - get(v) * ooz) / pmax(n_oz, 1), by = G]
  p[, (paste0("dev_", v, "_ws")) := get(v) - (cumsum(get(v) * wst) - get(v) * wst) / pmax(n_ws, 1), by = G]
}
p[, `:=`(has_in = as.numeric(n_in > 0), has_oz = as.numeric(n_oz > 0), has_ws = as.numeric(n_ws > 0))]
cat(sprintf("in-zone share %.3f | waste (2S, <=1B, >2in out) share %.3f | has_ws %.3f\n", mean(p$inz), mean(p$wst), mean(p$has_ws)))
p[, `:=`(has_all = as.numeric(n_all > 0), has_pa = as.numeric(n_pa > 0), has_l1 = as.numeric(n_pa >= 1),
         has_sw = as.numeric(n_sw > 0), has_tk = as.numeric(n_tk > 0))]
p[, cg := (pmin(balls, 2L)) * 2L + as.integer(strikes == 2) + 1L]            # 1..6
p[, ng := fifelse(n_all <= 1, 1L, fifelse(n_all <= 3, 2L, 3L))]
for (k in 1:6) p[, (paste0("ca", k)) := has_all * (cg == k)][, (paste0("cl", k)) := has_l1 * (cg == k)]
for (k in 1:3) p[, (paste0("na", k)) := has_all * (ng == k)]
fv <- grep("^dev_|^lag1_|^cen_", names(p), value = TRUE)
for (v in fv) set(p, which(is.na(p[[v]])), v, 0)
for (v in grep("_all$|^cen_", fv, value = TRUE)) set(p, which(p$has_all == 0), v, 0)
for (v in grep("_pa$", fv, value = TRUE)) set(p, which(p$has_pa == 0), v, 0)
for (v in grep("_sw$", fv, value = TRUE)) set(p, which(p$has_sw == 0), v, 0)
for (v in grep("_tk$", fv, value = TRUE)) set(p, which(p$has_tk == 0), v, 0)
for (v in grep("_rec$|_wz$", fv, value = TRUE)) set(p, which(p$has_all == 0), v, 0)
for (sf in c("in", "oz", "ws")) for (v in grep(paste0("_", sf, "$"), fv, value = TRUE)) set(p, which(p[[paste0("has_", sf)]] == 0), v, 0)
hv <- c("has_all", "has_pa", "has_l1", "has_sw", "has_tk", "has_in", "has_oz", "has_ws", paste0("ca", 1:6), paste0("cl", 1:6), paste0("na", 1:3))
feat <- p[, c(KEY, "px", "pz", "dx", "dz", fv, hv), with = FALSE]
cat("count group shares (has_all = 1):", round(colMeans(p[has_all == 1, paste0("ca", 1:6), with = FALSE]), 3), "\n")

te2 <- function(a, b, by, k = 6) sprintf("te(%s, %s, by = %s, k = c(%d, %d))", a, b, by, k, k)
ti2 <- function(a, b, by) sprintf("ti(%s, %s, by = %s, k = c(5, 5))", a, b, by)
BASE <- c(te2("dev_px_pa", "dev_pz_pa", "has_pa"), te2("dev_dx_pa", "dev_dz_pa", "has_pa"),
          te2("dev_px_all", "dev_pz_all", "has_all"), te2("dev_dx_all", "dev_dz_all", "has_all"),
          "s(dev_velo_pa, by = has_pa, k = 8)", "s(dev_velo_all, by = has_all, k = 8)",
          te2("lag1_px", "lag1_pz", "has_l1"), te2("lag1_dx", "lag1_dz", "has_l1"))
BLOCKS <- list(
  cnt_cloud = unlist(lapply(2:6, function(k) c(te2("dev_px_all", "dev_pz_all", paste0("ca", k), 5), te2("dev_dx_all", "dev_dz_all", paste0("ca", k), 5)))),
  cnt_lag1  = unlist(lapply(2:6, function(k) c(te2("lag1_px", "lag1_pz", paste0("cl", k), 5), te2("lag1_dx", "lag1_dz", paste0("cl", k), 5)))),
  n_cloud   = unlist(lapply(2:3, function(k) c(te2("dev_px_all", "dev_pz_all", paste0("na", k), 5), te2("dev_dx_all", "dev_dz_all", paste0("na", k), 5)))),
  loc_cloud = c(te2("cen_px", "cen_pz", "has_all"), ti2("px", "dev_px_all", "has_all"), ti2("pz", "dev_pz_all", "has_all"),
                ti2("px", "dev_pz_all", "has_all"), ti2("pz", "dev_px_all", "has_all"),
                ti2("dx", "dev_dx_all", "has_all"), ti2("dz", "dev_dz_all", "has_all")),
  out_cloud = c(te2("dev_px_sw", "dev_pz_sw", "has_sw"), te2("dev_px_tk", "dev_pz_tk", "has_tk")),
  rec_cloud = c(te2("dev_px_rec", "dev_pz_rec", "has_all"), te2("dev_dx_rec", "dev_dz_rec", "has_all")),
  zone_cloud = c(te2("dev_px_wz", "dev_pz_wz", "has_all"), te2("dev_dx_wz", "dev_dz_wz", "has_all")),
  zone_split = c(te2("dev_px_in", "dev_pz_in", "has_in"), te2("dev_dx_in", "dev_dz_in", "has_in"),
                 te2("dev_px_oz", "dev_pz_oz", "has_oz"), te2("dev_dx_oz", "dev_dz_oz", "has_oz")),
  waste_cloud = c(te2("dev_px_ws", "dev_pz_ws", "has_ws"), te2("dev_dx_ws", "dev_dz_ws", "has_ws")))
# replacement head-to-head: the unweighted game-level centroid in BASE swapped for a weighted one
swap_base <- function(sfx2) sub("_all, ", paste0("_", sfx2, ", "), sub("_all, by", paste0("_", sfx2, ", by"), BASE[3:4]))
SEL <- list(); FIN <- list()
for (stage in c("swing", "whiff")) {
  cat("\n====", stage, "====\n")
  sel <- readRDS(sprintf("data/processed/%s_baseline_repair_eta.rds", stage))[, c(KEY, "in_sel"), with = FALSE]
  t <- merge(merge(T[[stage]], feat, by = KEY), sel, by = KEY)
  stopifnot(nrow(t) >= 0.999 * nrow(T[[stage]]))
  for (v in c(fv, "px", "pz", "dx", "dz")) { q <- quantile(t[[v]][t$split != "test"], c(.005, .995)); set(t, j = v, value = pmin(pmax(t[[v]], q[1]), q[2])) }
  va <- t$split == "valid"
  fit_pred <- function(blocks, rows, save = NULL) {
    fit <- bam(as.formula(paste("y ~ offset(eta_champ) +", paste(c(BASE, unlist(BLOCKS[blocks])), collapse = " + "))), family = binomial,
               data = t[rows], discrete = TRUE)
    if (!is.null(save)) saveRDS(fit, save)
    as.numeric(predict(fit, t, type = "link"))
  }
  kept <- character(0); eta_base <- fit_pred(character(0), t$in_sel); eta_prev <- eta_base
  b <- bootstrap_ll_diff(t$y[va], plogis(eta_base[va]), plogis(t$eta_champ[va]), t$game_pk[va])
  cat(sprintf("[%s] base (16a blocks) vs champion (valid): %.6f [%.6f, %.6f]\n", stage, b[[1]], b[[2]], b[[3]]))
  for (bl in names(BLOCKS)) {
    t0 <- Sys.time(); eta_new <- fit_pred(c(kept, bl), t$in_sel)
    b <- bootstrap_ll_diff(t$y[va], plogis(eta_new[va]), plogis(eta_prev[va]), t$game_pk[va])
    keep <- b[[3]] < 0 || nzchar(Sys.getenv("FORCE"))
    cat(sprintf("[%s] + %-10s (valid): %.6f [%.6f, %.6f] -> %s  (%.1f min)\n", stage, bl, b[[1]], b[[2]], b[[3]],
                if (keep) "keep" else "drop", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    SEL[[paste(stage, bl)]] <- data.table(stage = stage, block = bl, diff_valid = b[[1]], ci_low = b[[2]], ci_high = b[[3]], kept = keep)
    if (keep) { kept <- c(kept, bl); eta_prev <- eta_new }
    fwrite(rbindlist(SEL), paste0("output/tables/cloud_inter_selection", sfx, ".csv"))
  }
  for (sf in c("rec", "wz")) {
    f2 <- paste("y ~ offset(eta_champ) +", paste(c(BASE[-(3:4)], swap_base(sf)), collapse = " + "))
    fit2 <- bam(as.formula(f2), family = binomial, data = t[t$in_sel], discrete = TRUE)
    e2 <- as.numeric(predict(fit2, t, type = "link"))
    b <- bootstrap_ll_diff(t$y[va], plogis(e2[va]), plogis(eta_base[va]), t$game_pk[va])
    cat(sprintf("[%s] base with %s-weighted centroid INSTEAD of equal weights (valid): %.6f [%.6f, %.6f]\n", stage, sf, b[[1]], b[[2]], b[[3]]))
    SEL[[paste(stage, "swap", sf)]] <- data.table(stage = stage, block = paste0("swap_", sf), diff_valid = b[[1]], ci_low = b[[2]], ci_high = b[[3]], kept = NA)
  }
  fwrite(rbindlist(SEL), paste0("output/tables/cloud_inter_selection", sfx, ".csv"))
  b <- bootstrap_ll_diff(t$y[va], plogis(eta_prev[va]), plogis(eta_base[va]), t$game_pk[va])
  cat(sprintf("[%s] kept {%s} vs base (valid): %.6f [%.6f, %.6f]\n", stage, paste(kept, collapse = ", "), b[[1]], b[[2]], b[[3]]))
  if (length(kept)) {
    save <- sprintf("models/seencloud/fit_%s_inter%s.rds", stage, sfx)
    t[, eta_new := fit_pred(kept, t$split != "test", save)]
    t[, eta_b := fit_pred(character(0), t$split != "test")]
    te <- t[split == "test"]
    for (cmp in list(c("eta_b", "base"), c("eta_champ", "champion"))) {
      dv <- llv(te$y, te$eta_new) - llv(te$y, te[[cmp[1]]])
      bg <- bootstrap_ll_diff(te$y, plogis(te$eta_new), plogis(te[[cmp[1]]]), te$game_pk)
      tw <- pigeon_ci(dv, te$batter, te$pitcher, if (SMOKE) 200 else 2000)
      cat(sprintf("[%s] 2024 (%s) vs %s: %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n",
                  stage, paste(kept, collapse = "+"), cmp[2], mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
      FIN[[paste(stage, cmp[2])]] <- data.table(stage = stage, blocks = paste(kept, collapse = "+"), versus = cmp[2], n_2024 = nrow(te),
                                                diff = mean(dv), game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
    }
    fwrite(rbindlist(FIN), paste0("output/tables/cloud_inter_final", sfx, ".csv"))
    print(round(summary(readRDS(save))$s.table, 3))
    if (!SMOKE) saveRDS(t[, c(KEY, "eta_new"), with = FALSE], sprintf("models/seencloud/eta_%s_inter.rds", stage))
  }
}
cat("Done.\n")
