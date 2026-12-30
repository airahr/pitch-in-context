# 23e_noleak_stack.R
# What: swing stack r5 = the r4 formula (champion + seen-cloud layer) refitted on the
#   leak-free baseline (23a-23d: zone bounds = batter-season medians).
# Why: Savant's per-pitch sz_top / sz_bot depend on whether the batter swung
#   (scripts/_zone_leak_check.R); the r2-r4 swing baselines read that through the
#   absolute-height block. Baseline spec and blocks came out identical in 23b-23d.
# How:
#   1. r4 table; the only feature that used the current pitch's zone bounds is the
#      remembered-pitch height nn_mzn_<class>: recomputed with the median bounds.
#      (Known limit: the swungz / swungc class of a remembered pitch still uses that
#      pitch's own Savant zone; it is a past outcome, not information on the current y.)
#   2. champion without the layer on the new eta_G -> running PA residual pa_res
#      recomputed against it (it was still relative to the r2 champion).
#   3. joint fit (champion + layer) on 2023, scored on 2024. 2025 is not read.
# Output: models/champion/fit_swing_r5.rds, final_tab_swing_r5.rds, output/tables/stack_r5.csv
# Runtime: two bam fits on ~710k rows, ~2-3 h. SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/champion.R")
source("R/seencloud.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
KEY   <- CHAMPION$key
llv <- function(y, e) log1p(exp(e)) - y * e
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}

t <- readRDS("models/champion/final_tab_swing_r4.rds")
n0 <- nrow(t)
b <- readRDS("data/processed/swing_baseline_repair3_z_eta.rds")[, c(KEY, "eta_G"), with = FALSE]
setnames(b, "eta_G", "eta_G_z")
t <- merge(t, b, by = KEY); rm(b)
z <- readRDS("data/processed/pitches_zfix.rds")[, c(KEY, "sz_top", "sz_bot"), with = FALSE]
setnames(z, c("sz_top", "sz_bot"), c("top_z", "bot_z"))
t <- merge(t, z, by = KEY); rm(z); invisible(gc())
cat("rows", nrow(t), "of", n0, "\n"); stopifnot(nrow(t) == n0, !anyNA(t$top_z))
setnames(t, c("eta_G", "eta_champ"), c("eta_G_r4", "eta_champ_r4"))
t[, `:=`(eta = eta_G_z, eta_G = eta_G_z)]
if (SMOKE) { set.seed(1); t <- t[game_pk %in% sample(unique(game_pk), 300)] }
tr <- t$split != "test"

## 1. remembered-pitch height with the median zone bounds
for (o in CHAMPION$loc_classes$swing) {
  h <- paste0("has_nn_", o); mz <- paste0("nn_mzn_", o)
  old <- t[[mz]]
  v <- fifelse(t[[h]] == 1, (t$plate_z - t[[paste0("nn_dzp_", o)]] / 12 - t$bot_z) / (t$top_z - t$bot_z), 0)
  q <- quantile(v[tr & t[[h]] == 1], c(.005, .995))
  set(t, j = mz, value = fifelse(t[[h]] == 1, pmin(pmax(v, q[1]), q[2]), 0))
  cat(sprintf("%s: cor old/new %.4f, sd of change %.4f\n", mz, cor(old[t[[h]] == 1], t[[mz]][t[[h]] == 1]), sd((old - t[[mz]])[t[[h]] == 1])))
}

## 2. champion without the layer -> running PA residual
f0 <- sprintf("models/champion/fit_swing_r5base%s.rds", sfx)
if (file.exists(f0)) { cat("base fit cached\n"); fit0 <- readRDS(f0) } else {
  cat("fitting champion (no layer) on", sum(tr), "rows\n"); t0 <- Sys.time()
  fit0 <- fit_offset(champion_formula("swing"), t[tr])
  cat(sprintf("  took %.0f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  saveRDS(fit0, f0)
}
t[, eta_c0 := as.numeric(predict(fit0, t, type = "link"))]; rm(fit0); invisible(gc())
setorder(t, game_pk, batter, at_bat_number, pitch_number)
t[, r_sw := y - plogis(eta_c0)]
t[, `:=`(pa_sum = cumsum(r_sw) - r_sw, pa_n = seq_len(.N) - 1L), by = .(game_pk, batter, at_bat_number)]
old <- t$pa_res
t[, `:=`(pa_res = pa_sum / (pa_n + 3), has_pr = as.numeric(pa_n > 0))]
tr <- t$split != "test"
q <- quantile(t$pa_res[tr], c(.005, .995)); t[, pa_res := pmin(pmax(pa_res, q[1]), q[2])]
cat(sprintf("pa_res: cor old/new %.4f\n", cor(old, t$pa_res)))
t[, c("r_sw", "pa_sum", "pa_n") := NULL]

## 3. joint fit
f1 <- sprintf("models/champion/fit_swing_r5%s.rds", sfx)
if (file.exists(f1)) { cat("joint fit cached\n"); fit <- readRDS(f1) } else {
  cat("fitting joint model on", sum(tr), "rows\n"); t0 <- Sys.time()
  fit <- fit_offset(champion_formula("swing", layer = TRUE), t[tr])
  cat(sprintf("  took %.0f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  saveRDS(fit, f1)
}
t[, eta_champ := as.numeric(predict(fit, t, type = "link"))]

x <- t[split == "test"]; RES <- list()
cmp <- function(a, b, what) {
  dv <- llv(x$y, x[[a]]) - llv(x$y, x[[b]])
  bg <- bootstrap_ll_diff(x$y, plogis(x[[a]]), plogis(x[[b]]), x$game_pk)
  tw <- pigeon_ci(dv, x$batter, x$pitcher, if (SMOKE) 200 else 2000)
  cat(sprintf("[swing] 2024 %-34s %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n", what, mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  RES[[length(RES) + 1]] <<- data.table(what = what, n = nrow(x), diff = mean(dv), game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
}
cmp("eta_champ", "eta_G", "r5 sequence effect (leak-free)")
cmp("eta_c0", "eta_G", "r5 champion only, no layer")
cmp("eta_champ", "eta_c0", "r5 layer on top of champion")
cmp("eta_champ_r4", "eta_G_r4", "r4 sequence effect (leaky base)")
cmp("eta_G", "eta_G_r4", "baseline r5 vs r4")
cmp("eta_champ", "eta_champ_r4", "stack r5 vs r4")
cat(sprintf("[swing] 2024 log loss: baseline r4 %.6f | baseline r5 %.6f | stack r4 %.6f | stack r5 %.6f\n",
            mean(llv(x$y, x$eta_G_r4)), mean(llv(x$y, x$eta_G)), mean(llv(x$y, x$eta_champ_r4)), mean(llv(x$y, x$eta_champ))))
fwrite(rbindlist(RES), paste0("output/tables/stack_r5", sfx, ".csv"))
s1 <- summary(fit)$s.table; s0 <- summary(champion_fit("swing", "r4"))$s.table
chi <- data.table(term = rownames(s1), chi_r4 = round(s0[rownames(s1), "Chi.sq"], 1), chi_r5 = round(s1[, "Chi.sq"], 1))
chi[, ratio := round(chi_r5 / chi_r4, 2)]
cat("terms whose chi-sq moved most (r5 / r4):\n"); print(chi[chi_r4 > 30][order(ratio)][c(1:8, (.N - 5):.N)])
fwrite(chi, paste0("output/tables/stack_r5_terms", sfx, ".csv"))
if (!SMOKE) saveRDS(t, "models/champion/final_tab_swing_r5.rds")
cat("Done.\n")
