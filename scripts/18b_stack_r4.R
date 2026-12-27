# 18b_stack_r4.R
# Stack r4 candidate (swing only): the r3 champion formula refitted on the round-3
# repaired baseline (13f: three-way location x movement and projected location x
# late break smooths; GAM only). Contact kept no block in 13f, so its stack is unchanged.
# Why: a better baseline can take back part of what the sequence layer was standing in
# for (as r1 and r2 did), so the stack gain and the sequence effect must be re-measured.
# Fit: 2023 train + valid, champion_formula("swing", layer = TRUE), offset = round-3 eta_G.
# Sequence features are the r3 table's as they stand; pa_res (running residual within the
# plate appearance) is still the one computed against the r2 champion.
# Scored once on 2024: r4 vs r3 (game + two-way CI), baseline r3 vs r2, sequence effect.
# 2025 is not read. Output: models/champion/fit_swing_r4.rds, final_tab_swing_r4.rds,
# output/tables/stack_r4.csv. Runtime ~2.5 h. SMOKE=1: 300 games.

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

t <- readRDS("models/champion/final_tab_swing_r3.rds")
b <- readRDS("data/processed/swing_baseline_repair3_eta.rds")[, c(KEY, "eta_G"), with = FALSE]
setnames(b, "eta_G", "eta_G_r4")
n0 <- nrow(t); t <- merge(t, b, by = KEY); stopifnot(nrow(t) == n0); rm(b)
setnames(t, c("eta", "eta_G", "eta_champ"), c("eta_r3base", "eta_G_r3", "eta_champ_r3"))
t[, `:=`(eta = eta_G_r4, eta_G = eta_G_r4)]
if (SMOKE) { set.seed(1); t <- t[game_pk %in% sample(unique(game_pk), 300)] }

f_fit <- sprintf("models/champion/fit_swing_r4%s.rds", sfx)
if (file.exists(f_fit)) { cat("fit cached\n"); fit <- readRDS(f_fit) } else {
  cat("fitting on", t[split != "test", .N], "rows\n"); t0 <- Sys.time()
  fit <- fit_offset(champion_formula("swing", layer = TRUE), t[split != "test"])
  cat(sprintf("  took %.0f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  saveRDS(fit, f_fit)
}
t[, eta_champ := as.numeric(predict(fit, t, type = "link"))]
x <- t[split == "test"]; RES <- list()
cmp <- function(a, b, what) {
  dv <- llv(x$y, x[[a]]) - llv(x$y, x[[b]])
  bg <- bootstrap_ll_diff(x$y, plogis(x[[a]]), plogis(x[[b]]), x$game_pk)
  tw <- pigeon_ci(dv, x$batter, x$pitcher, if (SMOKE) 200 else 2000)
  cat(sprintf("[swing] 2024 %-26s %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n", what, mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  RES[[length(RES) + 1]] <<- data.table(what = what, n = nrow(x), diff = mean(dv), game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
}
cmp("eta_champ", "eta_champ_r3", "r4 vs r3 (full stack)")
cmp("eta_G", "eta_G_r3", "baseline r4 vs r3")
cmp("eta_champ_r3", "eta_G_r3", "r3 sequence effect")
cmp("eta_champ", "eta_G", "r4 sequence effect")
cat(sprintf("[swing] 2024 log loss: baseline r3 %.6f | baseline r4 %.6f | stack r3 %.6f | stack r4 %.6f\n",
            mean(llv(x$y, x$eta_G_r3)), mean(llv(x$y, x$eta_G)), mean(llv(x$y, x$eta_champ_r3)), mean(llv(x$y, x$eta_champ))))
fwrite(rbindlist(RES), paste0("output/tables/stack_r4", sfx, ".csv"))
if (!SMOKE) saveRDS(t, "models/champion/final_tab_swing_r4.rds")
cat("Done.\n")
