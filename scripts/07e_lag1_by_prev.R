# 07e_lag1_by_prev.R
# Where did the 2026 swing-stage lag1 (and nn) shrinkage come from? (07b part 3 follow-up)
# Hypothesis: calls learned within the PA lost value under ABS, so only the
# surfaces tied to umpire calls (previous pitch = ball / called strike, and the
# nn ball / cstr memories) should shrink in 2026; whiff / foul should not.
#  Part A (per season): fit core vs core+lag1 on the season's training games,
#         then split the held-out log-loss gain of lag1 by the previous pitch's
#         outcome (ball / called_strike / whiff / foul / none). The lag1
#         surfaces apply to disjoint rows, so the subgroup gain isolates each
#         surface. Game-cluster bootstrap CIs within each subgroup.
#  Part B (per season): nn surfaces overlap rows, so instead drop one nn
#         surface at a time from core+lag1+nn and measure the held-out loss
#         of dropping it (evaluated on all rows and on rows that have that
#         memory). Negative "diff" of the full model vs the dropped model
#         means the surface helps.
# Seasons 2024-2026, same 50/50 game splits and cached baselines as 06b/07b
# (data/processed/season_swing_eta_<yr>.rds). 6 offset fits per season,
# roughly 30-45 min per season on the Mac.
# Env: SMOKE=1 subsamples 150 games after the baseline is attached and skips
# all caching; YEARS="2024 2025" restricts the seasons.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/season_pipeline.R")

CORES <- 4
SMOKE <- nzchar(Sys.getenv("SMOKE"))
YEARS <- if (nzchar(Sys.getenv("YEARS"))) as.integer(strsplit(Sys.getenv("YEARS"), " ")[[1]]) else c(2024L, 2025L, 2026L)
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau

res_lag1 <- list(); res_nn <- list()
for (yr in YEARS) {
  f_out <- sprintf("output/season/lag1_split_%d.rds", yr)
  if (!SMOKE && file.exists(f_out)) {
    cat("lag1 split", yr, "already done\n")
    r <- readRDS(f_out); res_lag1[[as.character(yr)]] <- r$lag1; res_nn[[as.character(yr)]] <- r$nn
    next
  }
  t0 <- Sys.time(); cat("\n==== lag1 / nn split", yr, "====\n")
  d <- load_season(yr); add_season_features(d, tau_seq)
  m <- season_table(d, yr, "swing", tau_seq); rm(d); invisible(gc())
  f_eta <- sprintf("data/processed/season_swing_eta_%d.rds", yr)
  if (file.exists(f_eta)) m[, eta := readRDS(f_eta)] else {
    m[, eta := season_baseline(m, "swing", CORES)]; saveRDS(m$eta, f_eta)
  }
  clamp_seq_distances(m)
  if (SMOKE) { set.seed(1); m <- m[game_pk %in% sample(unique(game_pk), 150)] }
  tr <- m[split == "train"]; te <- m[split == "test"]
  rm(m); invisible(gc())

  # ---- Part A: lag1 gain by previous outcome ---------------------------------------
  cat("  fitting core and core+lag1\n")
  f_core <- fit_offset(seq_formula("core"), tr)
  f_lag1 <- fit_offset(seq_formula(c("core", "lag1")), tr)
  p_core <- as.numeric(predict(f_core, newdata = te, type = "response"))
  p_lag1 <- as.numeric(predict(f_lag1, newdata = te, type = "response"))
  a <- rbindlist(lapply(c("all", PREV_OUTS, "none"), function(grp) {
    i <- if (grp == "all") rep(TRUE, nrow(te)) else te$prev_out == grp
    data.table(year = yr, group = grp, n = sum(i),
               ll_gain(te$y[i], p_lag1[i], p_core[i], te$game_pk[i]))
  }))
  print(a)

  # ---- Part B: drop one nn surface at a time ---------------------------------------
  cat("  fitting core+lag1+nn and the three drop-one models\n")
  f_nn <- fit_offset(seq_formula(c("core", "lag1", "nn")), tr)
  p_nn <- as.numeric(predict(f_nn, newdata = te, type = "response"))
  b <- rbindlist(lapply(OUT3, function(o) {
    f_drop <- fit_offset(seq_formula(c("core", "lag1"), extra = mem_terms("nn", setdiff(OUT3, o))), tr)
    p_drop <- as.numeric(predict(f_drop, newdata = te, type = "response"))
    has <- te[[paste0("has_nn_", o)]] == 1
    rbind(data.table(year = yr, surface = o, rows = "all", n = nrow(te),
                     ll_gain(te$y, p_nn, p_drop, te$game_pk)),
          data.table(year = yr, surface = o, rows = "has_memory", n = sum(has),
                     ll_gain(te$y[has], p_nn[has], p_drop[has], te$game_pk[has])))
  }))
  b <- rbind(b, data.table(year = yr, surface = "nn_block", rows = "all", n = nrow(te),
                           ll_gain(te$y, p_nn, p_lag1, te$game_pk)))
  print(b)

  if (!SMOKE) saveRDS(list(lag1 = a, nn = b), f_out)
  res_lag1[[as.character(yr)]] <- a; res_nn[[as.character(yr)]] <- b
  cat(yr, "took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min\n")
  rm(tr, te, f_core, f_lag1, f_nn, p_core, p_lag1, p_nn); invisible(gc())
}

# ---- Changes across seasons ---------------------------------------------------------
al <- rbindlist(res_lag1); bn <- rbindlist(res_nn)
al[, se := (ci_high - ci_low) / 3.92]; bn[, se := (ci_high - ci_low) / 3.92]
cat("\n==== lag1 gain by previous outcome (negative = lag1 helps) ====\n")
print(dcast(al, group ~ year, value.var = "diff"))
cat("\n==== nn surface contributions, drop-one (negative = surface helps) ====\n")
print(dcast(bn, surface + rows ~ year, value.var = "diff"))
if (all(c("2024", "2025", "2026") %in% names(res_lag1))) {
  chg <- function(x, by) x[, .(change_2026 = diff[year == 2026] - diff[year == 2025],
                               se_2026 = sqrt(se[year == 2026]^2 + se[year == 2025]^2),
                               change_2025 = diff[year == 2025] - diff[year == 2024],
                               se_2025 = sqrt(se[year == 2025]^2 + se[year == 2024]^2)), by = by]
  ca <- chg(al, "group");            ca[, `:=`(z_2026 = change_2026 / se_2026, z_2025 = change_2025 / se_2025)]
  cb <- chg(bn, c("surface", "rows")); cb[, `:=`(z_2026 = change_2026 / se_2026, z_2025 = change_2025 / se_2025)]
  cat("\nChange 2025 -> 2026 vs 2024 -> 2025 (positive = smaller gain):\n")
  print(ca); print(cb)
  if (!SMOKE) {
    fwrite(al, "output/tables/abs_lag1_by_prev.csv")
    fwrite(ca, "output/tables/abs_lag1_by_prev_change.csv")
    fwrite(bn, "output/tables/abs_nn_dropone.csv")
    fwrite(cb, "output/tables/abs_nn_dropone_change.csv")
  }
}
cat("Done.\n")
