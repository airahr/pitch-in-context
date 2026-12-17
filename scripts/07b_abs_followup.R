# 07b_abs_followup.R
# Follow-ups on the ABS comparison (06b).
#  Part 1 (no refit, seconds): full chi-sq table of every term by season,
#          including prev_foul, surprisal, dvelo and the other core terms that
#          06b's key-term filter dropped.
#  Part 2 (no refit, seconds): the 2026_final take model's prev_whiff chi-sq 209.
#          For taken pitches by previous outcome: called-strike rate of the
#          umpire's call and of the final call, challenge and overturn rates,
#          who challenged. If challenges after a whiff are unusual, the
#          final-call model picks that up as a "sequence" effect.
#  Part 3 (refit, about 1-1.5 h per season): which block of the swing-stage
#          sequence model shrank in 2026. Blocks added one at a time on the
#          same baseline (core -> +lag1 -> +nn -> +tf -> +pnn), for 2024, 2025,
#          2026; each step's gain on the season's held-out games.
#          Same 50/50 game split and seeds as 06b. Swing baselines cached in
#          data/processed/season_swing_eta_<yr>.rds.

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
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau

# ---- Part 1: every term ------------------------------------------------------------
all <- lapply(list.files("output/season", pattern = "\\.rds$", full.names = TRUE), readRDS)
chisq <- rbindlist(lapply(all, `[[`, "chisq"), fill = TRUE)
chisq[, term_s := sub("^(s|te)\\(([a-z_0-9]+)(,[^)]*)?\\)", "\\2", term)]
chisq[, term_s := sub(",.*$", "", term_s)]
wide <- dcast(chisq, stage + model + term_s ~ run, value.var = "chisq", fun.aggregate = function(x) if (length(x)) round(sum(x)) else NA_real_, fill = NA)
cat("==== Chi-sq of every term by season ====\n")
for (st in unique(wide$stage)) for (mo in unique(wide[stage == st, model])) {
  cat("\n--", st, "/", mo, "--\n"); print(wide[stage == st & model == mo, -(1:2)], nrows = 200)
}
fwrite(wide, "output/tables/season_chisq_all.csv")

# ---- Part 2: prev_whiff in the 2026 final-call take model --------------------------
cat("\n==== Taken pitches in 2026 by previous outcome ====\n")
d <- load_season(2026)
add_prev_outcome(d)
tk <- d[!is_swing & !is_hbp & (is_called_strike | is_ball)]
tk[, prev := fifelse(is.na(prev_out), "none", as.character(prev_out))]
desc <- tk[, .(n = .N,
               cs_umpire = mean(cs_ump), cs_final = mean(is_called_strike),
               challenge_rate = mean(challenged %in% TRUE),
               overturn_rate = mean(overturned %in% TRUE),
               share_changed = mean(cs_ump != is_called_strike),
               by_batter = mean(challenger %in% "batter" & challenged %in% TRUE),
               by_catcher = mean(challenger %in% "catcher" & challenged %in% TRUE)), by = prev][order(-n)]
num <- names(desc)[sapply(desc, is.numeric) & names(desc) != "n"]
desc[, (num) := lapply(.SD, round, 4), .SDcols = num]
print(desc)
cat("\nSame by count (two strikes vs not), previous pitch a whiff vs not:\n")
tk[, two_strikes := strikes == 2]
print(tk[, .(n = .N, cs_umpire = round(mean(cs_ump), 4), cs_final = round(mean(is_called_strike), 4),
             challenge_rate = round(mean(challenged %in% TRUE), 4)),
         by = .(two_strikes, after_whiff = prev == "whiff")][order(two_strikes, after_whiff)])
levels <- rbindlist(lapply(all, `[[`, "levels"), fill = TRUE)
cat("\nTake-stage level shifts after a whiff (logit, vs first pitch of the PA):\n")
print(dcast(levels[stage == "take" & prev == "whiff", .(rows, run, logit = round(logit, 3), se = round(se, 3))],
            rows ~ run, value.var = c("logit", "se")))
fwrite(desc, "output/tables/abs_takes_by_prev.csv")
rm(d, tk); invisible(gc())

# ---- Part 3: swing-stage blocks by season -------------------------------------------
steps <- list(core = "core", lag1 = c("core", "lag1"), nn = c("core", "lag1", "nn"),
              tf = c("core", "lag1", "nn", "tf"), pnn = c("core", "lag1", "nn", "tf", "pnn"))
blocks <- list()
for (yr in c(2024, 2025, 2026)) {
  f_out <- sprintf("output/season/blocks_swing_%d.rds", yr)
  if (file.exists(f_out)) { cat("Blocks", yr, "already done\n"); blocks[[as.character(yr)]] <- readRDS(f_out); next }
  t0 <- Sys.time(); cat("\n==== Swing blocks", yr, "====\n")
  d <- load_season(yr); add_season_features(d, tau_seq)
  m <- season_table(d, yr, "swing", tau_seq); rm(d); invisible(gc())
  f_eta <- sprintf("data/processed/season_swing_eta_%d.rds", yr)
  if (file.exists(f_eta)) m[, eta := readRDS(f_eta)] else {
    m[, eta := season_baseline(m, "swing", CORES)]; saveRDS(m$eta, f_eta)
  }
  clamp_seq_distances(m)
  tr <- m[split == "train"]; te <- m[split == "test"]
  p_prev <- plogis(te$eta); out <- list()
  for (k in names(steps)) {
    cat("  +", k, "\n")
    f <- fit_offset(seq_formula(steps[[k]]), tr)
    p <- as.numeric(predict(f, newdata = te, type = "response"))
    out[[k]] <- data.table(year = yr, block = k, ll_gain(te$y, p, p_prev, te$game_pk))
    p_prev <- p
  }
  res <- rbindlist(out); saveRDS(res, f_out); blocks[[as.character(yr)]] <- res
  print(res)
  cat(yr, "took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min\n")
  rm(m, tr, te); invisible(gc())
}
bl <- rbindlist(blocks)
bl[, block := factor(block, levels = names(steps))]
bl[, se := (ci_high - ci_low) / 3.92]
cat("\n==== Swing stage: gain of each block added in turn (negative = better) ====\n")
print(dcast(bl, block ~ year, value.var = "diff"))
chg <- bl[, .(change_2026 = diff[year == 2026] - diff[year == 2025],
              se_2026 = sqrt(se[year == 2026]^2 + se[year == 2025]^2),
              change_2025 = diff[year == 2025] - diff[year == 2024],
              se_2025 = sqrt(se[year == 2025]^2 + se[year == 2024]^2)), by = block]
chg[, `:=`(z_2026 = change_2026 / se_2026, z_2025 = change_2025 / se_2025)]
cat("\nChange of each block, 2025 -> 2026 vs 2024 -> 2025 (positive = smaller gain):\n"); print(chg)
fwrite(bl, "output/tables/abs_swing_blocks.csv"); fwrite(chg, "output/tables/abs_swing_blocks_change.csv")
cat("Done.\n")
