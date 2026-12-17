# 04a_whiff_baseline.R
# Baseline for the whiff stage: P(miss | swing), context only, no sequence terms.
# Same design as 02c (swing stage):
#   - swings only; y = 1 if the swing missed (swinging strike), 0 if contact
#     (foul, foul tip or ball in play); bunts excluded
#   - fitted in 4 hand groups in parallel
#   - choices (E vs F, decision time tau) on held-out 2023 games
#   - one evaluation on 2024
#   - saves the baseline score for every swing, for the offset sequence scripts
# Models (same formulas as 02c):
#   E  actual location x movement interactions
#   F  projected location at the decision point x late break
# Run from Terminal.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")

CORES <- 4
d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d, stage = "whiff")
rm(d); invisible(gc())
print(m[, .N, by = .(split, in_sel)][order(split)])
cat("Whiff rate per swing: 2023", round(m[game_year == 2023, mean(y)], 4),
    " 2024", round(m[game_year == 2024, mean(y)], 4), "\n")

forms <- swing_formulas()
sel   <- m$in_sel
valid <- m$split == "valid"

# ---- 1. Selection on held-out 2023 games ----------------------------------
tau_grid <- c(0.15, 0.20, 0.25, 0.30)
valid_ll <- c()
for (tau in tau_grid) {
  cat("Selection F, tau =", tau, "\n")
  set_projection(m, tau)
  eta <- fit_by_group(m, forms$F, sel, valid, CORES)
  valid_ll[paste0("F_tau", tau)] <- log_loss(m$y[valid], plogis(eta))
}
cat("Selection E\n")
eta <- fit_by_group(m, forms$E, sel, valid, CORES)
valid_ll["E"] <- log_loss(m$y[valid], plogis(eta))
cat("\nValidation log loss (held-out 2023 games):\n"); print(round(valid_ll, 6))
best_tau <- tau_grid[which.min(valid_ll[paste0("F_tau", tau_grid)])]
best     <- names(valid_ll)[which.min(valid_ll)]
cat("Best on validation:", best, "| best tau for F:", best_tau, "\n")
dir.create("output/tables", showWarnings = FALSE, recursive = TRUE)
fwrite(data.table(model = names(valid_ll), valid_log_loss = valid_ll),
       "output/tables/whiff_baseline_validation.csv")

# ---- 2. Final fits on all 2023; predict every swing -----------------------
set_projection(m, best_tau)
train23  <- m$game_year == 2023
all_rows <- rep(TRUE, nrow(m))
dir.create("models", showWarnings = FALSE)
cat("Final E\n"); m[, eta_E := fit_by_group(m, forms$E, train23, all_rows, CORES, "models/whiff_E")]
cat("Final F\n"); m[, eta_F := fit_by_group(m, forms$F, train23, all_rows, CORES, "models/whiff_F")]

# ---- 3. One evaluation on 2024 --------------------------------------------
key  <- c("game_pk", "at_bat_number", "pitch_number")
test <- m[split == "test"]
tr   <- m[game_year == 2023]
p_const <- rep(mean(tr$y), nrow(test))
p_count <- predict(glm(y ~ count_state, family = binomial, data = tr), newdata = test, type = "response")
p_E <- plogis(test$eta_E); p_F <- plogis(test$eta_F)

scores <- score_table(test$y, list(constant = p_const, count_only = p_count, E = p_E, F = p_F))
ci <- rbindlist(list(
  data.table(comparison = "E_vs_count", t(bootstrap_ll_diff(test$y, p_E, p_count, test$game_pk))),
  data.table(comparison = "F_vs_count", t(bootstrap_ll_diff(test$y, p_F, p_count, test$game_pk))),
  data.table(comparison = "F_vs_E",     t(bootstrap_ll_diff(test$y, p_F, p_E, test$game_pk)))
))
setnames(ci, c("comparison", "diff", "ci_low", "ci_high"))
print(scores); print(ci)
cat("\nCalibration E:\n"); print(calibration_table(test$y, p_E))
cat("\nCalibration F:\n"); print(calibration_table(test$y, p_F))

fwrite(scores, "output/tables/whiff_baseline_scores.csv")
fwrite(ci,     "output/tables/whiff_baseline_ci.csv")
saveRDS(m[, c(key, "split", "hand_group", "y", "eta_E", "eta_F"), with = FALSE],
        "data/processed/whiff_baseline_eta.rds")
saveRDS(list(best_tau = best_tau, best_model = best, validation = valid_ll, formulas = forms),
        "models/whiff_spec.rds")
cat("Done.\n")
