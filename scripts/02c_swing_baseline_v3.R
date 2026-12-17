# 02c_swing_baseline_v3.R
# Final swing baseline (context only, no sequence terms), built so that later
# sequence experiments can reuse it instead of refitting it.
#
# - Fitted separately in 4 hand groups (batter side x pitcher hand), 4 groups
#   at a time on separate cores.
# - Choices (model E vs F, decision time tau) are made on held-out 2023
#   games; 2024 is used once, at the end.
# - Saves the baseline score eta_base for every pitch (2023 and 2024), so
#   sequence terms can be tested quickly on top of it (offset).
#
# Run from Terminal (Rscript or ./run_all.sh), not inside RStudio:
# parallel forked processes are unreliable in the RStudio GUI.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")

CORES <- 4
d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d)
rm(d); invisible(gc())
print(m[, .N, by = .(split, in_sel)][order(split)])

forms <- swing_formulas()
sel   <- m$in_sel
valid <- m$split == "valid"

# ---- 1. Selection on held-out 2023 games ----------------------------------
tau_grid <- c(0.15, 0.175, 0.20, 0.225, 0.25)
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
cat("Decision time chosen:", best_tau, "s before plate arrival\n")
dir.create("output/tables", showWarnings = FALSE, recursive = TRUE)
fwrite(data.table(model = names(valid_ll), valid_log_loss = valid_ll),
       "output/tables/swing_baseline_v3_validation.csv")

# ---- 2. Final fits on all 2023; predict every pitch -----------------------
set_projection(m, best_tau)
train23 <- m$game_year == 2023
all_rows <- rep(TRUE, nrow(m))
dir.create("models", showWarnings = FALSE)

cat("Final E\n")
m[, eta_E := fit_by_group(m, forms$E, train23, all_rows, CORES, "models/swing_v3_E")]
cat("Final F\n")
m[, eta_F := fit_by_group(m, forms$F, train23, all_rows, CORES, "models/swing_v3_F")]

# ---- 3. One evaluation on 2024 --------------------------------------------
key  <- c("game_pk", "at_bat_number", "pitch_number")
test <- m[split == "test", c(key, "y", "eta_E", "eta_F"), with = FALSE]
test[readRDS("data/processed/swing_baseline_test_pred.rds"), on = key, p_A := i.p_base]
stopifnot(!anyNA(test$p_A))
test[, `:=`(p_E = plogis(eta_E), p_F = plogis(eta_F))]

scores <- score_table(test$y, list(A_additive = test$p_A, E_interaction = test$p_E, F_physical = test$p_F))
ci <- rbindlist(lapply(list(E_vs_A = c("p_E", "p_A"), F_vs_A = c("p_F", "p_A"), F_vs_E = c("p_F", "p_E")),
  function(pr) as.list(bootstrap_ll_diff(test$y, test[[pr[1]]], test[[pr[2]]], test$game_pk))), idcol = "comparison")
setnames(ci, c("comparison", "diff", "ci_low", "ci_high"))
print(scores); print(ci)

cat("\nCalibration E:\n"); print(calibration_table(test$y, test$p_E))
cat("\nCalibration F:\n"); print(calibration_table(test$y, test$p_F))
cat("\nSmallest predictions: E", signif(min(test$p_E), 3), " F", signif(min(test$p_F), 3), "\n")

fwrite(scores, "output/tables/swing_baseline_v3_scores.csv")
fwrite(ci,     "output/tables/swing_baseline_v3_ci.csv")

# ---- 4. Save the baseline score for every pitch ---------------------------
# Later sequence scripts read this and only fit the sequence terms.
saveRDS(m[, c(key, "split", "hand_group", "y", "eta_E", "eta_F"), with = FALSE],
        "data/processed/swing_baseline_v3_eta.rds")
saveRDS(list(best_tau = best_tau, validation = valid_ll, formulas = forms),
        "models/swing_v3_spec.rds")
cat("Done.\n")
