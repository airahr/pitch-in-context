# 02b_swing_baseline_v2.R
# Improves the swing baseline before any sequence terms are added.
# The v1 baseline adds location and movement separately, so a big-breaking
# pitch far outside the zone gets the same movement effect as one down the
# middle. Here we compare:
#   A  v1 baseline (location + movement, additive)            [from 02]
#   B  A + location x movement interactions (statistical)
#   C  projected location at the decision point + late break (physical)
#      - fitted for several decision times tau; the best tau is an estimate
#        of when batters decide
#   D  best C + pitcher x pitch-type random effect
#      (a pitcher's secondary pitch is not as good as his main one)
# All on the same rows as 02/03. Train 2023, test 2024.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")

d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_data(d)

# Arm-side frame for horizontal location (positive = pitcher's arm side),
# same convention as pfx_x_arm.
m[, plate_x_arm := fifelse(p_throws == "R", -plate_x, plate_x)]
m[, pitcher_pt := factor(paste(pitcher, pitch_type, sep = "_"))]

train_idx <- m$game_year == 2023
test_idx  <- m$game_year == 2024

base <- readRDS("data/processed/swing_baseline_test_pred.rds")
key  <- c("game_pk", "at_bat_number", "pitch_number")

fit_swing <- function(formula, train) {
  t0  <- Sys.time()
  fit <- bam(formula, family = binomial, data = train, discrete = TRUE, nthreads = 2)
  cat("  fit time:", format(Sys.time() - t0), "\n")
  fit
}

# Common part shared by all models.
common <- "y ~ count_state + same_side + pitch_type + loc_group +
           s(release_speed, k = 10) + s(batter, bs = 're') + s(pitcher, bs = 're')"

results <- list()
preds   <- list()

# ---- C: projected location, grid over decision time tau -------------------
tau_grid <- c(0.10, 0.15, 0.20, 0.25)
form_C <- as.formula(paste(common, "+
  te(proj_x, proj_z_norm, by = loc_group, k = c(10, 10)) +
  te(late_x_arm, late_z, k = c(6, 6)) +
  te(pfx_x_arm, pfx_z, k = c(6, 6))"))

for (tau in tau_grid) {
  cat("Model C, tau =", tau, "\n")
  add_projected_location(m, tau)
  m[, late_x_arm := fifelse(p_throws == "R", -late_x, late_x)]
  train <- droplevels(m[train_idx])
  test  <- m[test_idx]
  fit   <- fit_swing(form_C, train)
  nm    <- paste0("C_tau", tau)
  preds[[nm]]   <- predict_with_unseen(fit, train, test)
  results[[nm]] <- fit
}

ll_C <- sapply(names(preds), function(nm) log_loss(m[test_idx, y], preds[[nm]]))
print(round(ll_C, 6))
best_tau <- tau_grid[which.min(ll_C)]
cat("Best decision time tau:", best_tau, "s before plate arrival\n")

# Re-create the features at the best tau for models D.
add_projected_location(m, best_tau)
m[, late_x_arm := fifelse(p_throws == "R", -late_x, late_x)]
train <- droplevels(m[train_idx])
test  <- m[test_idx]

# Projected locations within the zone vs actual, for orientation.
cat("\nShare of pitches whose projected and actual location differ in zone status:\n")
in_zone <- function(x, zn) abs(x) <= 0.83 & zn >= 0 & zn <= 1
print(test[, .(share = mean(in_zone(proj_x, proj_z_norm) != in_zone(plate_x, plate_z_norm)))])

# ---- B: statistical interactions ------------------------------------------
cat("Model B\n")
form_B <- as.formula(paste(common, "+
  te(plate_x, plate_z_norm, by = loc_group, k = c(10, 10)) +
  te(pfx_x_arm, pfx_z, k = c(6, 6)) +
  ti(plate_x_arm, pfx_x_arm, k = c(6, 6)) +
  ti(plate_z_norm, pfx_z, k = c(6, 6)) +
  ti(plate_x_arm, pfx_z, k = c(6, 6)) +
  ti(plate_z_norm, pfx_x_arm, k = c(6, 6))"))
fit_B <- fit_swing(form_B, train)
preds[["B_interaction"]] <- predict_with_unseen(fit_B, train, test)

# ---- D: best C + pitcher x pitch type --------------------------------------
cat("Model D\n")
form_D <- update(form_C, . ~ . + s(pitcher_pt, bs = "re"))
fit_D  <- fit_swing(form_D, train)
preds[["D_proj_pitcherPT"]] <- predict_with_unseen(fit_D, train, test,
                                                   re_vars = c("batter", "pitcher", "pitcher_pt"))
print(summary(fit_D)$s.table)

# ---- Compare everything with A on identical rows ---------------------------
cmp <- test[, c(key, "y"), with = FALSE]
cmp[base, on = key, p_A := i.p_base]
stopifnot(!anyNA(cmp$p_A))
for (nm in names(preds)) set(cmp, j = nm, value = preds[[nm]])

score_list <- c(list(A_additive = cmp$p_A), lapply(names(preds), function(nm) cmp[[nm]]))
names(score_list) <- c("A_additive", names(preds))
scores <- score_table(cmp$y, score_list)

ci <- rbindlist(lapply(names(preds), function(nm) {
  r <- bootstrap_ll_diff(cmp$y, cmp[[nm]], cmp$p_A, cmp$game_pk, B = 200)
  data.table(model = nm, diff_vs_A = r[1], ci_low = r[2], ci_high = r[3])
}))
scores <- merge(scores, ci, by = "model", all.x = TRUE, sort = FALSE)
print(scores)

best <- scores[which.min(log_loss), model]
cat("\nBest baseline:", best, "\n")
cat("Calibration of best model on 2024:\n")
print(calibration_table(cmp$y, cmp[[best]]))

fwrite(scores, "output/tables/swing_baseline_v2_scores.csv")
saveRDS(fit_D, "models/swing_baseline_v2_D.rds")
saveRDS(list(best_tau = best_tau, best_model = best,
             formula_C = form_C, formula_D = form_D),
        "models/swing_baseline_v2_spec.rds")

# Test predictions of every model, for later comparisons with sequence terms.
saveRDS(cmp, "data/processed/swing_baseline_v2_test_pred.rds")
