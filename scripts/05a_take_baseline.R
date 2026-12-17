# 05a_take_baseline.R
# Baseline for the take stage: P(called strike | no swing), context only.
# The umpire calls the pitch where it crosses the plate, so the model uses the
# actual plate location (no projection, no tau):
#   T1  one zone surface
#   T2  zone surface by count group (pitcher ahead / even / batter ahead)
#   T3  T2 + catcher random effect (framing)
# All with count, pitch type, speed, movement, batter and pitcher random
# effects (batter height already enters through plate_z_norm). Fitted in 4 hand
# groups; chosen on held-out 2023 games; evaluated once on 2024. Saves the
# baseline score for every take, for the offset sequence script (05b).
# Hit-by-pitch is excluded; bunts and pitchouts as in the other stages.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")

CORES <- 4
d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d, stage = "take")
rm(d); invisible(gc())
add_count_grp(m)
print(m[, .N, by = .(split, in_sel)][order(split)])
cat("Called-strike rate per take: 2023", round(m[game_year == 2023, mean(y)], 4),
    " 2024", round(m[game_year == 2024, mean(y)], 4), "\n")
cat("Catchers: 2023", m[game_year == 2023, uniqueN(catcher)], " 2024", m[game_year == 2024, uniqueN(catcher)], "\n")

forms <- take_formulas()
sel   <- m$in_sel
valid <- m$split == "valid"

# ---- 1. Selection on held-out 2023 games ----------------------------------
# Results of an earlier run are reused: the selection table, and the final group
# fits in models/ (prediction only). Delete them to refit.
val_file <- "output/tables/take_baseline_validation.csv"
if (file.exists(val_file)) {
  v <- fread(val_file); valid_ll <- setNames(v$valid_log_loss, v$model)
  cat("Selection: reusing", val_file, "\n")
} else {
  valid_ll <- c()
  for (nm in names(forms)) {
    cat("Selection", nm, "\n")
    eta <- fit_by_group(m, forms[[nm]], sel, valid, CORES, re_vars = TAKE_RE[[nm]])
    valid_ll[nm] <- log_loss(m$y[valid], plogis(eta))
  }
}
cat("\nValidation log loss (held-out 2023 games):\n"); print(round(valid_ll, 6))
best <- names(valid_ll)[which.min(valid_ll)]
cat("Best on validation:", best, "\n")
dir.create("output/tables", showWarnings = FALSE, recursive = TRUE)
fwrite(data.table(model = names(valid_ll), valid_log_loss = valid_ll), "output/tables/take_baseline_validation.csv")

# ---- 2. Final fits on all 2023; predict every take ------------------------
train23  <- m$game_year == 2023
all_rows <- rep(TRUE, nrow(m))
dir.create("models", showWarnings = FALSE)
groups <- sort(unique(m$hand_group))
for (nm in names(forms)) {
  files <- paste0("models/take_", nm, "_", groups, ".rds")
  if (all(file.exists(files))) {
    cat("Final", nm, ": predicting from saved fits\n")
    eta <- rep(NA_real_, nrow(m))
    for (i in seq_along(groups)) {
      fit <- readRDS(files[i])
      tr  <- droplevels(m[train23 & hand_group == groups[i]])
      idx <- which(m$hand_group == groups[i])
      eta[idx] <- predict_with_unseen(fit, tr, m[idx], TAKE_RE[[nm]], type = "link")
      rm(fit); invisible(gc())
    }
    stopifnot(!anyNA(eta))
    m[, (paste0("eta_", nm)) := eta]
  } else {
    cat("Final", nm, "\n")
    m[, (paste0("eta_", nm)) := fit_by_group(m, forms[[nm]], train23, all_rows, CORES,
                                            paste0("models/take_", nm), re_vars = TAKE_RE[[nm]])]
  }
}

# ---- 3. One evaluation on 2024 --------------------------------------------
key  <- c("game_pk", "at_bat_number", "pitch_number")
test <- m[split == "test"]
tr   <- m[game_year == 2023]
p <- list(constant   = rep(mean(tr$y), nrow(test)),
          count_only = predict(glm(y ~ count_state, family = binomial, data = tr), newdata = test, type = "response"),
          T1 = plogis(test$eta_T1), T2 = plogis(test$eta_T2), T3 = plogis(test$eta_T3))
scores <- score_table(test$y, p)
ci <- rbindlist(list(
  data.table(comparison = "T1_vs_count", t(bootstrap_ll_diff(test$y, p$T1, p$count_only, test$game_pk))),
  data.table(comparison = "T2_vs_T1",    t(bootstrap_ll_diff(test$y, p$T2, p$T1, test$game_pk))),
  data.table(comparison = "T3_vs_T2",    t(bootstrap_ll_diff(test$y, p$T3, p$T2, test$game_pk)))
))
setnames(ci, c("comparison", "diff", "ci_low", "ci_high"))
print(scores); print(ci)
cat("\nCalibration", best, ":\n"); print(calibration_table(test$y, p[[best]]))

fwrite(scores, "output/tables/take_baseline_scores.csv")
fwrite(ci,     "output/tables/take_baseline_ci.csv")
m[, eta_best := get(paste0("eta_", best))]
saveRDS(m[, c(key, "split", "hand_group", "y", "eta_T1", "eta_T2", "eta_T3", "eta_best"), with = FALSE],
        "data/processed/take_baseline_eta.rds")
saveRDS(list(best_model = best, validation = valid_ll, formulas = forms), "models/take_spec.rds")

# Framing etc.: spread of the estimated random effects (logit), T3 fits.
# SD and 10th-90th percentile gap of the fitted (shrunken) effects.
cat("\nEstimated random effects (logit) by hand group, T3 (catcher = framing):\n")
for (g in groups) {
  b <- coef(readRDS(paste0("models/take_T3_", g, ".rds")))
  out <- sapply(c("batter", "pitcher", "catcher"), function(v) {
    e <- b[startsWith(names(b), paste0("s(", v, ")"))]
    sprintf("%s sd=%.3f p90-p10=%.3f", v, sd(e), diff(quantile(e, c(.1, .9))))
  })
  cat(" ", g, ":", paste(out, collapse = " | "), "\n")
}

# Zone by count group: called-strike probability on a grid for a typical pitch
# (from the best-of T2/T3 fit, right-handed batter vs right-handed pitcher).
zone_fit <- readRDS(paste0("models/take_", if (best == "T1") "T2" else best, "_R_R.rds"))
tpl <- droplevels(m[game_year == 2023 & hand_group == "R_R"])[1]
grid <- CJ(plate_x = seq(-1.5, 1.5, by = 0.05), plate_z_norm = seq(-0.5, 1.5, by = 0.025),
           count_grp = levels(m$count_grp))
nd <- cbind(grid, tpl[rep(1, nrow(grid)), setdiff(names(tpl), names(grid)), with = FALSE])
nd[, count_grp := factor(count_grp, levels = levels(m$count_grp))]
nd[, count_state := factor(fcase(count_grp == "pitcher_ahead", "0-2", count_grp == "batter_ahead", "3-0",
                                 default = "1-1"), levels = levels(tpl$count_state))]
re_lab <- intersect(c("s(batter)", "s(pitcher)", "s(catcher)"), sapply(zone_fit$smooth, `[[`, "label"))
nd[, p_strike := as.numeric(predict(zone_fit, newdata = nd, type = "response", exclude = re_lab))]
# Cell = 0.05 ft wide x 0.025 zone heights; a zone height is taken as 24 in.
area <- nd[, .(area_sq_in = round(sum(p_strike >= 0.5) * (0.05 * 12) * (0.025 * 24))), by = count_grp]
area[, vs_even_pct := round(100 * (area_sq_in / area_sq_in[count_grp == "even"] - 1), 1)]
cat("\nCalled-strike area (P >= 0.5), R vs R, typical pitch, sq in (zone height 24 in):\n"); print(area)

dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/take_zone_by_count.png", width = 1800, height = 700, res = 150)
par(mfrow = c(1, 3), mar = c(4.5, 4.5, 3, 1))
for (cg in levels(m$count_grp)) {
  z <- nd[count_grp == cg]; setorder(z, plate_x, plate_z_norm)
  xs <- sort(unique(z$plate_x)); ys <- sort(unique(z$plate_z_norm))
  zz <- matrix(z$p_strike, nrow = length(xs), byrow = TRUE)
  image(xs, ys, zz, zlim = c(0, 1), col = hcl.colors(30, "Blues 3", rev = TRUE), main = paste("R vs R |", cg),
        xlab = "plate_x (ft, catcher view)", ylab = "plate_z_norm (0 = bottom, 1 = top of zone)")
  contour(xs, ys, zz, levels = 0.5, add = TRUE, lwd = 2, drawlabels = FALSE)
  if (cg != "even") {
    ze <- nd[count_grp == "even"]; setorder(ze, plate_x, plate_z_norm)
    contour(xs, ys, matrix(ze$p_strike, nrow = length(xs), byrow = TRUE), levels = 0.5, add = TRUE,
            lty = 2, drawlabels = FALSE)
  }
  rect(-17 / 24, 0, 17 / 24, 1, border = "grey40")
}
dev.off()

cat("Done.\n")
