# NO-LEAK REBUILD (2026-12-30): mechanical copy of the script named below, swing only,
# reading data/processed/pitches_zfix.rds (zone bounds = batter-season medians; the per-pitch
# Savant bounds depend on whether the batter swung, see scripts/_zone_leak_check.R).
# Outputs carry a _z suffix; the original artifacts are untouched.
# Source: scripts/archive/swing/08n_baseline_distance.R
# 08n_baseline_distance.R
# Rebuild the stage-1/3 baselines after two decisions (user, 2026-12-19):
#
# 1. SWING: switch the projection from a fixed TIME before arrival
#    (tau = 0.25 s, 02c) to a fixed DISTANCE in front of the plate
#    (28.75 ft, row-wise tau), the criterion that won in 08k with a CI
#    excluding zero. Fit F on all 2023, predict every 2023+2024 pitch,
#    compare once against the old eta_F on 2024 (expectation: small gain --
#    F's ti() interactions absorb most of the tau error; the switch is
#    mainly for mechanistic correctness of the baseline).
#
# 2. WHIFF: refit the same F spec (tau = 0.15) on the REBUILT data --
#    the old whiff baseline predates the 2026-12-18 reclassification
#    (foul_tip -> whiff, mid-PA pitcher changes dropped), so its y is stale.
#    No distance projection here: 08k found whiff has no interior decision
#    point (monotone to zero = actual location is everything), and F at a
#    small tau already contains the actual location as proj + late break.
#    No old-vs-new comparison (y changed; not comparable).
#
# Downstream (08o): batter x pitch-type layer on these etas -> eta_G2,
# champion sequence spec refit, new final surfaces.
# Runtime: 2 fit_by_group F fits, ~1-2 h. Caches: models/distbase_z/,
# data/processed/{swing_baseline_dist,whiff_baseline_refit}_eta.rds.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
CORES <- 4
D_FT  <- 28.75
TAU_W <- 0.15
KEY   <- c("game_pk", "at_bat_number", "pitch_number")
dir.create("models/distbase_z", showWarnings = FALSE, recursive = TRUE)

OUT <- c(swing = paste0("data/processed/swing_baseline_dist_z_eta", sfx, ".rds"),
         whiff = paste0("data/processed/whiff_baseline_refit_eta", sfx, ".rds"))
OLD <- c(swing = "data/processed/swing_baseline_v3_eta.rds")

d <- readRDS("data/processed/pitches_zfix.rds")
forms <- swing_formulas()

for (stage in "swing") {
  if (file.exists(OUT[[stage]])) { cat(stage, ": cached\n"); next }
  cat("\n==== stage:", stage, "====\n")
  m <- prepare_swing_features(d, stage = stage)
  m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
  if (SMOKE) { set.seed(1); m <- m[game_pk %in% sample(unique(game_pk), 300)] }

  if (stage == "swing") {
    tau_v <- pmax(m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m$vy0, m$ay), 0)
    cat("row-wise tau for", D_FT, "ft: median", round(median(tau_v), 4),
        "IQR", paste(round(quantile(tau_v, c(.25, .75)), 4), collapse = "-"), "\n")
  } else {
    tau_v <- TAU_W
  }
  set_projection(m, tau_v)

  train23  <- m$game_year == 2023
  all_rows <- rep(TRUE, nrow(m))
  cat("final F fit on", sum(train23), "2023 rows\n")
  m[, eta_B := fit_by_group(m, forms$F, train23, all_rows, CORES,
                            if (!SMOKE) paste0("models/distbase_z/", stage, "_F"))]

  te_ <- m[split == "test"]
  cat(sprintf("2024 log loss, new baseline: %.6f\n", log_loss(te_$y, plogis(te_$eta_B))))

  if (stage %in% names(OLD) && file.exists(OLD[[stage]])) {
    old <- readRDS(OLD[[stage]])[, c(KEY, "eta_F"), with = FALSE]
    cmp <- merge(te_[, c(KEY, "y", "eta_B"), with = FALSE], old, by = KEY)
    cat("comparison rows (2024, both baselines):", nrow(cmp), "of", nrow(te_), "\n")
    b <- bootstrap_ll_diff(cmp$y, plogis(cmp$eta_B), plogis(cmp$eta_F), cmp$game_pk)
    cat(sprintf("dist(28.75ft) F vs time(0.25s) F on 2024 (neg = distance better): %.6f [%.6f, %.6f]\n",
                b[[1]], b[[2]], b[[3]]))
    cat("\nCalibration (new baseline):\n"); print(calibration_table(cmp$y, plogis(cmp$eta_B)))
  }

  saveRDS(m[, c(KEY, "split", "in_sel", "hand_group", "y", "eta_B"), with = FALSE], OUT[[stage]])
  rm(m, te_); invisible(gc())
}

saveRDS(list(D_FT = D_FT, tau_whiff = TAU_W, formulas = forms),
        paste0("models/distbase_z/spec", sfx, ".rds"))
cat("Done.\n")
