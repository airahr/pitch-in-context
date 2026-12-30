# NO-LEAK REBUILD (2026-12-30): mechanical copy of the script named below, swing only,
# reading data/processed/pitches_zfix.rds (zone bounds = batter-season medians; the per-pitch
# Savant bounds depend on whether the batter swung, see scripts/_zone_leak_check.R).
# Outputs carry a _z suffix; the original artifacts are untouched.
# Source: scripts/13c_baseline_repair2.R
# 13c_baseline_repair2.R
# Second repair round. After 13a/13b the probe (STACK=r1) still finds
# 0.006-0.009 on swing from the current pitch and count alone. A surrogate fit
# to the network's correction shows where it lives: mostly location. Plate
# location alone explains 15% of the correction, 39% once the absolute height
# is given next to the zone-normalised height, 55% with pitch type added.
# Count and pitch type without location explain 2%.
# Same protocol as 13a, as a layer on the repaired score eta_R:
#   abs_height  absolute height next to zone-normalised height
#   plate_loc   actual plate location surface by number of strikes (F only has
#               the projected location; plate = projection + late break)
#   grp_loc     projected-location surface by pitch group (FB / BR / OS);
#               13a dropped the per-type version on swing for its wide CI
#   loc_velo    location x velocity
#   loc_move    location x movement
# Selection on 2023 valid, final fit on all 2023, one 2024 score against the
# r1 baseline, batter layer refit -> data/processed/<stage>_baseline_repair2_z_eta.rds
# (eta_B = r1 repaired score, eta_R = round-2 score, eta_G).
# Runtime: ~1 h. SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
CORES <- 4
KEY   <- c("game_pk", "at_bat_number", "pitch_number")
D_FT  <- 28.75; TAU_W <- 0.15
dir.create("models/repair_z", showWarnings = FALSE, recursive = TRUE)
BASE <- c(swing = "data/processed/swing_baseline_repair_z_eta.rds",
          whiff = "data/processed/whiff_baseline_repair_z_eta.rds")

BLOCKS <- list(
  abs_height = "te(plate_z_abs, plate_z_norm, k = c(6, 6))",
  plate_loc  = "te(plate_x, plate_z_norm, by = strikes_f, k = c(7, 7))",
  grp_loc    = "te(proj_x, proj_z_norm, by = pitch_grp, k = c(6, 6))",
  loc_velo   = "ti(plate_z_norm, release_speed, k = c(6, 5)) + ti(plate_x, release_speed, k = c(6, 5))",
  loc_move   = "ti(plate_z_norm, pfx_z, k = c(6, 5)) + ti(plate_x_arm, pfx_x_arm, k = c(6, 5))")
repair_formula <- function(blocks)
  as.formula(paste("y ~ count_state + pitch_type + offset(eta_B)",
                   if (length(blocks)) paste("+", paste(unlist(BLOCKS[blocks]), collapse = " + "))))

# one offset fit per hand group; returns the link prediction for every row of m
fit_repair <- function(m, blocks, train_rows, save = NULL) {
  f <- repair_formula(blocks)
  res <- parallel::mclapply(sort(unique(m$hand_group)), function(g) {
    tr  <- droplevels(m[train_rows & hand_group == g])
    fit <- bam(f, family = binomial, data = tr, discrete = TRUE)
    if (!is.null(save)) saveRDS(fit, paste0(save, "_", g, ".rds"))
    idx <- which(m$hand_group == g)
    # levels this group never saw in training: fixed-effect factors fall back
    # to the most common level, the count x pitch-type random effect to zero
    re <- character(0)
    eta <- if (length(re)) predict_with_unseen(fit, tr, m[idx], re_vars = re, type = "link") else {
      nd <- copy(m[idx])
      for (v in intersect(all.vars(f), names(nd))) if (is.factor(tr[[v]])) {
        lv <- levels(tr[[v]]); x <- as.character(nd[[v]])
        x[!x %in% lv] <- names(which.max(table(tr[[v]])))
        set(nd, j = v, value = factor(x, levels = lv))
      }
      as.numeric(predict(fit, nd, type = "link"))
    }
    list(idx = idx, eta = eta)
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error")
  if (any(bad)) stop(res[[which(bad)[1]]])
  eta <- rep(NA_real_, nrow(m))
  for (r in res) eta[r$idx] <- r$eta
  stopifnot(!anyNA(eta)); eta
}
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
llv <- function(y, e) log1p(exp(e)) - y * e

d <- readRDS("data/processed/pitches_zfix.rds")
SEL <- list(); FIN <- list()

for (stage in "swing") {
  OUT <- sprintf("data/processed/%s_baseline_repair2_z_eta%s.rds", stage, sfx)
  if (file.exists(OUT)) { cat(stage, ": cached\n"); next }
  cat("\n==== stage:", stage, "====\n")
  m <- prepare_swing_features(d, stage = stage)
  m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
  tau_v <- if (stage == "swing") pmax(m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m$vy0, m$ay), 0) else TAU_W
  set_projection(m, tau_v)
  base <- readRDS(BASE[[stage]])
  m <- merge(m, base[, .(game_pk, at_bat_number, pitch_number, eta_B = eta_R, eta_G_r1 = eta_G)], by = KEY)
  stopifnot(nrow(m) == nrow(base)); rm(base)
  m[, plate_z_abs := plate_z]; clamp_cols(m, "plate_z_abs")
  m[, pitch_grp := factor(fifelse(pitch_type %in% c("FF", "SI", "FC"), "FB",
                          fifelse(pitch_type %in% c("SL", "CU", "ST", "KC", "SV"), "BR", "OS")))]
  if (SMOKE) { set.seed(1); m <- m[game_pk %in% sample(unique(game_pk), 300)] }
  m[, count_state := factor(count_state)]
  m <- m[count_state %in% m[split == "train", .N, by = count_state][N >= 50, count_state]]
  m[, count_state := droplevels(count_state)]
  m[, `:=`(strikes_f = factor(strikes), count_pt = factor(paste(count_state, pitch_type)),
           outs_f = factor(outs_when_up), on1 = as.integer(!is.na(on_1b)), on2 = as.integer(!is.na(on_2b)),
           on3 = as.integer(!is.na(on_3b)), score_diff = pmin(pmax(bat_score - fld_score, -6), 6),
           inn = pmin(inning, 10), bottom = as.integer(inning_topbot == "Bot"))]
  cat("rows", nrow(m), "| counts", nlevels(m$count_state), "| pitch types", nlevels(m$pitch_type), "\n")

  ## 1. forward selection on 2023: fit on the selection half, judge on valid
  va <- m$split == "valid"; kept <- character(0)
  eta_prev <- fit_repair(m, kept, m$in_sel)
  b0 <- bootstrap_ll_diff(m$y[va], plogis(eta_prev[va]), plogis(m$eta_B[va]), m$game_pk[va])
  cat(sprintf("[%s] recalibration only vs r1 score (valid): %.6f [%.6f, %.6f]\n", stage, b0[[1]], b0[[2]], b0[[3]]))
  for (bl in names(BLOCKS)) {
    t0 <- Sys.time()
    eta_new <- fit_repair(m, c(kept, bl), m$in_sel)
    b <- bootstrap_ll_diff(m$y[va], plogis(eta_new[va]), plogis(eta_prev[va]), m$game_pk[va])
    keep <- b[[3]] < 0
    cat(sprintf("[%s] + %-10s (valid, vs previous): %.6f [%.6f, %.6f] -> %s  (%.1f min)\n", stage, bl,
                b[[1]], b[[2]], b[[3]], if (keep) "keep" else "drop", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    SEL[[paste(stage, bl)]] <- data.table(stage = stage, block = bl, diff_valid = b[[1]],
                                          ci_low = b[[2]], ci_high = b[[3]], kept = keep)
    if (keep) { kept <- c(kept, bl); eta_prev <- eta_new }
  }
  fwrite(rbindlist(SEL), paste0("output/tables/baseline_repair2_z_selection", sfx, ".csv"))

  ## 2. final repair layer on all 2023, scored once on 2024
  cat("[", stage, "] final repair blocks:", paste(kept, collapse = ", "), "\n")
  m[, eta_R := fit_repair(m, kept, m$game_year == 2023, paste0("models/repair_z/", stage, "_repair2", sfx))]
  te <- m[split == "test"]
  dv <- llv(te$y, te$eta_R) - llv(te$y, te$eta_B)
  bg <- bootstrap_ll_diff(te$y, plogis(te$eta_R), plogis(te$eta_B), te$game_pk)
  tw <- pigeon_ci(dv, te$batter, te$pitcher, if (SMOKE) 200 else 2000)
  cat(sprintf("[%s] 2024 r2 score vs r1 score: %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n",
              stage, mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  cat("calibration by count, 2024 (predicted - observed, pp): before | after\n")
  print(te[, .(n = .N, before = round(100 * (mean(plogis(eta_B)) - mean(y)), 2),
               after = round(100 * (mean(plogis(eta_R)) - mean(y)), 2)), by = count_state][order(count_state)])

  ## 3. batter and batter x pitch-type layer on the repaired score
  m[, batter_f := factor(batter)]
  m[, batter_pt := factor(paste(batter, pitch_type, sep = "_"))]
  tr <- droplevels(m[split != "test"])
  cat("fitting batter layer on", nrow(tr), "rows\n")
  fit <- bam(y ~ pitch_type + s(batter_f, bs = "re") + s(batter_pt, bs = "re") + offset(eta_R),
             family = binomial, data = tr, discrete = TRUE, nthreads = 2)
  saveRDS(fit, sprintf("models/repair_z/%s_bpt2%s.rds", stage, sfx))
  m[, eta_G := predict_with_unseen(fit, tr, m, re_vars = c("batter_f", "batter_pt"), type = "link")]
  rm(fit, tr); invisible(gc())
  te <- m[split == "test"]
  cmp <- te[, .(game_pk, y, eta_G, batter, pitcher, eta_G_old = eta_G_r1)]
  dv <- llv(cmp$y, cmp$eta_G) - llv(cmp$y, cmp$eta_G_old)
  bg <- bootstrap_ll_diff(cmp$y, plogis(cmp$eta_G), plogis(cmp$eta_G_old), cmp$game_pk)
  tw <- pigeon_ci(dv, cmp$batter, cmp$pitcher, if (SMOKE) 200 else 2000)
  cat(sprintf("[%s] 2024 r2 eta_G vs r1 eta_G: %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n",
              stage, mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  cat(sprintf("[%s] 2024 log loss: r1 score %.6f | r2 score %.6f | r2 eta_G %.6f | r1 eta_G %.6f\n", stage,
              mean(llv(te$y, te$eta_B)), mean(llv(te$y, te$eta_R)), mean(llv(cmp$y, cmp$eta_G)), mean(llv(cmp$y, cmp$eta_G_old))))
  FIN[[stage]] <- data.table(stage = stage, blocks = paste(kept, collapse = "+"), n_2024 = nrow(cmp),
    new_vs_old_etaG = mean(dv), game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2],
    ll_old_etaG = mean(llv(cmp$y, cmp$eta_G_old)), ll_new_etaG = mean(llv(cmp$y, cmp$eta_G)))
  fwrite(rbindlist(FIN), paste0("output/tables/baseline_repair2_z_final", sfx, ".csv"))
  saveRDS(m[, c(KEY, "split", "in_sel", "hand_group", "y", "eta_B", "eta_R", "eta_G"), with = FALSE], OUT)
  rm(m, te, cmp); invisible(gc())
}
cat("Done.\n")
