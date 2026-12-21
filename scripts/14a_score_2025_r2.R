# 14a_score_2025_r2.R
# One scoring of the repaired stack (r2) on 2025 (user-approved third read of
# 2025, 2026-12-21). Nothing is fitted or re-estimated on 2025.
#
# Chain, all frozen at 2023:
#   F score (eta25 from 08p) -> repair layer 1 (13a, models/repair/<stage>_repair_<group>)
#   -> repair layer 2 (13c, <stage>_repair2_<group>) -> batter layer (13c, <stage>_bpt2)
#   -> champion fit_<stage>_r2 on the 12a 2025 table with the new offset.
# Before 2025 is touched, the same prediction functions are run on the 2024
# rows and must reproduce the stored 13a / 13c scores (max |diff| < 1e-6).
# Reported: 2025 log loss of the old stack (fit_*_final) and of r2, their
# difference with game and two-way CIs, and the sequence effect on each.
# Output: output/tables/fresh2025_r2.csv, models/champion/final_tab25_<stage>_r2.rds,
# models/champion/eta25_<stage>_r2.rds. Runtime: ~40 min.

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
KEY   <- c("game_pk", "at_bat_number", "pitch_number")
D_FT  <- 28.75; TAU_W <- 0.15
ETA25 <- c(swing = "models/champion/eta25_swing_dist.rds", whiff = "models/champion/eta25_whiff.rds")
BASE_CLAMP <- c("plate_x", "plate_z_norm", "plate_x_arm", "pfx_x_arm", "pfx_z",
                "release_speed", "proj_x", "proj_z_norm", "proj_x_arm",
                "late_x_arm", "late_z", "plate_z_abs")
llv <- function(y, e) log1p(exp(e)) - y * e
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}

# columns shared by the two repair layers (13a and 13c definitions)
add_repair_cols <- function(m) {
  m[, pitch_grp := factor(fifelse(pitch_type %in% c("FF", "SI", "FC"), "FB",
                          fifelse(pitch_type %in% c("SL", "CU", "ST", "KC", "SV"), "BR", "OS")))]
  m[, `:=`(strikes_f = factor(strikes), count_pt = factor(paste(count_state, pitch_type)),
           outs_f = factor(outs_when_up), on1 = as.integer(!is.na(on_1b)), on2 = as.integer(!is.na(on_2b)),
           on3 = as.integer(!is.na(on_3b)), score_diff = pmin(pmax(bat_score - fld_score, -6), 6),
           inn = pmin(inning, 10), bottom = as.integer(inning_topbot == "Bot"))]
  m[, batter_f := factor(batter)]
  m[, batter_pt := factor(paste(batter, pitch_type, sep = "_"))]
  invisible(m)
}

# link prediction of one saved repair layer for the rows of nd (offset column eta_B)
pred_layer <- function(m23, nd, prefix) {
  res <- parallel::mclapply(sort(unique(nd$hand_group)), function(g) {
    fit <- readRDS(paste0(prefix, "_", g, ".rds"))
    tr  <- droplevels(m23[hand_group == g])
    idx <- which(nd$hand_group == g)
    re  <- intersect("count_pt", all.vars(formula(fit)))
    eta <- if (length(re)) predict_with_unseen(fit, tr, nd[idx], re_vars = re, type = "link") else {
      x <- copy(nd[idx])
      for (v in intersect(all.vars(formula(fit)), names(x))) if (is.factor(tr[[v]])) {
        lv <- levels(tr[[v]]); z <- as.character(x[[v]])
        z[!z %in% lv] <- names(which.max(table(tr[[v]])))
        set(x, j = v, value = factor(z, levels = lv))
      }
      as.numeric(predict(fit, x, type = "link"))
    }
    list(idx = idx, eta = eta)
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error")
  if (any(bad)) stop(res[[which(bad)[1]]])
  eta <- rep(NA_real_, nrow(nd))
  for (r in res) eta[r$idx] <- r$eta
  stopifnot(!anyNA(eta)); eta
}

# the whole baseline chain for the rows of nd (needs eta_F); returns r1 score, r2 score, eta_G
chain <- function(m, nd, stage) {
  m23 <- m[game_year == 2023]
  x <- copy(nd)
  x[, eta_B := eta_F]
  r1 <- pred_layer(m23, x, paste0("models/repair/", stage, "_repair"))
  x[, eta_B := r1]
  r2 <- pred_layer(m23, x, paste0("models/repair/", stage, "_repair2"))
  x[, eta_R := r2]
  fit <- readRDS(sprintf("models/repair/%s_bpt2.rds", stage))
  tr  <- droplevels(m[split != "test"])
  g   <- predict_with_unseen(fit, tr, x, re_vars = c("batter_f", "batter_pt"), type = "link")
  list(r1 = r1, r2 = r2, g = as.numeric(g))
}

d2324 <- readRDS("data/processed/pitches.rds")
d25   <- load_season(2025)
RES <- list()

for (stage in c("whiff", "swing")) {
  cat("\n====", stage, "====\n")
  ## 2023-24 features exactly as in 13c
  m <- prepare_swing_features(d2324, stage = stage)
  m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
  tau_v <- if (stage == "swing") pmax(m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m$vy0, m$ay), 0) else TAU_W
  set_projection(m, tau_v)
  b1 <- readRDS(sprintf("data/processed/%s_baseline_repair_eta.rds", stage))
  b2 <- readRDS(sprintf("data/processed/%s_baseline_repair2_eta.rds", stage))
  m <- merge(m, b1[, .(game_pk, at_bat_number, pitch_number, eta_F = eta_B, s_r1 = eta_R)], by = KEY)
  m <- merge(m, b2[, .(game_pk, at_bat_number, pitch_number, s_r2 = eta_R, s_g = eta_G)], by = KEY)
  stopifnot(nrow(m) == nrow(b2)); rm(b1, b2)
  m[, plate_z_abs := plate_z]; clamp_cols(m, "plate_z_abs")
  m[, count_state := factor(count_state)]
  m <- m[count_state %in% m[split == "train", .N, by = count_state][N >= 50, count_state]]
  m[, count_state := droplevels(count_state)]
  add_repair_cols(m)

  ## check: the chain reproduces the stored scores on a 2024 sample
  set.seed(7)
  chk <- m[split == "test"][game_pk %in% sample(unique(game_pk), 400)]
  ch  <- chain(m, chk, stage)
  dmax <- c(r1 = max(abs(ch$r1 - chk$s_r1)), r2 = max(abs(ch$r2 - chk$s_r2)), g = max(abs(ch$g - chk$s_g)))
  cat(sprintf("[%s] chain check on %d rows of 2024: max |diff| r1 %.2e, r2 %.2e, eta_G %.2e\n",
              stage, nrow(chk), dmax[1], dmax[2], dmax[3]))
  if (any(dmax > 1e-6)) stop("prediction chain does not reproduce the stored 2024 scores")
  rm(chk, ch); invisible(gc())

  ## 2025 features (08p's prep25), training bounds only
  m25 <- prepare_swing_data(copy(d25), stage = stage, ref_year = 2025)
  m25[, plate_x_raw := plate_x]
  m25[, plate_x_arm := arm(plate_x, p_throws)]
  m25[, hand_group  := paste0(stand, "_", p_throws)]
  m25 <- m25[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
  tau25 <- if (stage == "swing") pmax(m25$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m25$vy0, m25$ay), 0) else TAU_W
  add_projected_location(m25, tau25)
  m25[, late_x := plate_x_raw - proj_x]
  m25[, `:=`(late_x_arm = arm(late_x, p_throws), proj_x_arm = arm(proj_x, p_throws))]
  m25[, plate_z_abs := plate_z]
  for (v in BASE_CLAMP) {
    b <- range(m[game_year == 2023][[v]], na.rm = TRUE)
    set(m25, j = v, value = pmin(pmax(m25[[v]], b[1]), b[2]))
  }
  m25[, count_state := factor(count_state)]
  add_repair_cols(m25)
  e25 <- readRDS(ETA25[[stage]])
  n0 <- nrow(m25)
  m25 <- merge(m25, e25[, .(game_pk, at_bat_number, pitch_number, eta_F = eta_B, eta_G_old = eta_G, y_e = y)], by = KEY)
  stopifnot(nrow(m25) == nrow(e25), nrow(m25) == n0, all(m25$y == m25$y_e))
  cat(sprintf("[%s] 2025 rows %d | counts unseen in training %.3f%% | pitch types unseen %.3f%%\n", stage, nrow(m25),
              100 * mean(!as.character(m25$count_state) %in% levels(m$count_state)),
              100 * mean(!as.character(m25$pitch_type) %in% levels(droplevels(m[game_year == 2023])$pitch_type))))
  c25 <- chain(m, m25, stage)
  m25[, `:=`(eta_R1 = c25$r1, eta_R2 = c25$r2, eta_G = c25$g)]
  saveRDS(m25[, c(KEY, "y", "batter", "pitcher", "eta_F", "eta_R1", "eta_R2", "eta_G", "eta_G_old"), with = FALSE],
          sprintf("models/champion/eta25_%s_r2.rds", stage))
  rm(m); invisible(gc())

  ## champion on the 12a 2025 table, old offset + frozen fit vs new offset + r2 fit
  t <- readRDS(sprintf("models/champion/final_tab25_%s.rds", stage))
  t <- merge(t, m25[, c(KEY, "batter", "pitcher", "eta_G_old"), with = FALSE][, eta_G_new := m25$eta_G], by = KEY)
  stopifnot(nrow(t) == nrow(m25), max(abs(t$eta_G - t$eta_G_old)) < 1e-9)
  rm(m25); invisible(gc())
  t[, eta := eta_G_old]
  t[, eta_champ_old := as.numeric(predict(readRDS(sprintf("models/champion/fit_%s_final.rds", stage)), t, type = "link"))]
  t[, `:=`(eta_G = eta_G_new, eta = eta_G_new)]
  t[, eta_champ := as.numeric(predict(readRDS(sprintf("models/champion/fit_%s_r2.rds", stage)), t, type = "link"))]
  t[, eta_G_new := NULL]
  saveRDS(t, sprintf("models/champion/final_tab25_%s_r2.rds", stage))

  cmp <- function(a, b, what) {
    dv <- llv(t$y, t[[a]]) - llv(t$y, t[[b]])
    bg <- bootstrap_ll_diff(t$y, plogis(t[[a]]), plogis(t[[b]]), t$game_pk)
    tw <- pigeon_ci(dv, t$batter, t$pitcher)
    cat(sprintf("[%s] 2025 %-38s %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n", stage, what,
                mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
    RES[[length(RES) + 1]] <<- data.table(stage = stage, what = what, diff = mean(dv), game_lo = bg[[2]],
      game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2],
      ll_new = mean(llv(t$y, t[[a]])), ll_old = mean(llv(t$y, t[[b]])))
  }
  cmp("eta_champ_old", "eta_G_old", "old sequence effect")
  cmp("eta_champ", "eta_G", "r2 sequence effect")
  cmp("eta_G", "eta_G_old", "r2 baseline vs old baseline")
  cmp("eta_champ", "eta_champ_old", "R2 STACK vs OLD STACK")
  cat(sprintf("[%s] 2025 log loss: old baseline %.6f | old stack %.6f | r2 baseline %.6f | r2 stack %.6f\n", stage,
              mean(llv(t$y, t$eta_G_old)), mean(llv(t$y, t$eta_champ_old)), mean(llv(t$y, t$eta_G)), mean(llv(t$y, t$eta_champ))))
  fwrite(rbindlist(RES), "output/tables/fresh2025_r2.csv")
  rm(t); invisible(gc())
}
cat("Done.\n")
