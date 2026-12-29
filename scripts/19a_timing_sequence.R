# 19a_timing_sequence.R
# Does the pitch sequence move the batter's TIMING and contact, measured directly?
# Until now the contact stage only saw whiff vs contact. Savant bat tracking
# (2025-26, ~97% of swings, including whiffs and fouls) gives where the bat met
# the ball (or came closest to it):
#   iy    intercept_ball_minus_batter_pos_y_inches. Larger = met further out in
#         front = earlier swing (checked: off-speed 36.7 vs fastballs 24.8 in,
#         correlation with pull angle +0.38). 1 inch is about 0.7 ms.
#   adir  attack_direction, degrees; negative = bat pointing to the pull side.
#   sq    squared-up ratio on balls in play: exit speed / (1.23 bat speed +
#         0.2116 pitch speed at the plate). Stand-in for "where on the bat".
# Models: Gaussian GAM per hand group (mgcv bam). Baseline = current pitch only
# (type, count, speed, location, movement, their interactions, batter, batter x
# pitch type and pitcher random effects). Sequence blocks are added jointly:
#   lag_velo    speed change from the previous pitch
#   lag_geo     decision-plane and plate distance to the previous pitch
#   lag_vec     plate vector from the previous pitch (toward batter, up)
#   lag_out     outcome of the previous pitch
#   pa_velo     speed vs the mean of all earlier pitches of this plate appearance
#   last_swing  speed vs the last swung pitch, and that swing's contact depth
#   game        times faced, speed vs earlier plate appearances against this pitcher
# Protocol: tracking exists only from 2025, so fit on 2025, forward selection on a
# held-out 20% of 2025 games (game bootstrap of squared-error difference), final
# fit on all 2025, one scoring on 2026 (game + two-way batter x pitcher CI).
# 2025 is used here as training data for new outcomes; the frozen swing / whiff
# stacks are not scored on it.
# Output: data/processed/bat_tracking_2025_2026.rds, output/tables/timing_sequence_
# {selection,final,terms,dose}.csv, models/timing/. Runtime ~40 min. SMOKE=1: 300 games a year.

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
source("R/champion.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
CORES <- 4
KEY   <- CHAMPION$key
dir.create("models/timing", showWarnings = FALSE, recursive = TRUE)

## 1. bat tracking columns from the raw files
F_TRK <- "data/processed/bat_tracking_2025_2026.rds"
if (file.exists(F_TRK)) trk <- readRDS(F_TRK) else {
  cols <- c(KEY, "game_type", "bat_speed", "swing_length", "attack_angle", "attack_direction", "swing_path_tilt",
            "intercept_ball_minus_batter_pos_x_inches", "intercept_ball_minus_batter_pos_y_inches", "miss_distance")
  trk <- rbindlist(lapply(c(2025, 2026), function(y) fread(sprintf("data/raw/stats_%d.csv", y), select = cols)))
  trk <- trk[game_type == "R" & !is.na(bat_speed)][, game_type := NULL]
  setnames(trk, c("intercept_ball_minus_batter_pos_x_inches", "intercept_ball_minus_batter_pos_y_inches", "attack_direction"),
           c("ix", "iy", "adir"))
  stopifnot(!anyDuplicated(trk, by = KEY))
  saveRDS(trk, F_TRK)
}
cat("tracking rows:", nrow(trk), "\n")

## 2. all pitches of both seasons, with sequence features built on every pitch
d <- rbindlist(lapply(c(2025, 2026), load_season))
d <- d[pa_complete == TRUE & has_physics == TRUE]
if (SMOKE) { set.seed(1); d <- d[game_pk %in% d[, .(g = unique(game_pk)), by = game_year][, sample(g, 300), by = game_year]$V1] }
setorder(d, game_pk, at_bat_number, pitch_number)
d <- merge(d, trk, by = KEY, all.x = TRUE); rm(trk)
setorder(d, game_pk, at_bat_number, pitch_number)
pos <- decision_position(d, champion_tau(d, "swing"))
sgn <- fifelse(d$stand == "L", 1, -1)                      # x positive = toward the batter
d[, `:=`(dpx = 12 * pos$x, dpz = 12 * pos$z, ppx = 12 * plate_x, ppz = 12 * plate_z, sgn = sgn)]
add_prev_outcome(d)
d[, `:=`(v1 = shift(release_speed), dpx1 = shift(dpx), dpz1 = shift(dpz), ppx1 = shift(ppx), ppz1 = shift(ppz)), by = pa_id]
d[, has_prev := as.numeric(!is.na(v1))]
d[, `:=`(dvelo = release_speed - v1, tunnel_in = sqrt((dpx - dpx1)^2 + (dpz - dpz1)^2),
         platesep_in = sqrt((ppx - ppx1)^2 + (ppz - ppz1)^2), lx = sgn * (ppx - ppx1), lz = ppz - ppz1)]
d[, prev_o := factor(fifelse(is.na(prev_out) | !prev_out %in% c("ball", "called_strike", "whiff", "foul"), "none", prev_out),
                     levels = c("none", "ball", "called_strike", "whiff", "foul"))]
# mean speed of all earlier pitches of the plate appearance
d[, dv_pa := release_speed - shift(cumsum(release_speed) / seq_len(.N)), by = pa_id]
# last swung pitch of the plate appearance: its speed and its contact depth
d[, sw := is_swing & !is_bunt]
d[, `:=`(sv = nafill(shift(fifelse(sw, release_speed, NA_real_)), "locf"),
         siy = nafill(shift(fifelse(sw, iy, NA_real_)), "locf")), by = pa_id]
d[, `:=`(has_sw = as.numeric(!is.na(sv)), has_siy = as.numeric(!is.na(siy)), dv_sw = release_speed - sv)]
# earlier plate appearances against the same pitcher in this game
pa <- d[, .(s = sum(release_speed), n = .N), by = .(game_pk, pitcher, batter, at_bat_number)]
setorder(pa, game_pk, pitcher, batter, at_bat_number)
pa[, `:=`(gs = shift(cumsum(s), fill = 0), gn = shift(cumsum(n), fill = 0), tf = pmin(seq_len(.N), 3L)), by = .(game_pk, pitcher, batter)]
d <- merge(d, pa[, .(game_pk, at_bat_number, gs, gn, tf)], by = c("game_pk", "at_bat_number")); rm(pa)
d[, `:=`(has_game = as.numeric(gn > 0), dv_game = release_speed - gs / pmax(gn, 1), times_faced = factor(tf))]
for (v in c("dvelo", "tunnel_in", "platesep_in", "lx", "lz", "dv_pa", "dv_sw", "siy", "dv_game")) set(d, which(is.na(d[[v]])), v, 0)
d[has_game == 0, dv_game := 0]
# pitch speed at the front of the plate (mph), for the squared-up ratio
d[, v_plate := { vy <- -sqrt(pmax(vy0^2 - 2 * ay * (50 - 17 / 12), 0)); sqrt((vx0 + ax * t_plate)^2 + vy^2 + (vz0 + az * t_plate)^2) / 1.46667 }]
d[, sq := pmin(launch_speed / (1.23 * bat_speed + 0.2116 * v_plate), 1.15)]
d[is_inplay == FALSE | is.na(launch_speed), sq := NA_real_]

## 3. swings with tracking
m <- prepare_swing_data(d, stage = "whiff", ref_year = 2025); rm(d); invisible(gc())
m <- m[!is.na(iy) & !is.na(adir)]
m[, `:=`(plate_x_arm = arm(plate_x, p_throws), hand_group = paste0(stand, "_", p_throws),
         count_state = factor(count_state), batter_pt = factor(paste(batter, pitch_type, sep = "_")))]
set.seed(2025)
g25 <- unique(m[game_year == 2025, game_pk]); gv <- sample(g25, round(0.2 * length(g25)))
m[, split := fifelse(game_year == 2026, "test", fifelse(game_pk %in% gv, "valid", "train"))]
CL <- c("release_speed", "plate_x_arm", "plate_z_norm", "plate_z", "pfx_x_arm", "pfx_z", "dvelo", "tunnel_in", "platesep_in",
        "lx", "lz", "dv_pa", "dv_sw", "siy", "dv_game")
for (v in CL) { b <- quantile(m[split != "test"][[v]], c(.005, .995)); set(m, j = v, value = pmin(pmax(m[[v]], b[1]), b[2])) }
cat(sprintf("swings with tracking: 2025 train %d, valid %d | 2026 %d | in play with exit speed %d\n",
            m[split == "train", .N], m[split == "valid", .N], m[split == "test", .N], m[!is.na(sq), .N]))
print(m[, .(n = .N, iy = round(mean(iy), 1), adir = round(mean(adir), 1), sq = round(mean(sq, na.rm = TRUE), 3)),
        by = .(grp = fifelse(pitch_type %in% c("FF", "SI", "FC"), "fastball", "other"), first = has_prev == 0)])

BASE <- paste("pitch_type + count_state + s(release_speed, k = 8) + s(plate_z, k = 6) + te(plate_x_arm, plate_z_norm, k = c(7, 7))",
              "+ te(pfx_x_arm, pfx_z, k = c(6, 6)) + ti(plate_x_arm, release_speed, k = c(5, 5)) + ti(plate_z_norm, release_speed, k = c(5, 5))",
              "+ ti(plate_z_norm, pfx_z, k = c(5, 5)) + ti(plate_x_arm, pfx_x_arm, k = c(5, 5))",
              "+ s(batter, bs = 're') + s(batter_pt, bs = 're') + s(pitcher, bs = 're')")
BLOCKS <- list(
  lag_velo   = "has_prev + s(dvelo, by = has_prev, k = 8)",
  lag_geo    = "te(tunnel_in, platesep_in, by = has_prev, k = c(5, 5))",
  lag_vec    = "te(lx, lz, by = has_prev, k = c(5, 5))",
  lag_out    = "prev_o",
  pa_velo    = "s(dv_pa, by = has_prev, k = 8)",
  last_swing = "has_sw + s(dv_sw, by = has_sw, k = 8) + has_siy + s(siy, by = has_siy, k = 8)",
  game       = "times_faced + s(dv_game, by = has_game, k = 8)")
RE <- c("batter", "batter_pt", "pitcher")
fml <- function(y, blocks) as.formula(paste(y, "~", BASE, if (length(blocks)) paste("+", paste(unlist(BLOCKS[blocks]), collapse = " + "))))
# one fit per hand group on the rows `tr`; prediction for every row of x
fit_pred <- function(x, y, blocks, tr, save = NULL) {
  f <- fml(y, blocks)
  res <- parallel::mclapply(sort(unique(x$hand_group)), function(g) {
    trd <- droplevels(x[tr & hand_group == g])
    fit <- bam(f, data = trd, discrete = TRUE)
    if (!is.null(save)) saveRDS(fit, paste0(save, "_", g, ".rds"))
    idx <- which(x$hand_group == g)
    list(idx = idx, p = as.numeric(predict_with_unseen(fit, trd, x[idx], re_vars = RE, type = "link")),
         st = if (!is.null(save)) data.table(group = g, term = rownames(summary(fit)$s.table), summary(fit)$s.table))
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error"); if (any(bad)) stop(res[[which(bad)[1]]])
  p <- rep(NA_real_, nrow(x)); for (r in res) p[r$idx] <- r$p
  stopifnot(!anyNA(p)); list(p = p, st = rbindlist(lapply(res, `[[`, "st")))
}
game_ci <- function(dv, game, B = 200) {
  set.seed(1); s <- rowsum(dv, game); n <- as.numeric(table(game)[rownames(s)])
  quantile(replicate(B, { i <- sample(length(n), replace = TRUE); sum(s[i]) / sum(n[i]) }), c(.025, .975))
}
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}

SEL <- list(); FIN <- list(); TERMS <- list(); DOSE <- list()
for (y in c("iy", "adir", "sq")) {
  cat("\n==== outcome:", y, "====\n")
  ok <- which(!is.na(m[[y]])); x <- m[ok]   # (inside m[...] the name y is m's own column)
  tr <- x$split == "train"; va <- x$split == "valid"; yy <- x[[y]]
  p_prev <- fit_pred(x, y, character(0), tr)$p
  cat(sprintf("[%s] valid: sd %.4f | baseline rmse %.4f (R2 %.3f)\n", y, sd(yy[va]), sqrt(mean((yy[va] - p_prev[va])^2)),
              1 - mean((yy[va] - p_prev[va])^2) / var(yy[va])))
  kept <- character(0)
  for (bl in names(BLOCKS)) {
    t0 <- Sys.time()
    p_new <- fit_pred(x, y, c(kept, bl), tr)$p
    dv <- (yy[va] - p_new[va])^2 - (yy[va] - p_prev[va])^2
    ci <- game_ci(dv, x$game_pk[va]); keep <- ci[2] < 0
    cat(sprintf("[%s] + %-10s (valid mse diff vs previous): %.5f [%.5f, %.5f] -> %s  (%.1f min)\n", y, bl, mean(dv), ci[1], ci[2],
                if (keep) "keep" else "drop", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    SEL[[paste(y, bl)]] <- data.table(outcome = y, block = bl, mse_diff_valid = mean(dv), ci_low = ci[1], ci_high = ci[2], kept = keep)
    if (keep) { kept <- c(kept, bl); p_prev <- p_new }
  }
  fwrite(rbindlist(SEL), paste0("output/tables/timing_sequence_selection", sfx, ".csv"))
  ## final: all 2025 -> 2026
  all25 <- x$split != "test"; te <- x$split == "test"
  p0 <- fit_pred(x, y, character(0), all25)$p
  f1 <- fit_pred(x, y, kept, all25, save = paste0("models/timing/", y, sfx))
  dv <- (yy[te] - f1$p[te])^2 - (yy[te] - p0[te])^2
  cg <- game_ci(dv, x$game_pk[te]); tw <- pigeon_ci(dv, x$batter[te], x$pitcher[te], if (SMOKE) 200 else 2000)
  mse0 <- mean((yy[te] - p0[te])^2); mse1 <- mean((yy[te] - f1$p[te])^2)
  cat(sprintf("[%s] kept: %s\n", y, paste(kept, collapse = ", ")))
  cat(sprintf("[%s] 2026: var %.4f | baseline mse %.4f (R2 %.4f) | + sequence mse %.4f (R2 %.4f)\n", y, var(yy[te]), mse0,
              1 - mse0 / var(yy[te]), mse1, 1 - mse1 / var(yy[te])))
  cat(sprintf("[%s] 2026 sequence effect (mse diff): %.5f | game [%.5f, %.5f] | twoway [%.5f, %.5f] | %.2f%% of baseline residual\n",
              y, mean(dv), cg[1], cg[2], tw[1], tw[2], 100 * mean(dv) / mse0))
  FIN[[y]] <- data.table(outcome = y, kept = paste(kept, collapse = "+"), n_2026 = sum(te), var_y = var(yy[te]), mse_base = mse0,
                         mse_seq = mse1, diff = mean(dv), game_lo = cg[1], game_hi = cg[2], twoway_lo = tw[1], twoway_hi = tw[2])
  fwrite(rbindlist(FIN), paste0("output/tables/timing_sequence_final", sfx, ".csv"))
  if (nrow(f1$st)) { TERMS[[y]] <- cbind(outcome = y, f1$st[!grepl("batter|pitcher", term)]); fwrite(rbindlist(TERMS), paste0("output/tables/timing_sequence_terms", sfx, ".csv")) }
  ## dose-response of the one-dimensional speed terms, pooled over hand groups (unit of y)
  for (g in sort(unique(x$hand_group))) {
    fit <- readRDS(paste0("models/timing/", y, sfx, "_", g, ".rds"))
    ref <- droplevels(x[all25 & hand_group == g])[1]
    for (v in intersect(c("dvelo", "dv_pa", "dv_sw", "dv_game", "siy"), all.vars(formula(fit)))) {
      grid <- ref[rep(1, 9)]
      vals <- if (v == "siy") quantile(x[has_siy == 1, siy], c(.02, .1, .25, .4, .5, .6, .75, .9, .98)) else c(-12, -9, -6, -3, 0, 3, 6, 9, 12)
      set(grid, j = v, value = as.numeric(vals))
      for (h in c("has_prev", "has_sw", "has_siy", "has_game")) set(grid, j = h, value = 1)
      tm <- predict(fit, grid, type = "terms")
      col <- grep(paste0("s\\(", v, "\\)"), colnames(tm), value = TRUE)
      DOSE[[paste(y, g, v)]] <- data.table(outcome = y, group = g, var = v, value = as.numeric(vals), effect = as.numeric(tm[, col[1]]),
                                           n = x[all25 & hand_group == g, .N])
    }
  }
  if (length(DOSE)) {
    ds <- rbindlist(DOSE)[, .(effect = weighted.mean(effect, n)), by = .(outcome, var, value)]
    fwrite(ds, paste0("output/tables/timing_sequence_dose", sfx, ".csv"))
    print(dcast(ds[outcome == y & var != "siy"], value ~ var, value.var = "effect")[, lapply(.SD, round, 3)])
    if (ds[outcome == y & var == "siy", .N]) print(ds[outcome == y & var == "siy", .(last_swing_depth = round(value, 1), effect = round(effect, 3))])
  }
  rm(x, f1); invisible(gc())
}
cat("Done.\n")
