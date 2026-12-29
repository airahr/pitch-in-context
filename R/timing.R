# timing.R
# Shared pieces of the timing / contact-point analysis (19a, 19b): the swing table
# with bat-tracking outcomes and sequence features, the baseline and block formulas,
# the per-hand-group fit and the two bootstrap CIs. Copied from 19a as it ran on
# 2026-12-29 (19a keeps its own inline copy as the record of that run); new timing
# scripts should source this file instead of copying again.

TIMING_TAB <- "data/processed/timing_tab_2025_2026.rds"
timing_table <- function(SMOKE = FALSE, CORES = 4, KEY = CHAMPION$key) {
  if (!SMOKE && file.exists(TIMING_TAB)) return(readRDS(TIMING_TAB))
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
  
  if (!SMOKE) saveRDS(m, TIMING_TAB)
  m
}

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

