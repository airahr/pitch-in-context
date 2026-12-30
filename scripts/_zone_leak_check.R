# _zone_leak_check.R
# Diagnostic (not part of the stack). The per-pitch strike-zone bounds (sz_top, sz_bot) are
# more spread out within a batter on takes than on swings (within-batter SD of zone height
# about 0.085 ft vs 0.04 ft in 2022-2025). te(plate_z_abs, plate_z_norm) can recover the
# per-pitch bounds, so part of the abs_height gain in the swing repair may be a leak.
# Test on 2023 (fit on in_sel, score on valid), base = r1 repair score:
#   A  te(plate_z_abs, plate_z_norm)            original block
#   B  te(plate_z_abs, zn_bat)                  zone bounds replaced by batter-season medians
#   D  s(d_top) + s(d_bot)                      pure leak: deviation of bounds from batter median
#   BD B + D
# About 15 minutes.
library(data.table); library(mgcv)
source("R/evaluation.R"); source("R/swing_data.R"); source("R/trajectory.R"); source("R/swing_features.R")
KEY <- c("game_pk", "at_bat_number", "pitch_number"); D_FT <- 28.75
d <- readRDS("data/processed/pitches.rds")
med <- d[!is.na(sz_top) & !is.na(sz_bot), .(top_b = median(sz_top), bot_b = median(sz_bot), n_b = .N), by = .(game_year, batter)]
cat("within-batter SD of zone height (ft), batters with 300+ pitches\n")
x <- merge(d[!is.na(sz_top)], med[n_b >= 300], by = c("game_year", "batter"))
x[, dh := (sz_top - sz_bot) - (top_b - bot_b)]
print(x[, .(n = .N, sd_dh = round(sd(dh), 3), share_exact = round(mean(abs(dh) < 1e-6), 3)), by = .(game_year, is_swing)][order(game_year, is_swing)])
if ("is_called_strike" %in% names(x))
  print(x[is_swing == FALSE, .(n = .N, sd_dh = round(sd(dh), 3)), by = .(game_year, is_called_strike)][order(game_year, is_called_strike)])
rm(x)

m <- prepare_swing_features(d, stage = "swing")
m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
set_projection(m, pmax(m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m$vy0, m$ay), 0))
base <- readRDS("data/processed/swing_baseline_repair_eta.rds")
m <- merge(m, base[, .(game_pk, at_bat_number, pitch_number, eta_B = eta_R)], by = KEY); rm(base)
if (!all(c("sz_top", "sz_bot") %in% names(m))) m <- merge(m, d[, c(KEY, "sz_top", "sz_bot"), with = FALSE], by = KEY)
m[, bat_i := as.integer(as.character(batter))]; setnames(med, "batter", "bat_i")
m <- merge(m, med, by = c("game_year", "bat_i"))
m[, plate_z_abs := plate_z]
m[, zn_bat := (plate_z - bot_b) / (top_b - bot_b)]
m[, d_top := sz_top - top_b]; m[, d_bot := sz_bot - bot_b]
clamp_cols(m, c("plate_z_abs", "zn_bat", "d_top", "d_bot"))
m[, count_state := factor(count_state)]
m <- m[game_year == 2023 & !is.na(d_top) & !is.na(d_bot)]
cat("rows", nrow(m), "\n")
F <- list(A = "te(plate_z_abs, plate_z_norm, k = c(6, 6))",
          B = "te(plate_z_abs, zn_bat, k = c(6, 6))",
          D = "s(d_top, k = 8) + s(d_bot, k = 8)",
          BD = "te(plate_z_abs, zn_bat, k = c(6, 6)) + s(d_top, k = 8) + s(d_bot, k = 8)")
fit1 <- function(rhs) {
  f <- as.formula(paste("y ~ count_state + pitch_type + offset(eta_B)", if (nzchar(rhs)) paste("+", rhs)))
  res <- parallel::mclapply(sort(unique(m$hand_group)), function(g) {
    tr <- droplevels(m[in_sel == TRUE & hand_group == g]); idx <- which(m$hand_group == g); nd <- copy(m[idx])
    fit <- bam(f, family = binomial, data = tr, discrete = TRUE)
    for (v in c("count_state", "pitch_type")) { lv <- levels(tr[[v]]); z <- as.character(nd[[v]])
      z[!z %in% lv] <- names(which.max(table(tr[[v]]))); set(nd, j = v, value = factor(z, levels = lv)) }
    list(idx = idx, eta = as.numeric(predict(fit, nd, type = "link")))
  }, mc.cores = 4)
  eta <- rep(NA_real_, nrow(m)); for (r in res) eta[r$idx] <- r$eta; stopifnot(!anyNA(eta)); eta
}
va <- m$split == "valid"
e0 <- fit1("")
E <- lapply(F, fit1)
cmp <- function(a, b, lab) { r <- bootstrap_ll_diff(m$y[va], plogis(a[va]), plogis(b[va]), m$game_pk[va])
  cat(sprintf("%-34s %.6f [%.6f, %.6f]\n", lab, r[[1]], r[[2]], r[[3]])) }
cat("valid rows", sum(va), "\n")
cmp(E$A, e0, "A original vs recalibration")
cmp(E$B, e0, "B batter-median zone vs recal")
cmp(E$D, e0, "D bound deviations only vs recal")
cmp(E$BD, E$B, "BD vs B (leak on top of B)")
cmp(E$A, E$B, "A vs B")
cat("Done.\n")
