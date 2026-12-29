# 19d_timing_batter_level.R
# What: 19b showed that the batter's timing level moves between seasons by more than
#   the whole sequence effect. Does the sequence effect on timing (speed difference,
#   location vector, previous outcome, game; without the last-swing depth) survive once
#   a batter level that is updated within the season is in the model?
# How: e = outcome - baseline prediction, q = sequence shift (both cached by 19c in
#   models/timing/outcome_shift.rds; q excludes the last-swing-depth term).
#   Rolling batter level = exponentially weighted mean of the batter's game-mean e over
#   his earlier games of the season (half-life in games chosen on 2025 valid among
#   3, 10, 30), never using the current game. Offset-layer Gaussian fits on 2025:
#     L : e ~ s(level)            S : e ~ q (as measured)        LS : e - q ~ s(level)
#   2026: mse of baseline, L, S, LS; sequence effect given level = LS - L (two-way CI).
# Note: third look at 2026 for the timing outcomes (19a score, 19b and this diagnostic).
# Output: output/tables/timing_batter_level.csv. Runtime ~3 min.

library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R"); source("R/swing_features.R")
source("R/surprisal.R"); source("R/sequence_features.R"); source("R/sequence_models.R")
source("R/season_pipeline.R"); source("R/champion.R")
CORES <- 4
source("R/timing.R")

m <- timing_table(); setorder(m, game_pk, at_bat_number, pitch_number)
q <- readRDS("models/timing/outcome_shift.rds")
stopifnot(identical(m$game_pk, q$game_pk), identical(m$pitch_number, q$pitch_number))
x <- cbind(m[, .(game_pk, game_date, game_year, batter, pitcher, split)], q[, .(e_iy, q_iy, e_adir, q_adir)]); rm(m, q)

OUT <- list()
for (v in c("iy", "adir")) {
  set(x, j = "e", value = x[[paste0("e_", v)]]); set(x, j = "qq", value = x[[paste0("q_", v)]])
  gm <- x[, .(ge = mean(e), n = .N), by = .(batter, game_year, game_date, game_pk)]
  setorder(gm, batter, game_year, game_date, game_pk)
  for (h in c(3, 10, 30)) {
    a <- 0.5^(1 / h)
    gm[, paste0("lvl", h) := { num <- 0; den <- 0; o <- numeric(.N)
      for (i in seq_len(.N)) { o[i] <- if (den > 0) num / den else NA_real_; num <- a * num + n[i] * ge[i]; den <- a * den + n[i] }
      o }, by = .(batter, game_year)]
  }
  z <- merge(x, gm[, .(batter, game_pk, lvl3, lvl10, lvl30)], by = c("batter", "game_pk"))
  tr <- z$split == "train"; va <- z$split == "valid"; te <- z$split == "test"; a25 <- !te
  best <- NULL
  for (h in c(3, 10, 30)) {
    set(z, j = "lvl", value = z[[paste0("lvl", h)]]); z[, has := as.numeric(!is.na(lvl))]; z[has == 0, lvl := 0]
    f <- bam(e ~ has + s(lvl, by = has, k = 8), data = z[tr], discrete = TRUE)
    mv <- mean((z$e[va] - predict(f, z[va]))^2) - mean(z$e[va]^2)
    cat(sprintf("[%s] half-life %2d games: valid mse diff %.5f\n", v, h, mv))
    if (is.null(best) || mv < best$mv) best <- list(h = h, mv = mv)
  }
  set(z, j = "lvl", value = z[[paste0("lvl", best$h)]]); z[, has := as.numeric(!is.na(lvl))]; z[has == 0, lvl := 0]
  z[, eq := e - qq]
  fL  <- bam(e  ~ has + s(lvl, by = has, k = 8), data = z[a25], discrete = TRUE)
  fLS <- bam(eq ~ has + s(lvl, by = has, k = 8), data = z[a25], discrete = TRUE)
  t <- z[te]; e0 <- t$e^2; eS <- t$eq^2; eL <- (t$e - predict(fL, t))^2; eLS <- (t$eq - predict(fLS, t))^2
  cat(sprintf("[%s] chosen half-life %d | coverage 2026 %.3f | corr(level, e) 2026 %.3f\n", v, best$h, mean(t$has), t[has == 1, cor(lvl, e)]))
  cmp <- function(lab, a, b) {
    dv <- a - b; tw <- pigeon_ci(dv, t$batter, t$pitcher)
    cat(sprintf("[%s] %-32s %.5f [twoway %.5f, %.5f]\n", v, lab, mean(dv), tw[1], tw[2]))
    data.table(outcome = v, half_life = best$h, comparison = lab, mse_base = mean(e0), diff = mean(dv), twoway_lo = tw[1], twoway_hi = tw[2])
  }
  OUT[[v]] <- rbind(cmp("batter level alone", eL, e0), cmp("sequence shift alone", eS, e0),
                    cmp("sequence shift | batter level", eLS, eL), cmp("level + sequence", eLS, e0))
  fwrite(rbindlist(OUT), "output/tables/timing_batter_level.csv")
}
cat("\nDone.\n")
