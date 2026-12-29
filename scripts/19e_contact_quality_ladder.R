# 19e_contact_quality_ladder.R
# What: stage 4 (quality of contact) with continuous targets. For balls in play, how
#   much of exit speed, launch angle and xwOBA-on-contact is explained by
#     M0 what is known before the swing (pitch, count, players),
#     M1 M0 + the pitch sequence (19a blocks, without the last-swing depth),
#     M2 M0 + the swing as measured (bat speed, swing length, attack angle, path tilt,
#        and the timing errors e_iy, e_adir from 19c).
#   M2 uses information measured during the swing: it describes mechanics, it is not a
#   forecast. Stage-4 scaffolding: nothing upstream is chosen from this.
# How: Gaussian bam per hand group, fit on 2025, read on 2026 (two-way CI on the
#   squared-error differences). xwOBAcon is Savant's estimate from exit speed and angle.
# Output: output/tables/contact_quality_ladder{,_terms}.csv. Runtime ~40 min.

library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R"); source("R/swing_features.R")
source("R/surprisal.R"); source("R/sequence_features.R"); source("R/sequence_models.R")
source("R/season_pipeline.R"); source("R/champion.R")
CORES <- 4
source("R/timing.R")
KEY <- CHAMPION$key

m <- timing_table(); setorder(m, game_pk, at_bat_number, pitch_number)
q <- readRDS("models/timing/outcome_shift.rds")
stopifnot(identical(m$game_pk, q$game_pk), identical(m$pitch_number, q$pitch_number))
m <- cbind(m, q[, .(e_iy, e_adir)]); rm(q)
xw <- rbindlist(lapply(c(2025, 2026), function(yr) fread(sprintf("data/raw/stats_%d.csv", yr),
        select = c(KEY, "game_type", "estimated_woba_using_speedangle"))))[game_type == "R"][, game_type := NULL]
setnames(xw, "estimated_woba_using_speedangle", "xwcon")
m <- merge(m, unique(xw, by = KEY), by = KEY, all.x = TRUE); rm(xw)
x <- m[is_inplay == TRUE & !is.na(launch_speed) & !is.na(launch_angle) & !is.na(xwcon) & !is.na(attack_angle) & !is.na(swing_path_tilt)]; rm(m)
setnames(x, c("launch_speed", "launch_angle"), c("ev", "la"))
MECH <- c("bat_speed", "swing_length", "attack_angle", "swing_path_tilt", "e_iy", "e_adir")
for (v in MECH) { b <- quantile(x[split != "test"][[v]], c(.005, .995)); set(x, j = v, value = pmin(pmax(x[[v]], b[1]), b[2])) }
cat(sprintf("balls in play: 2025 %d | 2026 %d | mean ev %.1f, la %.1f, xwcon %.3f\n", x[split != "test", .N], x[split == "test", .N],
            mean(x$ev), mean(x$la), mean(x$xwcon)))

BLOCKS$last_swing <- "has_sw + s(dv_sw, by = has_sw, k = 8)"
BLOCKS$mech <- paste("s(bat_speed, k = 8) + s(swing_length, k = 8) + s(attack_angle, k = 8) + s(swing_path_tilt, k = 8)",
                     "+ te(e_iy, e_adir, k = c(6, 6)) + ti(e_iy, attack_angle, k = c(5, 5)) + ti(bat_speed, e_iy, k = c(5, 5))")
SEQ <- c("lag_velo", "lag_geo", "lag_vec", "lag_out", "pa_velo", "last_swing", "game")
tr <- x$split != "test"; te <- !tr
OUT <- list(); TERMS <- list()
for (tg in c("ev", "la", "xwcon")) {
  t0 <- Sys.time(); yy <- x[[tg]]
  p0 <- fit_pred(x, tg, character(0), tr, save = paste0("models/timing/q_", tg, "_M0"))
  p1 <- fit_pred(x, tg, SEQ, tr)$p
  p2 <- fit_pred(x, tg, "mech", tr, save = paste0("models/timing/q_", tg, "_M2"))
  e0 <- (yy[te] - p0$p[te])^2; e1 <- (yy[te] - p1[te])^2; e2 <- (yy[te] - p2$p[te])^2; v <- var(yy[te])
  cat(sprintf("\n[%s] 2026 sd %.4f | R2: before the swing %.4f | + sequence %.4f | + measured swing %.4f  (%.0f min)\n", tg, sqrt(v),
              1 - mean(e0) / v, 1 - mean(e1) / v, 1 - mean(e2) / v, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  for (cmp in list(list("sequence vs before-swing", e1 - e0), list("measured swing vs before-swing", e2 - e0))) {
    tw <- pigeon_ci(cmp[[2]], x$batter[te], x$pitcher[te])
    cat(sprintf("[%s] %-32s mse diff %.6f [twoway %.6f, %.6f]  (%.2f%% of residual)\n", tg, cmp[[1]], mean(cmp[[2]]), tw[1], tw[2],
                100 * mean(cmp[[2]]) / mean(e0)))
    OUT[[paste(tg, cmp[[1]])]] <- data.table(target = tg, comparison = cmp[[1]], n = sum(te), var_y = v, mse_base = mean(e0),
                                             r2_base = 1 - mean(e0) / v, diff = mean(cmp[[2]]), twoway_lo = tw[1], twoway_hi = tw[2])
  }
  TERMS[[tg]] <- rbind(cbind(target = tg, model = "M0", p0$st), cbind(target = tg, model = "M2", p2$st))[!grepl("batter|pitcher", term)]
  fwrite(rbindlist(OUT), "output/tables/contact_quality_ladder.csv")
  fwrite(rbindlist(TERMS), "output/tables/contact_quality_ladder_terms.csv")
  print(TERMS[[tg]][model == "M2", .(F = round(sum(F), 1)), by = term][order(-F)][1:12])
}
cat("\nDone.\n")
