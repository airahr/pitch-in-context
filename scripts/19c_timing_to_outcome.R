# 19c_timing_to_outcome.R
# What: put whiff / foul / in play on one axis - how far and which way the swing was
#   off in time - and ask how much of the sequence effect on the swing's result runs
#   through timing. Stage-4 scaffolding: nothing upstream is chosen from this.
# How (swings with bat tracking, fit 2025, read 2026):
#   timing error  e  = outcome - baseline prediction (current pitch, count, players)
#   sequence shift q = 19a final prediction with the last-swing-depth term removed
#                      minus the baseline prediction (what the earlier pitches are
#                      expected to do to this swing's timing; known before the swing)
#   A. mechanics (descriptive): by bins of e, the share of whiffs, fouls among contact,
#      squared-up ratio and exit speed in play, miss distance on whiffs.
#   B. prediction: binomial baseline (same terms as 19a) for whiff and for foul given
#      contact; on top of it as an offset, (i) s(q_iy) + s(q_adir) only, (ii) the 19a
#      sequence blocks fitted directly. 2026 log loss gains with two-way CI; the ratio
#      (i)/(ii) is the share of the sequence effect that goes through timing.
# Caveats: e is measured on the swing itself, so part A describes mechanics and is not
#   a prediction. q on 2025 rows comes from fits trained on those rows.
# Output: output/tables/timing_outcome_{bins,gains}.csv. Runtime ~1.5 h.

library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R"); source("R/swing_features.R")
source("R/surprisal.R"); source("R/sequence_features.R"); source("R/sequence_models.R")
source("R/season_pipeline.R"); source("R/champion.R")
CORES <- 4
source("R/timing.R")
dir.create("models/timing", showWarnings = FALSE, recursive = TRUE)

m <- timing_table()
setorder(m, game_pk, at_bat_number, pitch_number)
all25 <- m$split != "test"
F_Q <- "models/timing/outcome_shift.rds"
if (file.exists(F_Q)) q <- readRDS(F_Q) else {
  q <- m[, CHAMPION$key, with = FALSE]
  for (v in c("iy", "adir")) {
    p0 <- fit_pred(m, v, character(0), all25)$p
    res <- parallel::mclapply(sort(unique(m$hand_group)), function(g) {
      fit <- readRDS(paste0("models/timing/", v, "_", g, ".rds"))
      trd <- droplevels(m[all25 & hand_group == g]); idx <- which(m$hand_group == g)
      z <- copy(m[idx]); z[, `:=`(has_siy = 0, siy = 0)]
      list(idx = idx, p = as.numeric(predict_with_unseen(fit, trd, z, re_vars = RE, type = "link")))
    }, mc.cores = CORES)
    bad <- vapply(res, inherits, logical(1), "try-error"); if (any(bad)) stop(res[[which(bad)[1]]])
    p1 <- rep(NA_real_, nrow(m)); for (r in res) p1[r$idx] <- r$p
    stopifnot(!anyNA(p0), !anyNA(p1))
    set(q, j = paste0("e_", v), value = m[[v]] - p0); set(q, j = paste0("q_", v), value = p1 - p0)
    cat(sprintf("[%s] 2026: sd of timing error %.3f | sd of sequence shift %.3f | corr(shift, error) %.3f\n", v,
                sd(q[[paste0("e_", v)]][!all25]), sd(q[[paste0("q_", v)]][!all25]),
                cor(q[[paste0("e_", v)]][!all25], q[[paste0("q_", v)]][!all25])))
  }
  saveRDS(q, F_Q)
}
m <- cbind(m, q[, .(e_iy, q_iy, e_adir, q_adir)]); rm(q)
for (v in c("q_iy", "q_adir")) { b <- quantile(m[[v]][all25], c(.005, .995)); set(m, j = v, value = pmin(pmax(m[[v]], b[1]), b[2])) }
set(m, j = "whiff", value = as.numeric(m[["y"]]))
m[, `:=`(foul = as.numeric(is_foul), inplay = as.numeric(is_inplay))]

## A. mechanics: outcome mix along the timing error (2026)
ts <- m[split == "test"]
bins <- rbindlist(lapply(c("e_iy", "e_adir", "q_iy", "q_adir"), function(v) {
  z <- copy(ts); set(z, j = "bin", value = cut(z[[v]], unique(quantile(z[[v]], seq(0, 1, .05))), include.lowest = TRUE, labels = FALSE))
  set(z, j = "val", value = z[[v]])
  z[, .(var = v, mid = median(val), n = .N, whiff = mean(whiff), foul_given_contact = sum(foul) / sum(1 - whiff),
        inplay = mean(inplay), sq = mean(sq, na.rm = TRUE), exit_speed = mean(launch_speed[inplay == 1], na.rm = TRUE),
        miss_in = median(miss_distance[whiff == 1], na.rm = TRUE)), by = bin][order(bin)]
}))
fwrite(bins, "output/tables/timing_outcome_bins.csv")
for (v in c("e_iy", "e_adir", "q_iy", "q_adir")) { cat("\n--", v, "(2026, 20 bins) --\n"); print(bins[var == v, lapply(.SD, round, 3), .SDcols = -c("var")][seq(1, .N, 2)]) }

## B. prediction: how much of the sequence effect on the result runs through timing
fit_bin <- function(x, yv, blocks, tr) {
  f <- fml(yv, blocks)
  res <- parallel::mclapply(sort(unique(x$hand_group)), function(g) {
    trd <- droplevels(x[tr & hand_group == g]); fit <- bam(f, data = trd, family = binomial(), discrete = TRUE)
    idx <- which(x$hand_group == g)
    list(idx = idx, p = as.numeric(predict_with_unseen(fit, trd, x[idx], re_vars = RE, type = "link")))
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error"); if (any(bad)) stop(res[[which(bad)[1]]])
  p <- rep(NA_real_, nrow(x)); for (r in res) p[r$idx] <- r$p
  stopifnot(!anyNA(p)); p
}
ll <- function(yy, eta) -(yy * plogis(eta, log.p = TRUE) + (1 - yy) * plogis(-eta, log.p = TRUE))
SEQ <- c("lag_velo", "lag_geo", "lag_vec", "lag_out", "pa_velo", "last_swing", "game")
BLOCKS$last_swing <- "has_sw + s(dv_sw, by = has_sw, k = 8)"      # without the last-swing depth
GAINS <- list()
for (o in c("whiff", "foul")) {
  x <- if (o == "whiff") copy(m) else m[whiff == 0]
  tr <- x$split != "test"; te <- !tr; yy <- x[[o]]
  t0 <- Sys.time()
  eta0 <- fit_bin(x, o, character(0), tr)
  eta2 <- fit_bin(x, o, SEQ, tr)
  set(x, j = "eta0", value = eta0)   # not x[, eta0 := eta0]: on the second pass the column from the first pass would win
  f1 <- bam(as.formula(paste(o, "~ offset(eta0) + s(q_iy, k = 8) + s(q_adir, k = 8)")), data = x[tr], family = binomial(), discrete = TRUE)
  eta1 <- as.numeric(predict(f1, x, type = "link"))
  cat(sprintf("\n[%s] n 2026 %d, rate %.3f | baseline log loss %.5f  (%.0f min)\n", o, sum(te), mean(yy[te]), mean(ll(yy[te], eta0[te])),
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  print(round(summary(f1)$s.table, 3))
  for (cmp in list(list("timing shift only", eta1, eta0), list("sequence blocks direct", eta2, eta0))) {
    dv <- ll(yy[te], cmp[[2]][te]) - ll(yy[te], cmp[[3]][te]); tw <- pigeon_ci(dv, x$batter[te], x$pitcher[te])
    cat(sprintf("[%s] %-24s %.6f [twoway %.6f, %.6f]\n", o, cmp[[1]], mean(dv), tw[1], tw[2]))
    GAINS[[paste(o, cmp[[1]])]] <- data.table(outcome = o, model = cmp[[1]], n = sum(te), ll_base = mean(ll(yy[te], eta0[te])),
                                               diff = mean(dv), twoway_lo = tw[1], twoway_hi = tw[2])
  }
  g <- rbindlist(GAINS); fwrite(g, "output/tables/timing_outcome_gains.csv")
  cat(sprintf("[%s] share of the sequence gain reached by the timing shift alone: %.0f%%\n", o,
              100 * g[outcome == o & model == "timing shift only", diff] / g[outcome == o & model == "sequence blocks direct", diff]))
}
cat("\nDone.\n")
