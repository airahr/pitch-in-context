# 25a_contact_distribution.R
# What: stage 4 (quality of contact), second pass. Predict xwOBA-on-contact through the
#   DISTRIBUTION of exit speed and launch angle instead of as a mean, and add how well the
#   swing plane matches the incoming pitch.
# Why: 19e predicted xwOBAcon directly and got 2026 R2 0.036 before the swing, 0.055 with the
#   measured swing, although exit speed (0.24 / 0.39) and launch angle (0.15 / 0.25) are far
#   more predictable. xwOBAcon is a sharply non-linear function of the two (the barrel zone),
#   so a mean model throws that structure away.
# Models (all GAMs; fit on 2025, read once on 2026; in-play balls with bat tracking):
#   W(ev, la)   the xwOBA surface: cell means on a 1 mph x 2 deg grid, GAM te() where sparse
#   direct      xwcon ~ covariates (19e)
#   resample    E[W(ev_hat + r_ev, la_hat + r_la)], residual pairs drawn from the 2025
#               out-of-fold residuals of the same (ev_hat, la_hat) quintile cell
#   index       xwcon ~ te(ev_hat, la_hat), trained on out-of-fold ev_hat, la_hat
#   index+      xwcon ~ te(ev_hat, la_hat) + s(direct prediction)
#   covariate sets: M0 before the swing | M2 + measured swing (19e) |
#                   M3 = M2 + plane: te(attack_angle, vaa), ti(attack_angle, plate_z),
#                        ti(swing_path_tilt, plate_z), ti(adir, haa)
#   M2 / M3 use quantities measured during the swing: they describe mechanics, not a forecast.
# Scaffolding (stage 4): nothing upstream is chosen from this. 2026 has been read for
#   contact-quality outcomes before (19e); this is another descriptive read.
# Output: output/tables/contact_distribution{,_deciles}.csv. Runtime ~1.5 h. SMOKE=1: 400 games.

library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R"); source("R/swing_features.R")
source("R/surprisal.R"); source("R/sequence_features.R"); source("R/sequence_models.R")
source("R/season_pipeline.R"); source("R/champion.R")
CORES <- 4
source("R/timing.R")
KEY <- CHAMPION$key
SMOKE <- nzchar(Sys.getenv("SMOKE")); sfx <- if (SMOKE) "_smoke" else ""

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
if (SMOKE) { set.seed(1); x <- x[game_pk %in% x[, .(g = unique(game_pk)), by = game_year][, sample(g, 400), by = game_year]$V1] }
MECH <- c("bat_speed", "swing_length", "attack_angle", "swing_path_tilt", "e_iy", "e_adir", "vaa", "haa", "adir")
for (v in MECH) { b <- quantile(x[split != "test"][[v]], c(.005, .995)); set(x, j = v, value = pmin(pmax(x[[v]], b[1]), b[2])) }
tr <- x$split != "test"; te <- !tr
set.seed(25); g <- unique(x$game_pk[tr]); fold <- fifelse(x$game_pk %in% sample(g, length(g) %/% 2), 1L, 2L); fold[te] <- 0L
cat(sprintf("balls in play: 2025 %d | 2026 %d | mean ev %.1f, la %.1f, xwcon %.3f\n", sum(tr), sum(te), mean(x$ev), mean(x$la), mean(x$xwcon)))

BLOCKS$mech <- paste("s(bat_speed, k = 8) + s(swing_length, k = 8) + s(attack_angle, k = 8) + s(swing_path_tilt, k = 8)",
                     "+ te(e_iy, e_adir, k = c(6, 6)) + ti(e_iy, attack_angle, k = c(5, 5)) + ti(bat_speed, e_iy, k = c(5, 5))")
BLOCKS$plane <- paste("s(vaa, k = 8) + s(haa, k = 8) + s(adir, k = 8) + ti(attack_angle, vaa, k = c(5, 5)) + ti(attack_angle, plate_z, k = c(5, 5))",
                      "+ ti(swing_path_tilt, plate_z, k = c(5, 5)) + ti(adir, haa, k = c(5, 5))")
SETS <- list(M0 = character(0), M2 = "mech", M3 = c("mech", "plane"))

## the xwOBA surface W(ev, la), from 2025
wd <- x[tr, .(ev, la, xwcon)]
wg <- bam(xwcon ~ te(ev, la, k = c(20, 25)), data = wd, discrete = TRUE)
EVG <- seq(5, 125, by = 1); LAG <- seq(-90, 90, by = 2)
cell <- wd[, .(w = mean(xwcon), n = .N), by = .(ie = findInterval(ev, EVG), il = findInterval(la, LAG))]
gr <- CJ(ie = seq_along(EVG), il = seq_along(LAG)); gr[, `:=`(ev = EVG[ie] + 0.5, la = LAG[il] + 1)]
gr[, wgam := pmin(pmax(as.numeric(predict(wg, gr)), 0), 2.1)]
gr <- merge(gr, cell, by = c("ie", "il"), all.x = TRUE); gr[, W := fifelse(!is.na(n) & n >= 8, w, wgam)]
WM <- matrix(gr[order(il, ie)]$W, nrow = length(EVG))
W <- function(ev, la) WM[cbind(pmin(pmax(findInterval(ev, EVG), 1), length(EVG)), pmin(pmax(findInterval(la, LAG), 1), length(LAG)))]
v <- var(x$xwcon[te])
cat(sprintf("W surface on 2026: R2 of xwcon given the realised ev, la = %.4f (ceiling of this route)\n", 1 - mean((x$xwcon[te] - W(x$ev[te], x$la[te]))^2) / v))

## location models with out-of-fold predictions for 2025
cf <- function(tg, blocks) {
  p <- fit_pred(x, tg, blocks, tr)$p                       # full 2025 fit: used for 2026
  for (k in 1:2) { pk <- fit_pred(x, tg, blocks, tr & fold != k)$p; p[fold == k] <- pk[fold == k] }
  p
}
OUT <- list(); DEC <- list(); PRED <- list()
r2 <- function(p) 1 - mean((x$xwcon[te] - p[te])^2) / v
for (s in names(SETS)) {
  t0 <- Sys.time()
  x[, `:=`(eh = cf("ev", SETS[[s]]), lh = cf("la", SETS[[s]]), dh = cf("xwcon", SETS[[s]]))]
  cat(sprintf("\n[%s] 2026 R2: ev %.4f | la %.4f | xwcon direct %.4f\n", s, 1 - mean((x$ev - x$eh)[te]^2) / var(x$ev[te]),
              1 - mean((x$la - x$lh)[te]^2) / var(x$la[te]), r2(x$dh)))
  # resample: residual pairs from the same quintile cell of (ev_hat, la_hat)
  qe <- quantile(x$eh[tr], 1:4 / 5); ql <- quantile(x$lh[tr], 1:4 / 5)
  cl <- findInterval(x$eh, qe) * 5L + findInterval(x$lh, ql)
  set.seed(1); K <- if (SMOKE) 50 else 200; ps <- numeric(nrow(x))
  for (cc in unique(cl)) {
    src <- which(tr & cl == cc); tgt <- which(cl == cc)
    re <- x$ev[src] - x$eh[src]; rl <- x$la[src] - x$lh[src]
    acc <- numeric(length(tgt))
    for (k in seq_len(K)) { j <- sample.int(length(src), length(tgt), replace = TRUE); acc <- acc + W(x$eh[tgt] + re[j], x$lh[tgt] + rl[j]) }
    ps[tgt] <- acc / K
  }
  # index models on the out-of-fold location predictions
  fi <- bam(xwcon ~ te(eh, lh, k = c(8, 8)), data = x[tr], discrete = TRUE)
  fj <- bam(xwcon ~ te(eh, lh, k = c(8, 8)) + s(dh, k = 8), data = x[tr], discrete = TRUE)
  P <- list(direct = x$dh, resample = ps, index = as.numeric(predict(fi, x)), `index+` = as.numeric(predict(fj, x)))
  for (nm in names(P)) {
    d <- (x$xwcon[te] - P[[nm]][te])^2 - (x$xwcon[te] - P$direct[te])^2
    tw <- if (nm == "direct") c(NA, NA) else pigeon_ci(d, x$batter[te], x$pitcher[te], if (SMOKE) 200 else 2000)
    cat(sprintf("[%s] %-9s R2 %.4f | sd of prediction %.4f | mse vs direct %.6f [twoway %.6f, %.6f]\n", s, nm, r2(P[[nm]]), sd(P[[nm]][te]), mean(d), tw[1], tw[2]))
    OUT[[paste(s, nm)]] <- data.table(set = s, model = nm, n = sum(te), r2 = r2(P[[nm]]), sd_pred = sd(P[[nm]][te]),
                                      mse_vs_direct = mean(d), twoway_lo = tw[1], twoway_hi = tw[2])
    dc <- data.table(p = P[[nm]][te], y = x$xwcon[te]); dc[, dec := cut(rank(p, ties.method = "first"), 10, labels = FALSE)]
    DEC[[paste(s, nm)]] <- dc[, .(set = s, model = nm, n = .N, predicted = mean(p), observed = mean(y)), by = dec][order(dec)]
  }
  PRED[[s]] <- P[["index+"]]
  print(dcast(rbindlist(DEC)[set == s & model %in% c("direct", "index+")], dec ~ model, value.var = c("predicted", "observed"))[, lapply(.SD, round, 3)])
  fwrite(rbindlist(OUT), paste0("output/tables/contact_distribution", sfx, ".csv"))
  fwrite(rbindlist(DEC), paste0("output/tables/contact_distribution_deciles", sfx, ".csv"))
  cat(sprintf("  (%.0f min)\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
for (cmp in list(c("M2", "M0"), c("M3", "M2"))) {
  d <- (x$xwcon[te] - PRED[[cmp[1]]][te])^2 - (x$xwcon[te] - PRED[[cmp[2]]][te])^2
  tw <- pigeon_ci(d, x$batter[te], x$pitcher[te], if (SMOKE) 200 else 2000)
  cat(sprintf("[index+] %s vs %s: mse %.6f [twoway %.6f, %.6f]\n", cmp[1], cmp[2], mean(d), tw[1], tw[2]))
}
cat("\nDone.\n")
