# 29c_timing_offset.R
# What: how much of the size of a mis-hit is timing. Outcomes (the "absolute offset"):
#   lmd   = log1p(miss_distance) on whiffs (29a)            md = miss distance in inches (capped)
#   avoff = |launch_angle - attack_angle| on contact (29b)  voff = the signed version, for reference
#   Added regressor: the timing error of that swing, (e_iy, e_adir) = contact depth and bat direction minus what
#   the pitch-only model expects (19c cache models/timing/outcome_shift.rds), as one surface te(e_iy, e_adir).
# Questions: (1) R2 of the offset with the pitch only vs pitch + timing error; shape along the timing error.
#   (2) does the sequence effect on the offset (29a / 29b kept blocks) survive once timing error is in?
# Model: gaussian bam by hand group (R/timing.R), fit on all 2025, one read of 2026, two-way CI.
# Caveat: timing error is measured during the swing - descriptive, not predictive. Scaffolding only.
# Time: about 1 hour.
library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R"); source("R/swing_features.R")
source("R/surprisal.R"); source("R/sequence_features.R"); source("R/sequence_models.R")
source("R/season_pipeline.R"); source("R/champion.R"); source("R/timing.R")
if (nzchar(Sys.getenv("SMOKE"))) stop("no smoke mode: uses the cached full timing table")
CORES <- 4
m <- timing_table()
q <- readRDS("models/timing/outcome_shift.rds")
m <- merge(m, q[, .(game_pk, at_bat_number, pitch_number, e_iy, e_adir)], by = c("game_pk", "at_bat_number", "pitch_number"))
stopifnot(!anyNA(m$e_iy), !anyNA(m$e_adir))
for (v in c("e_iy", "e_adir")) { b <- quantile(m[[v]][m$split != "test"], c(.005, .995)); set(m, j = v, value = pmin(pmax(m[[v]], b[1]), b[2])) }
BLOCKS$timing <- "te(e_iy, e_adir, k = c(7, 7))"
cap <- quantile(m[split != "test" & y == 1, miss_distance], .995, na.rm = TRUE)
set(m, j = "md", value = pmin(m$miss_distance, cap)); set(m, j = "lmd", value = log1p(m$miss_distance))
set(m, j = "voff", value = pmax(pmin(m$launch_angle - m$attack_angle, 80), -80)); set(m, j = "avoff", value = abs(m$voff))
SPEC <- list(md = c("last_swing", "game"), lmd = c("lag_velo", "lag_vec", "last_swing", "game"), avoff = character(0), voff = "lag_vec")

OUT <- list(); BIN <- list()
for (yn in names(SPEC)) {
  x <- if (yn %in% c("md", "lmd")) m[y == 1 & !is.na(miss_distance)] else m[y == 0 & !is.na(voff)]
  tr <- x$split != "test"; te <- !tr; yy <- x[[yn]]; sq <- SPEC[[yn]]
  p0 <- fit_pred(x, yn, character(0), tr)$p
  p1 <- fit_pred(x, yn, "timing", tr)$p
  mse <- function(p) mean((yy[te] - p[te])^2); r2 <- function(p) 1 - mse(p) / var(yy[te])
  cmp <- function(lab, pn, po) {
    dv <- (yy[te] - pn[te])^2 - (yy[te] - po[te])^2; tw <- pigeon_ci(dv, x$batter[te], x$pitcher[te])
    cat(sprintf("[%s] %-34s %.5f [twoway %.5f, %.5f]\n", yn, lab, mean(dv), tw[1], tw[2]))
    OUT[[paste(yn, lab)]] <<- data.table(outcome = yn, comparison = lab, n_2026 = sum(te), diff = mean(dv), twoway_lo = tw[1], twoway_hi = tw[2])
  }
  cat(sprintf("\n==== %s: n 2026 %d | R2 pitch only %.4f | + timing error %.4f\n", yn, sum(te), r2(p0), r2(p1)))
  cmp("timing vs pitch only", p1, p0)
  if (length(sq)) {
    p2 <- fit_pred(x, yn, sq, tr)$p; p3 <- fit_pred(x, yn, c("timing", sq), tr)$p
    cat(sprintf("[%s] R2 + sequence %.4f | + timing + sequence %.4f\n", yn, r2(p2), r2(p3)))
    cmp("sequence vs pitch only", p2, p0); cmp("sequence given timing", p3, p1)
  }
  OUT[[paste(yn, "r2")]] <- data.table(outcome = yn, comparison = "R2 pitch only / + timing", n_2026 = sum(te), diff = r2(p1) - r2(p0), twoway_lo = r2(p0), twoway_hi = r2(p1))
  fwrite(rbindlist(OUT), "output/tables/timing_offset_gains.csv")
  ## shape: mean outcome and mean pitch-only residual along each timing error (2026, 10 bins)
  z <- x[te]; set(z, j = "res", value = yy[te] - p0[te]); set(z, j = "yy", value = yy[te])
  for (v in c("e_iy", "e_adir")) {
    set(z, j = "bin", value = cut(z[[v]], unique(quantile(z[[v]], seq(0, 1, .1))), include.lowest = TRUE, labels = FALSE)); set(z, j = "val", value = z[[v]])
    b <- z[, .(outcome = yn, var = v, mid = median(val), n = .N, mean_y = mean(yy), resid = mean(res)), by = bin][order(bin)]
    BIN[[paste(yn, v)]] <- b; cat("--", v, "\n"); print(b[, .(mid = round(mid, 1), n, mean_y = round(mean_y, 3), resid = round(resid, 3))])
  }
  fwrite(rbindlist(BIN), "output/tables/timing_offset_bins.csv")
}
cat("\nDone.\n")
