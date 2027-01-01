# 29a_miss_distance.R
# What: on whiffs, how far the bat missed the ball (Savant miss_distance, inches; recorded for ~91% of
#   whiffs in 2025-26, never for contacted swings), regressed as a continuous outcome.
#   Question: does the pitch sequence change HOW FAR a whiff misses, beyond whether the swing whiffs?
# Why: the whiff stage treats whiff / contact as 0-1. This is the continuous side of the same swing.
# Model: Gaussian GAM per hand group (R/timing.R: same baseline and the same seven sequence blocks as 19a).
#   Outcomes: md = miss distance capped at the 99.5% point, lmd = log(1 + miss distance).
# Protocol: fit 2025, forward selection on 20% held-out 2025 games, final fit on all 2025, one read of 2026.
# Caveat: whiffs only (a selected sample: the sequence also moves who whiffs). Description, scaffolding.
# Time: about 15 minutes. Output: output/tables/miss_distance_{selection,final,terms,dose}.csv
library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R"); source("R/swing_features.R")
source("R/surprisal.R"); source("R/sequence_features.R"); source("R/sequence_models.R")
source("R/season_pipeline.R"); source("R/champion.R"); source("R/timing.R")
if (nzchar(Sys.getenv("SMOKE"))) stop("no smoke mode: uses the cached full timing table")
CORES <- 4
dir.create("models/timing", showWarnings = FALSE, recursive = TRUE)
m <- timing_table()
cat(sprintf("swings %d | whiffs %d | whiffs with miss distance %d\n", nrow(m), m[, sum(y == 1)], m[y == 1, sum(!is.na(miss_distance))]))
m <- m[y == 1 & !is.na(miss_distance)]
cap <- quantile(m[split != "test", miss_distance], .995)
set(m, j = "md", value = pmin(m$miss_distance, cap)); set(m, j = "lmd", value = log1p(m$miss_distance))
print(m[, .(n = .N, median = median(miss_distance), mean = mean(md), sd = sd(md)), by = split])
print(m[, .(n = .N, median = median(miss_distance), mean = round(mean(md), 2)),
        by = .(grp = fifelse(pitch_type %in% c("FF", "SI", "FC"), "fastball", "other"), first = has_prev == 0)])

SEL <- list(); FIN <- list(); TERMS <- list(); DOSE <- list()
for (yn in c("md", "lmd")) {
  cat("\n==== outcome:", yn, "====\n")
  x <- m; tr <- x$split == "train"; va <- x$split == "valid"; yy <- x[[yn]]
  p_prev <- fit_pred(x, yn, character(0), tr)$p
  cat(sprintf("[%s] valid: sd %.4f | baseline rmse %.4f (R2 %.3f)\n", yn, sd(yy[va]), sqrt(mean((yy[va] - p_prev[va])^2)),
              1 - mean((yy[va] - p_prev[va])^2) / var(yy[va])))
  kept <- character(0)
  for (bl in names(BLOCKS)) {
    p_new <- fit_pred(x, yn, c(kept, bl), tr)$p
    dv <- (yy[va] - p_new[va])^2 - (yy[va] - p_prev[va])^2
    ci <- game_ci(dv, x$game_pk[va]); keep <- ci[2] < 0
    cat(sprintf("[%s] + %-10s (valid mse diff vs previous): %.5f [%.5f, %.5f] -> %s\n", yn, bl, mean(dv), ci[1], ci[2], if (keep) "keep" else "drop"))
    SEL[[paste(yn, bl)]] <- data.table(outcome = yn, block = bl, mse_diff_valid = mean(dv), ci_low = ci[1], ci_high = ci[2], kept = keep)
    if (keep) { kept <- c(kept, bl); p_prev <- p_new }
  }
  fwrite(rbindlist(SEL), "output/tables/miss_distance_selection.csv")
  all25 <- x$split != "test"; te <- x$split == "test"
  p0 <- fit_pred(x, yn, character(0), all25)$p
  f1 <- fit_pred(x, yn, kept, all25, save = paste0("models/timing/miss_", yn))
  dv <- (yy[te] - f1$p[te])^2 - (yy[te] - p0[te])^2
  cg <- game_ci(dv, x$game_pk[te]); tw <- pigeon_ci(dv, x$batter[te], x$pitcher[te])
  mse0 <- mean((yy[te] - p0[te])^2); mse1 <- mean((yy[te] - f1$p[te])^2)
  cat(sprintf("[%s] kept: %s\n", yn, paste(kept, collapse = ", ")))
  cat(sprintf("[%s] 2026: var %.4f | baseline mse %.4f (R2 %.4f) | + sequence mse %.4f (R2 %.4f)\n", yn, var(yy[te]), mse0,
              1 - mse0 / var(yy[te]), mse1, 1 - mse1 / var(yy[te])))
  cat(sprintf("[%s] 2026 sequence effect (mse diff): %.5f | game [%.5f, %.5f] | twoway [%.5f, %.5f] | %.2f%% of baseline residual\n",
              yn, mean(dv), cg[1], cg[2], tw[1], tw[2], 100 * mean(dv) / mse0))
  cat(sprintf("[%s] sd of the sequence shift in the prediction, 2026: %.4f\n", yn, sd(f1$p[te] - p0[te])))
  FIN[[yn]] <- data.table(outcome = yn, kept = paste(kept, collapse = "+"), n_2026 = sum(te), var_y = var(yy[te]), mse_base = mse0,
                          mse_seq = mse1, diff = mean(dv), game_lo = cg[1], game_hi = cg[2], twoway_lo = tw[1], twoway_hi = tw[2],
                          sd_shift = sd(f1$p[te] - p0[te]))
  fwrite(rbindlist(FIN), "output/tables/miss_distance_final.csv")
  if (length(kept) && nrow(f1$st)) { TERMS[[yn]] <- cbind(outcome = yn, f1$st[!grepl("batter|pitcher", term)]); fwrite(rbindlist(TERMS), "output/tables/miss_distance_terms.csv") }
  ## dose-response of the one-dimensional speed terms (unit of the outcome), by hand group
  if (length(kept)) for (g in sort(unique(x$hand_group))) {
    fit <- readRDS(paste0("models/timing/miss_", yn, "_", g, ".rds"))
    ref <- droplevels(x[all25 & hand_group == g])[1]
    for (v in intersect(c("dvelo", "dv_pa", "dv_sw", "dv_game"), all.vars(formula(fit)))) {
      grid <- ref[rep(1, 9)]; vals <- c(-12, -9, -6, -3, 0, 3, 6, 9, 12)
      set(grid, j = v, value = as.numeric(vals))
      for (h in c("has_prev", "has_sw", "has_siy", "has_game")) set(grid, j = h, value = 1)
      tm <- predict(fit, grid, type = "terms")
      col <- grep(paste0("s\\(", v, "\\)"), colnames(tm), value = TRUE)
      if (length(col)) DOSE[[paste(yn, g, v)]] <- data.table(outcome = yn, group = g, var = v, value = vals, effect = as.numeric(tm[, col[1]]))
    }
  }
  if (length(DOSE)) { ds <- rbindlist(DOSE); fwrite(ds, "output/tables/miss_distance_dose.csv")
    print(dcast(ds[outcome == yn, .(effect = round(mean(effect), 3)), by = .(var, value)], var ~ value, value.var = "effect")) }
}
cat("\nDone.\n")
