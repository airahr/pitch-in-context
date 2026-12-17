# 03_swing_surprisal.R
# First sequence model for the swing stage.
# Adds the batter's surprise about the pitch type, S = -log q_b(k | pitcher,
# count, previous pitch type), to the baseline from 02, and asks whether
# out-of-sample log loss on 2024 improves.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/surprisal.R")

d <- readRDS("data/processed/pitches.rds")

# ---- 1. Surprisal (computed on all regular-season pitches) ----------------
d[, surprisal := compute_surprisal(d, alpha = c(a1 = 20, a2 = 20, a3 = 20), cap = 8)]
cat("Surprisal summary:\n"); print(summary(d$surprisal))

m <- prepare_swing_data(d)
train <- droplevels(m[game_year == 2023])
test  <- m[game_year == 2024]
cat("Train:", nrow(train), " Test:", nrow(test), "\n")

# Raw (unadjusted) swing rate by surprisal decile, for orientation only.
cat("\nRaw swing rate by surprisal decile (2023, not adjusted for anything):\n")
print(train[, .(n = .N, mean_S = mean(surprisal), swing = mean(y)),
            by = .(decile = cut(surprisal, unique(quantile(surprisal, 0:10 / 10)),
                                include.lowest = TRUE, labels = FALSE))][order(decile)])

# ---- 2. Baseline + surprisal ----------------------------------------------
# Same terms as the baseline, plus a surprisal smooth that may differ with
# two strikes (when the batter must protect the zone).
t0 <- Sys.time()
fit_seq <- bam(
  y ~ count_state + same_side + pitch_type +
    te(plate_x, plate_z_norm, by = loc_group, k = c(10, 10)) + loc_group +
    s(release_speed, k = 10) +
    te(pfx_x_arm, pfx_z, k = c(6, 6)) +
    s(surprisal, by = two_strikes, k = 8) +
    s(batter, bs = "re") + s(pitcher, bs = "re"),
  family = binomial, data = train,
  discrete = TRUE, nthreads = 2
)
cat("Fit time:", format(Sys.time() - t0), "\n")
print(summary(fit_seq)$s.table)
saveRDS(fit_seq, "models/swing_surprisal_v1.rds")

# ---- 3. Compare with the baseline on the same 2024 pitches ----------------
p_seq <- predict_with_unseen(fit_seq, train, test)

base <- readRDS("data/processed/swing_baseline_test_pred.rds")
cmp  <- merge(test[, .(game_pk, at_bat_number, pitch_number, y)],
              base[, .(game_pk, at_bat_number, pitch_number, p_base)],
              by = c("game_pk", "at_bat_number", "pitch_number"), sort = FALSE)
stopifnot("Baseline and sequence test rows differ" = nrow(cmp) == nrow(test))
seq_pred <- data.table(test[, .(game_pk, at_bat_number, pitch_number)], p_new = p_seq)
cmp[seq_pred, on = .(game_pk, at_bat_number, pitch_number), p_seq := i.p_new]
stopifnot(!anyNA(cmp$p_seq))

scores <- score_table(cmp$y, list(baseline = cmp$p_base, surprisal_v1 = cmp$p_seq))
print(scores)

diff_ci <- bootstrap_ll_diff(cmp$y, cmp$p_seq, cmp$p_base, cmp$game_pk, B = 200)
cat("\nLog-loss difference, surprisal_v1 minus baseline (negative = better),",
    "with game-level bootstrap 95% CI:\n")
print(signif(diff_ci, 3))

cat("\nCalibration of surprisal_v1 on 2024:\n")
print(calibration_table(cmp$y, cmp$p_seq))

# ---- 4. Effect shape -------------------------------------------------------
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/swing_surprisal_effect.png", width = 1400, height = 650, res = 150)
par(mfrow = c(1, 2))
sel <- grep("s(surprisal)", sapply(fit_seq$smooth, `[[`, "label"), fixed = TRUE)
for (i in sel) plot(fit_seq, select = i, shade = TRUE, seWithMean = TRUE,
                    xlab = "Surprisal  -log q(pitch type)", ylab = "Effect on logit P(swing)",
                    main = fit_seq$smooth[[i]]$label)
dev.off()

fwrite(rbind(scores, data.table(model = "diff_seq_minus_base", log_loss = diff_ci[1], brier = NA)),
       "output/tables/swing_surprisal_v1_scores.csv")
