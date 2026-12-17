# 03b_swing_sequence_offset.R
# Fast screening of sequence terms on top of the fixed swing baseline F (02c).
# The baseline score eta_F enters as an offset, so only the few sequence terms
# are estimated. Fitted on 2023, evaluated once on 2024.
#
# Models (all with offset eta_F and an intercept):
#   M0  nothing else (the baseline, re-centred for 2023)
#   M1  + surprisal (batter's expectation about the pitch type)
#   M2  + relation to the previous pitch (same type, velocity change,
#        tunnel distance at the decision point x separation at the plate)
#   M3  M1 + M2
#
# Caveat: eta_F for 2023 is an in-sample fit, so sequence effects may be
# slightly understated here. Terms that survive are re-checked with a full
# joint fit later.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")

spec <- readRDS("models/swing_v3_spec.rds")
cat("Decision time used for tunnel distance:", spec$best_tau, "s\n")

# ---- 1. Sequence features on all regular-season pitches --------------------
d <- readRDS("data/processed/pitches.rds")
d[, surprisal := compute_surprisal(d, alpha = c(a1 = 20, a2 = 20, a3 = 20), cap = 8)]
add_prev_relation(d, spec$best_tau)

key  <- c("game_pk", "at_bat_number", "pitch_number")
base <- readRDS("data/processed/swing_baseline_v3_eta.rds")
m <- merge(base, d[, c(key, "strikes", "surprisal", "has_prev", "same_type", "dvelo",
                       "tunnel_in", "platesep_in"), with = FALSE], by = key)
stopifnot(nrow(m) == nrow(base))
rm(d); invisible(gc())

m[, two_strikes := factor(strikes == 2, labels = c("lt2", "two"))]
m[, eta := eta_F]

cat("\nShare of pitches with a usable previous pitch:", round(mean(m$has_prev), 3), "\n")
print(m[has_prev == 1, .(tunnel_in = median(tunnel_in), platesep_in = median(platesep_in),
                         dvelo_abs = median(abs(dvelo)), same_type = mean(same_type))])

train <- m[split != "test"]   # all of 2023
test  <- m[split == "test"]

# ---- 2. Models --------------------------------------------------------------
forms <- list(
  M0 = y ~ 1 + offset(eta),
  M1 = y ~ 1 + offset(eta) + s(surprisal, by = two_strikes, k = 8),
  M2 = y ~ 1 + offset(eta) + same_type + s(dvelo, by = has_prev, k = 8) +
         te(tunnel_in, platesep_in, by = has_prev, k = c(6, 6)),
  M3 = y ~ 1 + offset(eta) + s(surprisal, by = two_strikes, k = 8) +
         same_type + s(dvelo, by = has_prev, k = 8) +
         te(tunnel_in, platesep_in, by = has_prev, k = c(6, 6))
)

fits <- list(); preds <- list()
for (nm in names(forms)) {
  t0 <- Sys.time()
  # M0 has no smooth terms; bam cannot fit that, so use glm (same model).
  fits[[nm]]  <- if (nm == "M0") glm(forms[[nm]], family = binomial, data = train) else
                   bam(forms[[nm]], family = binomial, data = train, discrete = TRUE, nthreads = 2)
  preds[[nm]] <- as.numeric(predict(fits[[nm]], newdata = test, type = "response"))
  cat(nm, "fit in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
}
for (nm in names(fits)[-1]) { cat("\n", nm, "\n"); print(summary(fits[[nm]])$s.table) }
cat("\nsame_type coefficient (M2):\n"); print(summary(fits$M2)$p.table)

# ---- 3. 2024 evaluation -----------------------------------------------------
scores <- score_table(test$y, c(list(baseline_F = plogis(test$eta)), preds))
print(scores)

ci <- rbindlist(lapply(c("M1", "M2", "M3"), function(nm) {
  r <- bootstrap_ll_diff(test$y, preds[[nm]], preds$M0, test$game_pk)
  data.table(model = nm, diff_vs_M0 = r[1], ci_low = r[2], ci_high = r[3])
}))
cat("\nLog-loss change vs M0 on 2024 (negative = better), game-level bootstrap 95% CI:\n")
print(ci)

# ---- 4. Effect plots --------------------------------------------------------
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/swing_sequence_offset_M3.png", width = 1600, height = 1100, res = 150)
plot(fits$M3, pages = 1, shade = TRUE, seWithMean = TRUE, scheme = c(1, 1, 1, 2))
dev.off()

fwrite(scores, "output/tables/swing_sequence_offset_scores.csv")
fwrite(ci,     "output/tables/swing_sequence_offset_ci.csv")
saveRDS(fits, "models/swing_sequence_offset_fits.rds")
cat("Done.\n")
