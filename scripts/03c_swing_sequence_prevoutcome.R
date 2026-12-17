# 03c_swing_sequence_prevoutcome.R
# Follow-up to 03b. Two changes:
#   1. Identifiability fix: in 03b both relation smooths were multiplied by
#      has_prev, so their levels were confounded (huge bands on the dvelo plot).
#      Now dvelo is an ordinary centred smooth, and the level of "having a
#      previous pitch" sits inside the outcome-specific tunnel surfaces below.
#   2. The tunnel x plate-separation surface is fitted separately for each
#      outcome of the previous pitch (ball / called strike / whiff / foul),
#      because how a batter reacts to a pitch that looks like the last one
#      should depend on what happened to the last one.
# Effects are also drawn on the probability scale.
# Baseline score eta_F is a fixed offset, as in 03b.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")

spec <- readRDS("models/swing_v3_spec.rds")
tau  <- spec$best_tau

d <- readRDS("data/processed/pitches.rds")
d[, surprisal := compute_surprisal(d, alpha = c(a1 = 20, a2 = 20, a3 = 20), cap = 8)]
add_prev_relation(d, tau)
add_prev_outcome(d)

key  <- c("game_pk", "at_bat_number", "pitch_number")
outs <- c("ball", "called_strike", "whiff", "foul")
feat <- c("strikes", "surprisal", "has_prev", "same_type", "dvelo", "tunnel_in", "platesep_in",
          "prev_out", paste0("prev_", outs))
base <- readRDS("data/processed/swing_baseline_v3_eta.rds")
m <- merge(base, d[, c(key, feat), with = FALSE], by = key)
stopifnot(nrow(m) == nrow(base))
rm(d); invisible(gc())

m[, two_strikes := factor(strikes == 2, labels = c("lt2", "two"))]
m[, eta := eta_F]
cat("Previous-pitch outcome (share of pitches):\n")
print(round(prop.table(table(m$prev_out)), 3))

train <- m[split != "test"]
test  <- m[split == "test"]

# ---- Models -----------------------------------------------------------------
# te(..., by = prev_x) with a 0/1 numeric by-variable is not centred, so each
# surface also carries the overall shift for that previous outcome, relative
# to the first pitch of a plate appearance (all indicators 0).
tunnel_terms <- paste0("te(tunnel_in, platesep_in, by = prev_", outs, ", k = c(6, 6))", collapse = " + ")
forms <- list(
  M0       = y ~ 1 + offset(eta),
  M3_fixed = as.formula(paste("y ~ 1 + offset(eta) + s(surprisal, by = two_strikes, k = 8) +
                                same_type + s(dvelo, k = 8) +
                                te(tunnel_in, platesep_in, by = has_prev, k = c(6, 6))")),
  M4       = as.formula(paste("y ~ 1 + offset(eta) + s(surprisal, by = two_strikes, k = 8) +
                                same_type + s(dvelo, k = 8) +", tunnel_terms))
)

fits <- list(); preds <- list()
for (nm in names(forms)) {
  t0 <- Sys.time()
  fits[[nm]] <- if (nm == "M0") glm(forms[[nm]], family = binomial, data = train) else
                  bam(forms[[nm]], family = binomial, data = train, discrete = TRUE, nthreads = 2)
  preds[[nm]] <- as.numeric(predict(fits[[nm]], newdata = test, type = "response"))
  cat(nm, "fit in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
}
cat("\nM4 smooth terms:\n"); print(summary(fits$M4)$s.table)
cat("\nM4 parametric terms:\n"); print(summary(fits$M4)$p.table)

# ---- 2024 evaluation ----------------------------------------------------------
scores <- score_table(test$y, preds)
print(scores)
ci <- rbindlist(list(
  data.table(comparison = "M3_fixed_vs_M0", t(bootstrap_ll_diff(test$y, preds$M3_fixed, preds$M0, test$game_pk))),
  data.table(comparison = "M4_vs_M0",       t(bootstrap_ll_diff(test$y, preds$M4, preds$M0, test$game_pk))),
  data.table(comparison = "M4_vs_M3_fixed", t(bootstrap_ll_diff(test$y, preds$M4, preds$M3_fixed, test$game_pk)))
))
setnames(ci, c("comparison", "diff", "ci_low", "ci_high"))
cat("\nLog-loss change on 2024 (negative = better), game-level bootstrap 95% CI:\n"); print(ci)

# ---- Probability-scale plots ------------------------------------------------
# Change in swing probability for a pitch whose baseline swing probability is
# the league average, relative to the first pitch of a plate appearance.
p0   <- mean(train$y)
grid <- CJ(tunnel_in = seq(0, 25, by = 1), platesep_in = seq(0, 60, by = 2))
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/swing_tunnel_by_prev_outcome.png", width = 1600, height = 1300, res = 150)
par(mfrow = c(2, 2), mar = c(4.5, 4.5, 3, 1))
pal <- colorRampPalette(c("#2166AC", "#F7F7F7", "#B2182B"))(41)
for (o in outs) {
  nd <- copy(grid)
  nd[, `:=`(eta = qlogis(p0), surprisal = median(train$surprisal), two_strikes = factor("lt2", levels = c("lt2", "two")),
            same_type = 0, dvelo = median(train$dvelo))]
  for (oo in outs) set(nd, j = paste0("prev_", oo), value = as.numeric(oo == o))
  tm <- predict(fits$M4, newdata = nd, type = "terms")
  f  <- tm[, grep(paste0("prev_", o, "$"), colnames(tm))]
  nd[, dp := 100 * (plogis(qlogis(p0) + f) - p0)]

  # Hide cells with little data for this previous outcome.
  cnt <- train[get(paste0("prev_", o)) == 1,
               .N, by = .(tunnel_in = pmin(round(tunnel_in), 25), platesep_in = pmin(2 * round(platesep_in / 2), 60))]
  nd[cnt, on = .(tunnel_in, platesep_in), n := i.N]
  nd[is.na(n) | n < 50, dp := NA]

  # CJ orders rows with tunnel_in varying slowest, so fill by row.
  z <- matrix(nd$dp, nrow = length(unique(grid$tunnel_in)), byrow = TRUE)
  lim <- 10
  image(sort(unique(grid$tunnel_in)), sort(unique(grid$platesep_in)), pmax(pmin(z, lim), -lim),
        zlim = c(-lim, lim), col = pal, xlab = "Distance at decision point (in)",
        ylab = "Distance at plate (in)", main = paste("Previous pitch:", o))
  contour(sort(unique(grid$tunnel_in)), sort(unique(grid$platesep_in)), z, add = TRUE,
          levels = seq(-10, 10, 2), labcex = 0.7)
}
dev.off()
cat("Colour scale: change in swing probability, percentage points (blue = fewer swings).\n")

fwrite(scores, "output/tables/swing_sequence_prevoutcome_scores.csv")
fwrite(ci,     "output/tables/swing_sequence_prevoutcome_ci.csv")
saveRDS(fits, "models/swing_sequence_prevoutcome_fits.rds")
cat("Done.\n")
