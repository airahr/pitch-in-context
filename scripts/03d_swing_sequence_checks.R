# 03d_swing_sequence_checks.R
# Two checks of the 03c result (offset on baseline F, as before).
#
# 1. Decomposition. Is M4's gain about similarity to the previous pitch, or
#    only about what happened on the previous pitch?
#      M4a  one shared tunnel surface + a level shift for each previous outcome
#      M4   a separate tunnel surface for each previous outcome
#    M4 vs M4a on 2024 = the part that is "similarity x previous outcome".
#
# 2. Replication. Refit M4 on 2024 only (baseline score for 2024 comes from
#    the 2023 model, so it is out of sample) and compare its surfaces with the
#    2023 fit. Same shapes from an independent season = not a 2023 accident.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")

spec <- readRDS("models/swing_v3_spec.rds")
m    <- build_sequence_table(spec$best_tau)
train <- m[split != "test"]
test  <- m[split == "test"]

common <- "y ~ 1 + offset(eta) + s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8)"
ind    <- paste0("prev_", PREV_OUTS)
form_M4a <- as.formula(paste(common, "+", paste(ind, collapse = " + "),
                             "+ te(tunnel_in, platesep_in, k = c(6, 6))"))
form_M4  <- as.formula(paste(common, "+",
  paste0("te(tunnel_in, platesep_in, by = ", ind, ", k = c(6, 6))", collapse = " + ")))

fit <- function(f, data) {
  t0 <- Sys.time()
  out <- bam(f, family = binomial, data = data, discrete = TRUE, nthreads = 2)
  cat("  fit in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
  out
}

# ---- 1. Decomposition --------------------------------------------------------
cat("Fitting M0, M4a, M4 on 2023\n")
fit_M0  <- glm(y ~ 1 + offset(eta), family = binomial, data = train)
fit_M4a <- fit(form_M4a, train)
fit_M4  <- fit(form_M4, train)
cat("\nM4a previous-outcome level shifts (logit, vs first pitch of the PA):\n")
print(summary(fit_M4a)$p.table[ind, ])

p <- list(M0  = as.numeric(predict(fit_M0,  test, type = "response")),
          M4a = as.numeric(predict(fit_M4a, test, type = "response")),
          M4  = as.numeric(predict(fit_M4,  test, type = "response")))
scores <- score_table(test$y, p)
ci <- rbindlist(list(
  data.table(comparison = "M4a_vs_M0", t(bootstrap_ll_diff(test$y, p$M4a, p$M0,  test$game_pk))),
  data.table(comparison = "M4_vs_M0",  t(bootstrap_ll_diff(test$y, p$M4,  p$M0,  test$game_pk))),
  data.table(comparison = "M4_vs_M4a", t(bootstrap_ll_diff(test$y, p$M4,  p$M4a, test$game_pk)))
))
setnames(ci, c("comparison", "diff", "ci_low", "ci_high"))
print(scores)
cat("\nLog-loss change on 2024 (negative = better), game-level bootstrap 95% CI:\n"); print(ci)

# ---- 2. Replication on 2024 ---------------------------------------------------
cat("\nFitting M4 on 2024 only\n")
fit_M4_24 <- fit(form_M4, test)

p0  <- mean(train$y)
g23 <- tunnel_surface_grid(fit_M4,    train, p0)
g24 <- tunnel_surface_grid(fit_M4_24, test,  p0)

both <- merge(g23, g24, by = c("prev", "tunnel_in", "platesep_in"), suffixes = c("_23", "_24"))
rep_stats <- both[!is.na(dp_23) & !is.na(dp_24),
                  .(cells = .N, correlation = round(cor(dp_23, dp_24), 3),
                    mean_abs_diff_pp = round(mean(abs(dp_23 - dp_24)), 2),
                    range_23_pp = paste(round(range(dp_23), 1), collapse = " to ")),
                  by = prev]
cat("\nSurface agreement, 2023 fit vs 2024 fit (cells with >= 50 pitches in both):\n")
print(rep_stats)

dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/swing_tunnel_replication.png", width = 2400, height = 1200, res = 150)
par(mfrow = c(2, 4), mar = c(4.5, 4.5, 3, 1))
for (o in PREV_OUTS) plot_surface(g23[prev == o], paste("2023 fit | previous:", o))
for (o in PREV_OUTS) plot_surface(g24[prev == o], paste("2024 fit | previous:", o))
dev.off()

fwrite(scores,    "output/tables/swing_sequence_checks_scores.csv")
fwrite(ci,        "output/tables/swing_sequence_checks_ci.csv")
fwrite(rep_stats, "output/tables/swing_sequence_replication.csv")
cat("Done.\n")
