# 05d_take_umpire_baseline.R
# 05c showed that most of the take-stage "memory" effect is the plate umpire's
# zone of the day: called strikes and balls taken earlier in the game by other
# batters predict the call better than this batter's own sequence does. That is
# context, not the pitcher's sequence, so it moves into the take baseline:
#   new baseline = 05a T3 score + umpire memory surfaces (unn_cstr, unn_ball),
#   fitted on 2023 as an offset model, applied to every take.
# Then the take-stage sequence effect is re-estimated on top of it (blocks one
# at a time, as in 05b), together with the level shifts by previous outcome.
# Saves data/processed/take_baseline_ump_eta.rds (eta_best = new baseline).

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

tau_seq  <- readRDS("models/swing_v3_spec.rds")$best_tau
UMP_COLS <- c(paste0("has_unn_", c("cstr", "ball")), paste0("unn_tun_", c("cstr", "ball")),
              paste0("unn_sep_", c("cstr", "ball")))
prep <- function(d) {
  add_umpire_memory(d, tau_seq)
  d[, pitch_count := seq_len(.N), by = .(game_pk, pitcher)]
}
tb <- build_full_sequence_table(tau_seq, "data/processed/take_baseline_eta.rds",
                                extra_cols = c(UMP_COLS, "pitch_count"), eta_col = "eta_best", prep = prep)
clamp_seq_distances(tb)
tb[, eta_T3 := eta]
tr <- tb[split != "test"]; te <- tb[split == "test"]

# ---- 1. Umpire memory into the baseline ------------------------------------
f_ump <- fit_offset(as.formula(paste("y ~ 1 + offset(eta) +", mem_terms("unn", c("cstr", "ball")))), tr)
tb[, eta_ump := as.numeric(predict(f_ump, newdata = tb, type = "link"))]   # includes the offset
te <- tb[split == "test"]; tr <- tb[split != "test"]
p_old <- plogis(te$eta_T3); p_new <- plogis(te$eta_ump)
cat("2024 log loss: T3", round(log_loss(te$y, p_old), 6), "| T3 + umpire", round(log_loss(te$y, p_new), 6), "\n")
cat("Difference and 95% CI:", paste(signif(bootstrap_ll_diff(te$y, p_new, p_old, te$game_pk), 3), collapse = "  "), "\n")
cat("Calibration, T3 + umpire:\n"); print(calibration_table(te$y, p_new))
saveRDS(f_ump, "models/take_umpire_offset.rds")
base <- readRDS("data/processed/take_baseline_eta.rds")
base[tb, on = SEQ_KEY, eta_best := i.eta_ump]
stopifnot(!anyNA(base$eta_best))
saveRDS(base, "data/processed/take_baseline_ump_eta.rds")

# ---- 2. Sequence effect on top of the new baseline --------------------------
tb[, eta := eta_ump]
tr <- tb[split != "test"]; te <- tb[split == "test"]
steps <- list(core = "core", lag1 = c("core", "lag1"), nn = c("core", "lag1", "nn"),
              full = c("core", "lag1", "nn", "tf", "pnn"))
pb <- plogis(te$eta); prev <- pb; rows <- list(); fits <- list()
for (nm in names(steps)) {
  cat("Fitting", nm, "\n")
  fits[[nm]] <- fit_offset(seq_formula(steps[[nm]]), tr)
  p <- as.numeric(predict(fits[[nm]], newdata = te, type = "response"))
  rows[[nm]] <- data.table(added = nm, log_loss = log_loss(te$y, p), t(bootstrap_ll_diff(te$y, p, prev, te$game_pk)))
  prev <- p
}
inc <- rbindlist(rows); setnames(inc, c("added", "log_loss", "diff_vs_previous_step", "ci_low", "ci_high"))
cat("\nSequence blocks on the new baseline (2024):\n"); print(inc)
cat("Full sequence model vs new baseline:", paste(signif(bootstrap_ll_diff(te$y, prev, pb, te$game_pk), 3), collapse = "  "), "\n")
f_full <- fits$full
cat("\nSmooth terms, full model:\n"); print(round(summary(f_full)$s.table[, c("edf", "Chi.sq", "p-value")], 3))

# Level shifts by previous outcome (gambler's fallacy check), new baseline
tr[, prev_out_f := relevel(factor(prev_out), ref = "none")]
tr[, borderline := plogis(eta) > 0.2 & plogis(eta) < 0.8]
lev <- function(data) {
  s <- summary(glm(y ~ offset(eta) + prev_out_f, family = binomial, data = data))$coefficients
  s <- s[grepl("prev_out_f", rownames(s)), 1:2, drop = FALSE]
  data.table(prev = sub("prev_out_f", "", rownames(s)), logit = round(s[, 1], 3), se = round(s[, 2], 3))
}
lv <- merge(lev(tr), lev(tr[borderline == TRUE]), by = "prev", suffixes = c("_all", "_borderline"))
cat("\nLevel shift vs first pitch of the PA (logit), new baseline:\n"); print(lv)

g <- all_surfaces(f_full, tr, mean(tr$y))
plot_surfaces(g, "output/figures/final_surfaces_take_ump.png", "take (umpire baseline)", SURFS, ncol = 5, lim = 6)
saveRDS(f_full, "models/seq_full_take_ump.rds")
fwrite(inc, "output/tables/take_ump_seq_increments.csv")
fwrite(lv,  "output/tables/take_ump_prev_levels.csv")
cat("Done.\n")
