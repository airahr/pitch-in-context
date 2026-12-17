# 05b_take_sequence.R
# Sequence effects at the take stage: P(called strike | no swing).
# This stage is the umpire's call, so a sequence effect here means the call on
# a pitch depends on earlier pitches given where this one crossed the plate.
# Known candidate: umpires call fewer strikes right after a called strike
# (Chen, Moskowitz & Shue 2016, "gambler's fallacy").
#
# Offset on the 05a baseline (best model), same sequence terms as the other
# stages, distance variables clamped (04e):
#   1. blocks added one at a time, 2024 log loss with game-bootstrap CIs
#   2. level shifts by previous outcome, all takes and borderline takes only
#   3. surfaces of the full model, and a 2024-only refit for replication

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
tb <- build_full_sequence_table(tau_seq, "data/processed/take_baseline_eta.rds", eta_col = "eta_best")
clamp_seq_distances(tb)
tr <- tb[split != "test"]; te <- tb[split == "test"]
p0 <- mean(tr$y)
cat("Takes: 2023", nrow(tr), " 2024", nrow(te), " | called-strike rate", round(p0, 4), "\n")
cat("Share of takes with a previous pitch:", round(mean(te$has_prev), 3),
    " | with an earlier PA in the game:", round(mean(te$times_faced != "1"), 3), "\n")

# ---- 1. Blocks one at a time ---------------------------------------------
steps <- list(core = "core", lag1 = c("core", "lag1"), nn = c("core", "lag1", "nn"),
              full = c("core", "lag1", "nn", "tf", "pnn"))
pb   <- plogis(te$eta)
prev <- pb; fits <- list(); rows <- list()
for (nm in names(steps)) {
  cat("Fitting", nm, "\n")
  fits[[nm]] <- fit_offset(seq_formula(steps[[nm]]), tr)
  p <- as.numeric(predict(fits[[nm]], newdata = te, type = "response"))
  rows[[nm]] <- data.table(added = nm, log_loss = log_loss(te$y, p),
                           t(bootstrap_ll_diff(te$y, p, prev, te$game_pk)))
  prev <- p
}
inc <- rbindlist(rows); setnames(inc, c("added", "log_loss", "diff_vs_previous_step", "ci_low", "ci_high"))
tot <- bootstrap_ll_diff(te$y, prev, pb, te$game_pk)
cat("\nBaseline 2024 log loss:", round(log_loss(te$y, pb), 6), "\n"); print(inc)
cat("Full sequence model vs baseline:", paste(signif(tot, 3), collapse = "  "), "\n")
f_full <- fits$full
cat("\nSmooth terms, full model:\n"); print(round(summary(f_full)$s.table[, c("edf", "Chi.sq", "p-value")], 3))
cat("Times faced (logit):\n"); print(summary(f_full)$p.table[grepl("times_faced", rownames(summary(f_full)$p.table)), 1:2])

# ---- 2. Level shifts by previous outcome ---------------------------------
tr[, prev_out_f := relevel(factor(prev_out), ref = "none")]
tr[, borderline := plogis(eta) > 0.2 & plogis(eta) < 0.8]
lev <- function(data) {
  f <- glm(y ~ offset(eta) + prev_out_f, family = binomial, data = data)
  s <- summary(f)$coefficients
  s <- s[grepl("prev_out_f", rownames(s)), 1:2, drop = FALSE]
  data.table(prev = sub("prev_out_f", "", rownames(s)), logit = round(s[, 1], 3), se = round(s[, 2], 3))
}
lv <- merge(lev(tr), lev(tr[borderline == TRUE]), by = "prev", suffixes = c("_all", "_borderline"))
cat("\nLevel shift vs first pitch of the PA (logit), 2023, baseline as offset:\n"); print(lv)
cat("Borderline takes (baseline P between 0.2 and 0.8):", tr[, sum(borderline)], "\n")

# ---- 3. Surfaces and 2024 replication ------------------------------------
f24 <- fit_offset(seq_formula(steps$full), te)
g23 <- all_surfaces(f_full, tr, p0); g24 <- all_surfaces(f24, te, p0)
ag  <- surface_agreement(g23, g24)
cat("\nSurfaces, 2023 vs 2024 fit (cells with >= 200 pitches):\n"); print(ag)

dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
plot_surfaces(g23, "output/figures/take_surfaces_2023.png", "take", SURFS, ncol = 5, lim = 6)
plot_surfaces(g24, "output/figures/take_surfaces_2024.png", "take", SURFS, ncol = 5, lim = 6)

saveRDS(f_full, "models/seq_full_take.rds")
fwrite(inc, "output/tables/take_seq_increments.csv")
fwrite(lv,  "output/tables/take_prev_levels.csv")
fwrite(ag,  "output/tables/take_replication.csv")
cat("Done.\n")
