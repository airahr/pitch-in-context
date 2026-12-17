# 05c_umpire_placebo.R
# Is the memory of taken pitches (called strikes, balls) a sequence effect, or
# the plate umpire's zone of the day? Statcast has no umpire, so the umpire's
# daily zone is not in any baseline.
#
# Placebo memory (add_umpire_memory): pitches taken EARLIER IN THE SAME GAME by
# OTHER batters of the same side. Same umpire, but not this batter's sequence.
#   own taken  = closest called strike / ball in this PA and in earlier PAs
#                vs this pitcher (nn_*, pnn_*)
#   umpire     = closest called strike / ball taken by other batters (unn_*)
# Three models per stage (offset on the stage baseline, distances clamped):
#   OWN   full sequence model (as 04e / 05b)
#   UMP   full model with the own taken-pitch memories replaced by umpire memory
#   BOTH  full model + umpire memory
# BOTH vs OWN = what the umpire memory adds; BOTH vs UMP = what the own taken
# memories add beyond the umpire's zone. Own swung memories stay in all three.
# Stages: take (the umpire's call) and swing (the batter's decision).
#
# Also: take-stage times-faced effect with and without the pitcher's pitch
# count (fatigue), and the final surface figures redrawn from the saved 04e /
# 05b fits with pitches at the clamp bound left out of the cell counts.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
UMP_COLS <- c(paste0("has_unn_", c("cstr", "ball")), paste0("unn_tun_", c("cstr", "ball")),
              paste0("unn_sep_", c("cstr", "ball")))
prep <- function(d) {
  add_umpire_memory(d, tau_seq)
  d[, pitch_count := seq_len(.N), by = .(game_pk, pitcher)]
}
base_terms <- paste(SEQ_TERMS$core, SEQ_TERMS$lag1, mem_terms("nn", "swung"), "times_faced",
                    mem_terms("pnn", "swung"), sep = " + ")
own_taken  <- paste(mem_terms("nn", c("cstr", "ball")), mem_terms("pnn", c("cstr", "ball")), sep = " + ")
ump        <- mem_terms("unn", c("cstr", "ball"))
form <- function(...) as.formula(paste("y ~ 1 + offset(eta) +", paste(c(...), collapse = " + ")))
forms <- list(OWN = form(base_terms, own_taken), UMP = form(base_terms, ump), BOTH = form(base_terms, own_taken, ump))
chi <- function(fit, pat) {
  s <- summary(fit)$s.table; r <- grep(pat, rownames(s))
  setNames(round(s[r, "Chi.sq"], 1), rownames(s)[r])
}

stages <- list(take  = list(file = "data/processed/take_baseline_eta.rds",  eta = "eta_best"),
               swing = list(file = "data/processed/swing_baseline_v3_eta.rds", eta = "eta_F"))
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
res <- list(); tabs <- list()
for (st in names(stages)) {
  cat("\n==== Stage:", st, "====\n")
  tb <- build_full_sequence_table(tau_seq, stages[[st]]$file, extra_cols = c(UMP_COLS, "pitch_count"),
                                  eta_col = stages[[st]]$eta, prep = prep)
  clamp_seq_distances(tb)
  tabs[[st]] <- tb
  tr <- tb[split != "test"]; te <- tb[split == "test"]
  cat("Share with an umpire memory: called strike", round(mean(te$has_unn_cstr), 3),
      "| ball", round(mean(te$has_unn_ball), 3), "\n")

  fits <- lapply(names(forms), function(nm) { cat("Fitting", nm, "\n"); fit_offset(forms[[nm]], tr) })
  names(fits) <- names(forms)
  p  <- lapply(fits, function(f) as.numeric(predict(f, newdata = te, type = "response")))
  pb <- plogis(te$eta)
  cmp <- rbindlist(list(
    data.table(comparison = "OWN vs baseline",  t(bootstrap_ll_diff(te$y, p$OWN,  pb,     te$game_pk))),
    data.table(comparison = "UMP vs baseline",  t(bootstrap_ll_diff(te$y, p$UMP,  pb,     te$game_pk))),
    data.table(comparison = "BOTH vs OWN (umpire memory added)", t(bootstrap_ll_diff(te$y, p$BOTH, p$OWN, te$game_pk))),
    data.table(comparison = "BOTH vs UMP (own taken memory added)", t(bootstrap_ll_diff(te$y, p$BOTH, p$UMP, te$game_pk)))))
  setnames(cmp, c("comparison", "diff", "ci_low", "ci_high"))
  cat("2024 log loss:\n"); print(cmp)
  cat("Chi-sq of taken-pitch memories, OWN model:\n");  print(chi(fits$OWN,  "nn_tun_(cstr|ball)"))
  cat("Chi-sq of taken-pitch memories, BOTH model:\n"); print(chi(fits$BOTH, "nn_tun_(cstr|ball)"))

  surfs <- c("nn_cstr", "pnn_cstr", "unn_cstr", "nn_ball", "pnn_ball", "unn_ball")
  g_own  <- all_surfaces(fits$OWN,  tr, mean(tr$y), surfs[!startsWith(surfs, "unn")])
  g_both <- all_surfaces(fits$BOTH, tr, mean(tr$y), surfs)
  ag <- surface_agreement(g_own, g_both)
  cat("Own taken-memory surfaces, OWN vs BOTH model (cells >= 200):\n"); print(ag)
  plot_surfaces(g_both, paste0("output/figures/umpire_placebo_", st, ".png"), st, surfs, ncol = 3,
                lim = if (st == "take") 6 else 10)

  if (st == "take") {
    cat("\nTake stage: times faced (logit) without and with the pitcher's pitch count\n")
    fF <- fit_offset(update(forms$OWN, . ~ . + s(pitch_count, k = 8)), tr)
    tf <- function(f) summary(f)$p.table[grepl("times_faced", rownames(summary(f)$p.table)), 1:2]
    cat("Without:\n"); print(tf(fits$OWN)); cat("With pitch count:\n"); print(tf(fF))
  }
  res[[st]] <- data.table(stage = st, cmp)
  rm(fits, p); invisible(gc())
}
fwrite(rbindlist(res), "output/tables/umpire_placebo.csv")

# ---- Final figures redrawn from the saved fits ---------------------------------
cat("\nRedrawing final surfaces (clamp-bound pitches left out of the counts)\n")
tabs$whiff <- build_full_sequence_table(tau_seq, "data/processed/whiff_baseline_eta.rds")
clamp_seq_distances(tabs$whiff)
for (st in c("swing", "whiff", "take")) {
  fit <- readRDS(paste0("models/seq_full_", st, ".rds"))
  tr  <- tabs[[st]][split != "test"]
  g   <- all_surfaces(fit, tr, mean(tr$y))
  plot_surfaces(g, paste0("output/figures/final_surfaces_", st, ".png"), st, SURFS, ncol = 5,
                lim = if (st == "take") 6 else 10)
  fwrite(g, paste0("output/tables/final_surfaces_", st, ".csv"))
}
cat("Done.\n")
