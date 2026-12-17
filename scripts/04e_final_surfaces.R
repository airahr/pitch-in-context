# 04e_final_surfaces.R
# Full sequence model (previous pitch + PA memory + times faced + earlier-PA
# memory) for the swing and whiff stages, with the two fixes from 04d:
#   - distance variables clamped at their 99.5% quantile (clamp_seq_distances)
#   - surfaces drawn only where a cell has >= 200 pitches, pitches outside the
#     grid no longer piled into the corner cell
# Checks that the clamp changes nothing important, then saves the fits and the
# final figures used in the write-up.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
stages  <- c(swing = "data/processed/swing_baseline_v3_eta.rds",
             whiff = "data/processed/whiff_baseline_eta.rds")
form    <- seq_formula()
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
dir.create("output/tables",  showWarnings = FALSE, recursive = TRUE)

res <- list()
for (st in names(stages)) {
  cat("\n==== Stage:", st, "====\n")
  tb <- build_full_sequence_table(tau_seq, stages[[st]])
  tc <- clamp_seq_distances(copy(tb))
  tr <- tb[split != "test"]; te <- tb[split == "test"]
  trc <- tc[split != "test"]; tec <- tc[split == "test"]
  p0 <- mean(tr$y)

  f_raw <- fit_offset(form, tr)
  f_cl  <- fit_offset(form, trc)
  saveRDS(f_cl, paste0("models/seq_full_", st, ".rds"))

  p_b <- plogis(te$eta)
  p_r <- as.numeric(predict(f_raw, newdata = te,  type = "response"))
  p_c <- as.numeric(predict(f_cl,  newdata = tec, type = "response"))
  ci <- rbind(t(bootstrap_ll_diff(te$y, p_r, p_b, te$game_pk)),
              t(bootstrap_ll_diff(te$y, p_c, p_b, te$game_pk)),
              t(bootstrap_ll_diff(te$y, p_c, p_r, te$game_pk)))
  ci <- data.table(stage = st, comparison = c("unclamped vs baseline", "clamped vs baseline", "clamped vs unclamped"), ci)
  setnames(ci, c("stage", "comparison", "diff", "ci_low", "ci_high"))
  cat("2024 log loss:\n"); print(ci)

  g_r <- all_surfaces(f_raw, tr, p0); g_c <- all_surfaces(f_cl, trc, p0)
  ag  <- surface_agreement(g_r, g_c)
  cat("Surfaces, unclamped vs clamped (cells with >= 200 pitches):\n"); print(ag)
  cat("Smooth terms of the clamped fit:\n")
  print(round(summary(f_cl)$s.table[, c("edf", "Chi.sq", "p-value")], 3))
  cat("Times faced (logit):\n"); print(summary(f_cl)$p.table[grepl("times_faced", rownames(summary(f_cl)$p.table)), 1:2])

  plot_surfaces(g_c, paste0("output/figures/final_surfaces_", st, ".png"), st, SURFS, ncol = 5)
  fwrite(g_c, paste0("output/tables/final_surfaces_", st, ".csv"))
  res[[st]] <- list(ci = ci, ag = data.table(stage = st, ag))
  rm(tb, tc, tr, te, trc, tec, f_raw, f_cl); invisible(gc())
}
fwrite(rbindlist(lapply(res, `[[`, "ci")), "output/tables/final_seq_ci.csv")
fwrite(rbindlist(lapply(res, `[[`, "ag")), "output/tables/final_clamp_agreement.csv")
cat("Done.\n")
