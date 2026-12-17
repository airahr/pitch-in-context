# 07d_final_call_check.R
# 06b: in the 2026 final-call take model the sequence effect was slightly
# NEGATIVE on held-out games (-0.00027), and the prev_whiff tunnel surface had
# edf 36 (the maximum; 4 in the umpire-call model) with chi-sq 209: its
# smoothing parameter collapsed and the surface swings +-10-16 %p between
# sparse neighbouring cells. Overfitting of that one term may be what made the
# held-out gain negative, so "no sequence effect in final calls" needs a check.
#
# For 2026, umpire's call and final call, the sequence model on the
# baseline + umpire memory, refitted three ways:
#   full      as in 06b
#   gamma1.4  same terms, smoother fit (bam gamma = 1.4 for every term)
#   no_whiff  without the prev_whiff tunnel surface
# Same game split and seed as 06b. Take baselines cached in
# data/processed/season_take_eta_2026_<call>.rds. About 1-1.5 hours.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/season_pipeline.R")

CORES <- 4
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
ump_form <- as.formula(paste("y ~ 1 + offset(eta) +", mem_terms("unn", c("cstr", "ball"))))
f_full <- seq_formula()
lag1_no_whiff <- paste0("te(tunnel_in, platesep_in, by = prev_", setdiff(PREV_OUTS, "whiff"), ", k = c(6, 6))", collapse = " + ")
f_nowhiff <- as.formula(paste("y ~ 1 + offset(eta) +",
                              paste(c(SEQ_TERMS$core, lag1_no_whiff, SEQ_TERMS$nn, SEQ_TERMS$tf, SEQ_TERMS$pnn), collapse = " + ")))

d <- load_season(2026)
add_season_features(d, tau_seq)
res <- list(); edf <- list()
for (call in c(umpire = "cs_ump", final = "is_called_strike")) {
  tag <- if (call == "cs_ump") "umpire" else "final"
  cat("\n==== 2026,", tag, "call ====\n")
  m <- season_table(d, 2026, "take", tau_seq, y_col = call)
  f_eta <- sprintf("data/processed/season_take_eta_2026_%s.rds", tag)
  if (file.exists(f_eta)) m[, eta := readRDS(f_eta)] else {
    m[, eta := season_baseline(m, "take", CORES)]; saveRDS(m$eta, f_eta)
  }
  clamp_seq_distances(m)
  tr <- m[split == "train"]
  f_u <- fit_offset(ump_form, tr)
  m[, eta := as.numeric(predict(f_u, newdata = m, type = "link"))]
  tr <- m[split == "train"]; te <- m[split == "test"]; pu <- plogis(te$eta)
  fits <- list(
    full     = fit_offset(f_full, tr),
    gamma1.4 = bam(f_full, family = binomial, data = tr, discrete = TRUE, nthreads = 2, gamma = 1.4),
    no_whiff = fit_offset(f_nowhiff, tr))
  for (k in names(fits)) {
    p <- as.numeric(predict(fits[[k]], newdata = te, type = "response"))
    res[[paste(tag, k)]] <- data.table(call = tag, model = k, ll_gain(te$y, p, pu, te$game_pk))
    s <- summary(fits[[k]])$s.table
    edf[[paste(tag, k)]] <- data.table(call = tag, model = k, term = rownames(s), edf = round(s[, "edf"], 1),
                                       chisq = round(s[, "Chi.sq"], 1))
  }
  print(rbindlist(res)[call == tag])
  rm(m, tr, te, fits); invisible(gc())
}
res <- rbindlist(res); edf <- rbindlist(edf)
cat("\n==== Sequence effect on baseline + umpire memory, 2026 held-out games (negative = better) ====\n")
print(res)
cat("\nprev_whiff surface:\n"); print(edf[grepl("prev_whiff", term)])
cat("\nLargest edf per model:\n"); print(edf[, .SD[order(-edf)][1:3], by = .(call, model)])
fwrite(res, "output/tables/final_call_check.csv"); fwrite(edf, "output/tables/final_call_check_edf.csv")
cat("Done.\n")
