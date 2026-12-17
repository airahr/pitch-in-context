# 06e_umpire_borderline.R
# Is the umpire's "zone of the day" (05c-05d) more than obvious pitches?
# The umpire memory so far is the closest called strike / ball taken by OTHER
# batters earlier in the game, of any kind. Most of those are obvious (middle
# strikes, far balls), which say little about where today's zone edge is.
# Two checks, take stage, 2023 fit / 2024 evaluation, offset on the take
# baseline T3 (without umpire memory):
#   1. memory built only from BORDERLINE calls of other batters (their own
#      baseline P(strike) between 0.2 and 0.8): "how did the umpire call
#      close pitches today?"
#   2. log-loss gains on borderline current pitches and on obvious ones
#      (baseline P < 0.05 or > 0.95) separately
# Models: U_all (all memory, as 05c-05d), U_bl (borderline memory only),
#         U_both (both).

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

tau  <- readRDS("models/swing_v3_spec.rds")$best_tau
base <- readRDS("data/processed/take_baseline_eta.rds")
cls  <- c("cstr", "ball")
ucol <- function(pre) c(paste0("has_", pre, "_", cls), paste0(pre, "_tun_", cls), paste0(pre, "_sep_", cls))

prep <- function(d) {
  d[base, on = SEQ_KEY, p_base := plogis(i.eta_T3)]
  d[, bl := !is.na(p_base) & p_base > 0.2 & p_base < 0.8]
  d[, `:=`(cs_bl = is_called_strike & bl, ball_bl = is_ball & bl)]
  cat("Borderline share among called pitches:",
      round(d[is_called_strike | is_ball, mean(bl)], 3), "\n")
  add_umpire_memory(d, tau, cs_col = "cs_bl", ball_col = "ball_bl")      # borderline memory
  setnames(d, ucol("unn"), ucol("ubn"))
  add_umpire_memory(d, tau)                                               # all memory
}
tb <- build_full_sequence_table(tau, "data/processed/take_baseline_eta.rds",
                                extra_cols = c(ucol("unn"), ucol("ubn")), eta_col = "eta_T3", prep = prep)
clamp_seq_distances(tb)
tr <- tb[split != "test"]; te <- tb[split == "test"]
cat("Share with a borderline umpire memory: called strike", round(mean(te$has_ubn_cstr), 3),
    "| ball", round(mean(te$has_ubn_ball), 3), "\n")

f <- function(...) as.formula(paste("y ~ 1 + offset(eta) +", paste(c(...), collapse = " + ")))
forms <- list(U_all = f(mem_terms("unn", cls)), U_bl = f(mem_terms("ubn", cls)),
              U_both = f(mem_terms("unn", cls), mem_terms("ubn", cls)))
fits <- lapply(names(forms), function(nm) { cat("Fitting", nm, "\n"); fit_offset(forms[[nm]], tr) })
names(fits) <- names(forms)
p  <- lapply(fits, function(x) as.numeric(predict(x, newdata = te, type = "response")))
pb <- plogis(te$eta)

subsets <- list(all = rep(TRUE, nrow(te)), borderline = pb > 0.2 & pb < 0.8, obvious = pb < 0.05 | pb > 0.95)
rows <- list()
for (sn in names(subsets)) {
  i <- subsets[[sn]]
  if (sum(i) < 1000) { cat("Subset", sn, "has", sum(i), "pitches; skipped\n"); next }
  g <- function(a, b, lab) data.table(subset = sn, n = sum(i), comparison = lab,
                                      t(bootstrap_ll_diff(te$y[i], a[i], b[i], te$game_pk[i])))
  rows <- c(rows, list(g(p$U_all, pb, "all memory vs baseline"), g(p$U_bl, pb, "borderline memory vs baseline"),
                       g(p$U_both, p$U_all, "borderline memory added to all memory"),
                       g(p$U_both, p$U_bl, "all memory added to borderline memory")))
}
res <- rbindlist(rows); setnames(res, c("subset", "n", "comparison", "diff", "ci_low", "ci_high"))
cat("\n2024 log loss (negative = better):\n"); print(res)
for (nm in names(fits)) {
  s <- summary(fits[[nm]])$s.table
  cat("\nChi-sq,", nm, ":\n"); print(round(s[, c("edf", "Chi.sq")], 1))
}

p0 <- mean(tr$y)
png("output/figures/umpire_borderline.png", width = 1500, height = 1000, res = 130)
par(mfrow = c(2, 2), mar = c(4.5, 4.5, 3, 1))
for (pre in c("unn", "ubn")) for (o in cls)
  plot_surface(lag_surface_grid(fits$U_both, tr, p0, paste0(pre, "_tun_", o), paste0(pre, "_sep_", o),
                                paste0("has_", pre, "_", o), c(paste0("has_unn_", cls), paste0("has_ubn_", cls))),
               paste0("Other batters, ", ifelse(pre == "unn", "all", "borderline"), " calls: closest ",
                      ifelse(o == "cstr", "called strike", "ball")), lim = 6)
dev.off()
fwrite(res, "output/tables/umpire_borderline.csv")
cat("Done.\n")
