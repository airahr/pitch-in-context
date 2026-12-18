# 08e_baseline_batterpt.R
# Adopts the batter x pitch-type random effect into the swing and whiff
# baselines. 08d showed the unstructured cell RE beats low-rank MF and adds
# -0.00065 (swing) / -0.00111 (whiff) on 2024 -- for whiff, more than the
# whole sequence effect. Two parts per stage:
#
# Part 1  Refit the 08d-validated spec on all of 2023 (selection was 08d's
#         job, so train+valid is fair):
#           bam(y ~ pitch_type + s(batter_f, re) + s(batter_pt, re)
#                 + offset(eta_F))
#         Predict eta_G for every 2023+2024 row (unseen levels -> 0), verify
#         the 2024 gain, and save the old baseline file + eta_G as
#         data/processed/<stage>_baseline_bpt_eta.rds.
#
# Part 2  Re-estimate the full sequence model (04e protocol: clamped
#         distances, fit on split != test) twice, offset eta_F vs eta_G.
#         The question: how much of the memory effect was secretly static
#         matchup? A batter weak against sliders keeps seeing sliders, so
#         "similar to a remembered pitch" can proxy his static weakness.
#         Headline: game-bootstrap CI of the sequence-effect shrinkage
#         (seq gain on eta_G minus seq gain on eta_F; positive = shrank).
#
# Runtime: 2 RE bam fits (~1h + ~30min) + 4 sequence bam fits (~2-3h).
# Caches: data/processed/*_baseline_bpt_eta.rds, models/bpt/. Reruns skip.
# SMOKE=1 subsamples 300 games and writes _smoke caches only.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx <- if (SMOKE) "_smoke" else ""
dir.create("models/bpt", showWarnings = FALSE, recursive = TRUE)
KEY <- c("game_pk", "at_bat_number", "pitch_number")
BASE <- c(swing = "data/processed/swing_baseline_v3_eta.rds",
          whiff = "data/processed/whiff_baseline_eta.rds")
NEWBASE <- c(swing = paste0("data/processed/swing_baseline_bpt_eta", sfx, ".rds"),
             whiff = paste0("data/processed/whiff_baseline_bpt_eta", sfx, ".rds"))

gain <- function(y, p_new, p_old, game) {
  b <- bootstrap_ll_diff(y, p_new, p_old, game)
  data.table(diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]])
}
# Game bootstrap of the mean of an arbitrary per-pitch quantity.
boot_vec <- function(v, game, B = 200, seed = 1) {
  set.seed(seed)
  per_game <- data.table(game = game, d = v)[, .(s = sum(d), n = .N), by = game]
  stats <- replicate(B, {
    idx <- sample.int(nrow(per_game), replace = TRUE)
    sum(per_game$s[idx]) / sum(per_game$n[idx])
  })
  est <- sum(per_game$s) / sum(per_game$n)
  data.table(diff = est, ci_low = quantile(stats, .025), ci_high = quantile(stats, .975))
}
ll_vec <- function(y, p, eps = 1e-12)
  -(y * log(pmin(pmax(p, eps), 1 - eps)) + (1 - y) * log(pmin(pmax(1 - p, eps), 1)))

## ---- Part 1: eta_G = eta_F + batter x pitch-type RE -------------------------

for (stage in names(BASE)) {
  if (file.exists(NEWBASE[[stage]])) { cat("Part 1", stage, ": cached\n"); next }
  cat("\n==== Part 1, stage:", stage, "====\n")
  d <- readRDS("data/processed/pitches.rds")
  m <- prepare_swing_data(d, stage = stage)
  rm(d); invisible(gc())
  base <- readRDS(BASE[[stage]])
  t <- merge(base[, c(KEY, "split", "y", "eta_F"), with = FALSE],
             m[, c(KEY, "batter", "pitch_type"), with = FALSE], by = KEY)
  stopifnot(nrow(t) == nrow(base))
  setnames(t, "eta_F", "eta")
  rm(m); invisible(gc())
  if (SMOKE) {
    set.seed(1)
    keep <- t[, sample(unique(game_pk), min(300, uniqueN(game_pk)))]
    t <- t[game_pk %in% keep]
    base <- base[game_pk %in% keep]
  }
  t[, batter_f := factor(batter)]
  t[, batter_pt := factor(paste(batter, pitch_type, sep = "_"))]
  t[, pitch_type := factor(pitch_type)]

  tr <- droplevels(t[split != "test"])
  cat("fitting batter_pt RE on all 2023 (", nrow(tr), "rows,",
      nlevels(tr$batter_pt), "levels )\n")
  fit <- bam(y ~ pitch_type + s(batter_f, bs = "re") + s(batter_pt, bs = "re") + offset(eta),
             family = binomial, data = tr, discrete = TRUE, nthreads = 2)
  print(round(summary(fit)$s.table, 2))
  eta_G <- predict_with_unseen(fit, tr, t, re_vars = c("batter_f", "batter_pt"), type = "link")

  te <- t[split == "test"]
  g <- gain(te$y, plogis(eta_G[t$split == "test"]), plogis(te$eta), te$game_pk)
  cat("2024 test, eta_G vs eta_F:\n"); print(g)

  cf <- coef(fit)
  saveRDS(list(intercept = cf[1],
               pitch_type = cf[grep("^pitch_type", names(cf))],
               batter_f  = data.table(batter = levels(tr$batter_f),
                                      b = unname(cf[grep("s(batter_f)", names(cf), fixed = TRUE)])),
               batter_pt = data.table(batter_pt = levels(tr$batter_pt),
                                      b = unname(cf[grep("s(batter_pt)", names(cf), fixed = TRUE)]))),
          paste0("models/bpt/", stage, "_coefs", sfx, ".rds"))

  out <- merge(base, t[, .(game_pk, at_bat_number, pitch_number, eta_G = eta_G)], by = KEY)
  stopifnot(nrow(out) == nrow(base), !anyNA(out$eta_G))
  saveRDS(out, NEWBASE[[stage]])
  rm(t, tr, te, fit, base, out); invisible(gc())
}

## ---- Part 2: full sequence model on old vs new baseline ---------------------

tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
form <- seq_formula()
all_gains <- list(); all_terms <- list()

for (stage in names(BASE)) {
  cat("\n==== Part 2, stage:", stage, "====\n")
  tb <- build_full_sequence_table(tau_seq, NEWBASE[[stage]])
  clamp_seq_distances(tb)
  tr <- tb[split != "test"]; te <- tb[split == "test"]
  rm(tb); invisible(gc())

  fits <- list()
  for (which in c("F", "G")) {
    ecol <- paste0("eta_", which)
    tr[, eta := get(ecol)]
    cachef <- paste0("models/bpt/seq_", stage, "_", which, sfx, ".rds")
    if (file.exists(cachef)) {
      fits[[which]] <- readRDS(cachef); cat("seq fit", which, ": cached\n")
    } else {
      cat("fitting sequence model on eta_", which, "\n", sep = "")
      fits[[which]] <- fit_offset(form, tr)
      saveRDS(fits[[which]], cachef)
    }
  }

  pF <- plogis(te$eta_F); pG <- plogis(te$eta_G)
  te[, eta := eta_F]
  psF <- as.numeric(predict(fits$F, newdata = te, type = "response"))
  te[, eta := eta_G]
  psG <- as.numeric(predict(fits$G, newdata = te, type = "response"))

  comp <- (ll_vec(te$y, psG) - ll_vec(te$y, pG)) - (ll_vec(te$y, psF) - ll_vec(te$y, pF))
  g <- rbind(
    cbind(what = "baseline: eta_G vs eta_F", gain(te$y, pG, pF, te$game_pk)),
    cbind(what = "seq effect on eta_F",      gain(te$y, psF, pF, te$game_pk)),
    cbind(what = "seq effect on eta_G",      gain(te$y, psG, pG, te$game_pk)),
    cbind(what = "full new vs full old",     gain(te$y, psG, psF, te$game_pk)),
    cbind(what = "seq shrinkage (pos = smaller on eta_G)", boot_vec(comp, te$game_pk)))
  g <- cbind(stage = stage, g)
  cat("\n==== 2024 test gains (negative = first better), stage", stage, "====\n")
  print(g)
  all_gains[[stage]] <- g

  sF <- summary(fits$F)$s.table; sG <- summary(fits$G)$s.table
  tt <- data.table(stage = stage, term = rownames(sF),
                   edf_F = round(sF[, "edf"], 1), chi_F = round(sF[, "Chi.sq"], 1),
                   edf_G = round(sG[rownames(sF), "edf"], 1),
                   chi_G = round(sG[rownames(sF), "Chi.sq"], 1))
  cat("smooth terms, eta_F vs eta_G fit:\n"); print(tt)
  all_terms[[stage]] <- tt
  rm(tr, te, fits); invisible(gc())
}

fwrite(rbindlist(all_gains), paste0("output/tables/bpt_seq_effects", sfx, ".csv"))
fwrite(rbindlist(all_terms), paste0("output/tables/bpt_seq_terms", sfx, ".csv"))
cat("Done.\n")
