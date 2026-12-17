# 06b_season_comparison.R
# ABS natural experiment. The same within-season analysis for 2023, 2024,
# 2025 (human umpires) and 2026 (ABS challenge system):
#   swing stage  - full sequence model on the swing baseline
#                  (batter's own memory; predicted unchanged by ABS)
#   whiff stage  - full sequence model on the whiff baseline
#                  (contact; no umpire involved, predicted unchanged by ABS)
#   every stage  - times-faced effect without and with the pitcher's pitch
#                  count (fatigue vs batter learning)
#   take stage   - umpire's zone of the day: umpire memory on the take baseline
#                - sequence effect on the baseline + umpire memory
#                - level shifts after a called strike (gambler's fallacy)
#                  (predicted weaker under ABS)
# Each season: games split 50/50 (fit / evaluate), baselines refitted on the
# fit half, fixed specifications from 2023. For 2026 the take stage is run
# twice: y = the umpire's original call (main, umpire behaviour) and y = the
# call after challenges (what counted in the game).
#
# Long run (about 3-4 hours per season). Each finished season is saved to
# output/season/<label>.rds and skipped on a rerun, so it can be resumed.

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

CORES   <- 4
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau   # decision time: sequence features, swing baseline
tau_w   <- readRDS("models/whiff_spec.rds")$best_tau      # decision time: whiff baseline
dir.create("output/season", showWarnings = FALSE, recursive = TRUE)

runs <- list(
  list(yr = 2023, label = "2023"), list(yr = 2024, label = "2024"), list(yr = 2025, label = "2025"),
  list(yr = 2026, label = "2026")
)
ump_form <- as.formula(paste("y ~ 1 + offset(eta) +", mem_terms("unn", c("cstr", "ball"))))

# Times-faced coefficients of a full sequence model, and of the same model with
# the pitcher's pitch count added (fatigue).
fatigue <- function(f_s, tr, stage, tag) {
  f_pc <- fit_offset(update(seq_formula(), . ~ . + s(pitch_count, k = 8)), tr)
  one <- function(f, model) {
    pt <- summary(f)$p.table; r <- grepl("times_faced", rownames(pt))
    data.table(stage = stage, run = tag, model = model, term = rownames(pt)[r], est = pt[r, 1], se = pt[r, 2])
  }
  rbind(one(f_s, "without pitch count"), one(f_pc, "with pitch count"))
}

run_take <- function(d, yr, tag, y_col) {
  cat("  take stage (", tag, ")\n")
  m <- season_table(d, yr, "take", tau_seq, y_col = y_col)
  m[, eta := season_baseline(m, "take", CORES)]
  clamp_seq_distances(m)
  tr <- m[split == "train"]; te <- m[split == "test"]
  f_u <- fit_offset(ump_form, tr)
  m[, eta_u := as.numeric(predict(f_u, newdata = m, type = "link"))]
  tr <- m[split == "train"]; te <- m[split == "test"]
  pb <- plogis(te$eta); pu <- plogis(te$eta_u)
  # sequence effect on top of baseline + umpire memory
  tr_u <- copy(tr)[, eta := eta_u]; te_u <- copy(te)[, eta := eta_u]
  f_s <- fit_offset(seq_formula(), tr_u)
  ps  <- as.numeric(predict(f_s, newdata = te_u, type = "response"))
  out <- list(
    gains = rbind(data.table(stage = "take", run = tag, metric = "umpire memory", ll_gain(te$y, pu, pb, te$game_pk)),
                  data.table(stage = "take", run = tag, metric = "sequence | umpire baseline", ll_gain(te$y, ps, pu, te$game_pk))),
    base  = data.table(stage = "take", run = tag, n_test = nrow(te), rate = mean(te$y),
                       ll_baseline = log_loss(te$y, pb), ll_umpire = log_loss(te$y, pu), ll_seq = log_loss(te$y, ps)),
    chisq = rbind(data.table(stage = "take", run = tag, model = "umpire", chisq_table(f_u)),
                  data.table(stage = "take", run = tag, model = "sequence", chisq_table(f_s))),
    levels = data.table(stage = "take", run = tag, level_shifts(tr_u)),
    tf    = fatigue(f_s, tr_u, "take", tag),
    surf  = data.table(run = tag, rbind(
      all_surfaces(f_u, tr, mean(tr$y), c("unn_cstr", "unn_ball")),
      all_surfaces(f_s, tr_u, mean(tr$y)))[, stage := "take"])
  )
  rm(m, tr, te, tr_u, te_u, f_u, f_s); invisible(gc())
  out
}

run_swing <- function(d, yr, tag) {
  cat("  swing stage\n")
  m <- season_table(d, yr, "swing", tau_seq)
  m[, eta := season_baseline(m, "swing", CORES)]
  clamp_seq_distances(m)
  tr <- m[split == "train"]; te <- m[split == "test"]
  f_s <- fit_offset(seq_formula(), tr)
  pb <- plogis(te$eta); ps <- as.numeric(predict(f_s, newdata = te, type = "response"))
  out <- list(
    gains = data.table(stage = "swing", run = tag, metric = "sequence", ll_gain(te$y, ps, pb, te$game_pk)),
    base  = data.table(stage = "swing", run = tag, n_test = nrow(te), rate = mean(te$y),
                       ll_baseline = log_loss(te$y, pb), ll_umpire = NA_real_, ll_seq = log_loss(te$y, ps)),
    chisq = data.table(stage = "swing", run = tag, model = "sequence", chisq_table(f_s)),
    levels = data.table(stage = "swing", run = tag, level_shifts(tr)),
    tf    = fatigue(f_s, tr, "swing", tag),
    surf  = data.table(run = tag, all_surfaces(f_s, tr, mean(tr$y)))[, stage := "swing"]
  )
  rm(m, tr, te, f_s); invisible(gc())
  out
}

run_whiff <- function(d, yr, tag) {
  cat("  whiff stage\n")
  m <- season_table(d, yr, "whiff", tau_w)
  m[, eta := season_baseline(m, "whiff", CORES)]
  clamp_seq_distances(m)
  tr <- m[split == "train"]; te <- m[split == "test"]
  f_s <- fit_offset(seq_formula(), tr)
  pb <- plogis(te$eta); ps <- as.numeric(predict(f_s, newdata = te, type = "response"))
  out <- list(
    gains = data.table(stage = "whiff", run = tag, metric = "sequence", ll_gain(te$y, ps, pb, te$game_pk)),
    base  = data.table(stage = "whiff", run = tag, n_test = nrow(te), rate = mean(te$y),
                       ll_baseline = log_loss(te$y, pb), ll_umpire = NA_real_, ll_seq = log_loss(te$y, ps)),
    chisq = data.table(stage = "whiff", run = tag, model = "sequence", chisq_table(f_s)),
    levels = data.table(stage = "whiff", run = tag, level_shifts(tr)),
    tf    = fatigue(f_s, tr, "whiff", tag),
    surf  = data.table(run = tag, all_surfaces(f_s, tr, mean(tr$y)))[, stage := "whiff"]
  )
  rm(m, tr, te, f_s); invisible(gc())
  out
}

for (r in runs) {
  f_out <- sprintf("output/season/%s.rds", r$label)
  if (file.exists(f_out)) { cat("Season", r$label, "already done, skipping\n"); next }
  t0 <- Sys.time()
  cat("\n==== Season", r$label, "====\n")
  d <- load_season(r$yr)
  add_season_features(d, tau_seq)
  res <- list(run_swing(d, r$yr, r$label), run_whiff(d, r$yr, r$label))
  res[[3]] <- run_take(d, r$yr, r$label, "cs_ump")                     # umpire's own call
  if (r$yr == 2026) res[[4]] <- run_take(d, r$yr, "2026_final", "is_called_strike")   # call after challenges
  out <- lapply(names(res[[1]]), function(k) rbindlist(lapply(res, `[[`, k), fill = TRUE))
  names(out) <- names(res[[1]])
  saveRDS(out, f_out)
  print(out$gains)
  cat("Season", r$label, "took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min\n")
  rm(d, res, out); invisible(gc())
}

# ---- Combine -------------------------------------------------------------------
all <- lapply(list.files("output/season", pattern = "\\.rds$", full.names = TRUE), readRDS)
pick <- function(k) rbindlist(lapply(all, `[[`, k), fill = TRUE)
gains <- pick("gains"); base <- pick("base"); chisq <- pick("chisq"); levels <- pick("levels"); surf <- pick("surf")
tf <- pick("tf")
setorder(gains, stage, metric, run)
cat("\n==== Log-loss gains on each season's held-out games ====\n"); print(gains)
cat("\nBaselines:\n"); print(base)

key_terms <- c("unn_tun_cstr", "unn_tun_ball", "nn_tun_swung", "nn_tun_cstr", "nn_tun_ball",
               "pnn_tun_swung", "pnn_tun_cstr", "pnn_tun_ball", "prev_called_strike", "prev_ball", "prev_whiff")
ch <- chisq[, .(term = sub("^te\\(([a-z_]+),.*?\\)(:.*)?$", "\\1\\2", term, perl = TRUE), stage, run, model, chisq)]
ch <- ch[grepl(paste(key_terms, collapse = "|"), term)]
cat("\nChi-sq of the key terms by season:\n"); print(dcast(ch, stage + model + term ~ run, value.var = "chisq"))

lv <- levels[stage == "take" & prev %in% c("called_strike", "ball", "whiff")]
cat("\nTake stage level shifts (logit, vs first pitch of the PA):\n")
print(dcast(lv[, .(rows, prev, run, logit = round(logit, 3))], rows + prev ~ run, value.var = "logit"))

# Change 2025 -> 2026 against the year-to-year change among 2023-2025.
# SE from the bootstrap CI; seasons are independent samples.
gains[, se := (ci_high - ci_low) / 3.92]
cmp <- gains[run %in% c("2023", "2024", "2025", "2026"), {
  v <- setNames(diff, run); s <- setNames(se, run)
  .(pre_mean = mean(v[c("2023", "2024", "2025")]),
    pre_sd_between = sd(v[c("2023", "2024", "2025")]),
    y2026 = v[["2026"]],
    change_2026 = v[["2026"]] - v[["2025"]], se_change_2026 = sqrt(s[["2026"]]^2 + s[["2025"]]^2),
    change_2025 = v[["2025"]] - v[["2024"]], se_change_2025 = sqrt(s[["2025"]]^2 + s[["2024"]]^2))
}, by = .(stage, metric)]
cat("\nChange 2025 -> 2026 (ABS) vs 2024 -> 2025 (no rule change):\n"); print(cmp)

fwrite(gains, "output/tables/season_gains.csv")
fwrite(base,  "output/tables/season_baselines.csv")
fwrite(dcast(ch, stage + model + term ~ run, value.var = "chisq"), "output/tables/season_chisq.csv")
fwrite(levels, "output/tables/season_levels.csv")
fwrite(tf,    "output/tables/season_times_faced.csv")
fwrite(cmp,   "output/tables/season_change.csv")
fwrite(surf,  "output/tables/season_surfaces.csv")

# ---- Figure: gains by season ---------------------------------------------------------
png("output/figures/season_gains.png", width = 2400, height = 650, res = 150)
par(mfrow = c(1, 4), mar = c(4.5, 5, 3, 1))
panels <- list(c("swing", "sequence", "Swing: batter's sequence effect"),
               c("whiff", "sequence", "Whiff: sequence effect"),
               c("take", "umpire memory", "Take: umpire's zone of the day"),
               c("take", "sequence | umpire baseline", "Take: sequence effect"))
for (pn in panels) {
  g <- gains[stage == pn[1] & metric == pn[2]][order(run)]
  x <- seq_len(nrow(g))
  plot(x, -g$diff, ylim = range(0, -g$ci_low, -g$ci_high), xaxt = "n", pch = 19,
       col = ifelse(grepl("2026", g$run), "firebrick", "grey20"),
       xlab = "", ylab = "Log-loss improvement (held-out games)", main = pn[3])
  arrows(x, -g$ci_low, x, -g$ci_high, angle = 90, code = 3, length = 0.04,
         col = ifelse(grepl("2026", g$run), "firebrick", "grey20"))
  axis(1, at = x, labels = sub("_final", "\n(final call)", g$run), padj = 0.5)
  abline(v = max(which(!grepl("2026", g$run))) + 0.5, lty = 2, col = "grey60")
}
dev.off()

# Surfaces of the take-stage umpire memory and the swing-stage own memories, by season
for (st in c("take", "swing", "whiff")) {
  sv <- switch(st, take = c("unn_cstr", "unn_ball", "nn_cstr", "pnn_cstr"),
               swing = c("nn_swung", "nn_cstr", "nn_ball", "pnn_swung"), whiff = c("nn_swung", "prev_whiff"))
  rr <- unique(surf[stage == st, run])
  png(sprintf("output/figures/season_surfaces_%s.png", st), width = 500 * length(rr), height = 500 * length(sv), res = 130)
  par(mfrow = c(length(sv), length(rr)), mar = c(4.5, 4.5, 3, 1))
  for (s in sv) for (rn in rr)
    plot_surface(mask_cells(surf[stage == st & run == rn & surface == s]), paste(st, rn, "|", SURF_LABEL[s]),
                 lim = if (st == "take") 6 else 10)
  dev.off()
}
cat("Done.\n")
