# 11c_abs_placebo.R
# E3 (2026-12-20 audit): re-judge the ABS narrative against natural season-to-season
# variation, instead of against a single no-treatment transition.
#
#  Part 1 (refit, ~3-4 h per season): the 06b within-season analysis for 2021 and
#          2022 (swing / whiff / take with the umpire's call). Identical spec to
#          06b: time-stack tau, F / T3 baselines refitted on the season's own
#          train half (seed = year), full sequence model. Cached in
#          output/season/<yr>.rds and skipped on rerun, so it can be resumed.
#  Part 2 (refit, ~1-1.5 h per season): the 07b swing block decomposition
#          (core -> +lag1 -> +nn -> +tf -> +pnn) for 2021, 2022 and 2023.
#          2024-2026 are already cached in output/season/blocks_swing_<yr>.rds.
#  Part 3 (seconds): placebo-transition judgment. For every gain metric and
#          every swing block, the year-to-year changes with no rule change
#          {21->22, 23->24, 24->25} form the placebo distribution; 22->23 is
#          excluded (pitch clock + pickoff/base rules confound) and 25->26 is
#          the treatment. Excess between-season variance beyond sampling noise
#          is added to the naive SE: z_adj = d_2526 / sqrt(se^2 + excess_var).
#          Also the rank of |d_2526| among the clean transitions.
#          Tables: abs_placebo_transitions.csv, abs_placebo_blocks.csv;
#          extended season_gains.csv etc. and season_gains.png (6 seasons).
#
# Spec-consistency note (why 2023-2026 are NOT rerun): pitches rds files were
# rebuilt on 2026-12-18 (foul_tip -> whiff, bunts out of memory classes,
# mid-PA pitcher-change PAs dropped), after the cached 2023-2026 season runs.
# 2021/2022 here use the new spec, 2023-2026 caches the old one. Every placebo
# transition compares two seasons run under the SAME spec (21/22 both new;
# 23/24 and 24/25 both old), and the spec boundary (22->23) coincides with the
# pitch-clock transition that is excluded anyway. Levels across the boundary
# are not compared, only within-pair differences.
#
# SMOKE=1: 300 games per season, results to output/season/smoke_<yr>.rds,
# Parts 2-3 skipped.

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

SMOKE   <- nzchar(Sys.getenv("SMOKE"))
CORES   <- 4
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
tau_w   <- readRDS("models/whiff_spec.rds")$best_tau
dir.create("output/season", showWarnings = FALSE, recursive = TRUE)

ump_form <- as.formula(paste("y ~ 1 + offset(eta) +", mem_terms("unn", c("cstr", "ball"))))

# ---- Part 1: 06b within-season analysis for 2021 and 2022 ---------------------------
# run_take / run_swing / run_whiff / fatigue copied verbatim from
# scripts/archive/multi/06b_season_comparison.R (same spec by construction).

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

for (yr in c(2021, 2022)) {
  f_out <- sprintf("output/season/%s%d.rds", if (SMOKE) "smoke_" else "", yr)
  if (file.exists(f_out)) { cat("Season", yr, "already done, skipping\n"); next }
  t0 <- Sys.time()
  cat("\n==== Season", yr, "====\n")
  d <- load_season(yr)
  if (SMOKE) {
    set.seed(1)
    keep <- sample(unique(d$game_pk), min(300, uniqueN(d$game_pk)))
    d <- d[game_pk %in% keep]
    cat("SMOKE:", length(keep), "games,", nrow(d), "pitches\n")
  }
  add_season_features(d, tau_seq)
  res <- list(run_swing(d, yr, as.character(yr)), run_whiff(d, yr, as.character(yr)))
  res[[3]] <- run_take(d, yr, as.character(yr), "cs_ump")
  out <- lapply(names(res[[1]]), function(k) rbindlist(lapply(res, `[[`, k), fill = TRUE))
  names(out) <- names(res[[1]])
  saveRDS(out, f_out)
  print(out$gains)
  cat("Season", yr, "took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min\n")
  rm(d, res, out); invisible(gc())
}

if (SMOKE) { cat("SMOKE done (parts 2-3 skipped).\n"); quit(save = "no") }

# ---- Part 2: swing blocks for 2021, 2022, 2023 --------------------------------------
steps <- list(core = "core", lag1 = c("core", "lag1"), nn = c("core", "lag1", "nn"),
              tf = c("core", "lag1", "nn", "tf"), pnn = c("core", "lag1", "nn", "tf", "pnn"))
blocks <- list()
for (yr in 2021:2026) {
  f_out <- sprintf("output/season/blocks_swing_%d.rds", yr)
  if (file.exists(f_out)) { cat("Blocks", yr, "already done\n"); blocks[[as.character(yr)]] <- readRDS(f_out); next }
  t0 <- Sys.time(); cat("\n==== Swing blocks", yr, "====\n")
  d <- load_season(yr); add_season_features(d, tau_seq)
  m <- season_table(d, yr, "swing", tau_seq); rm(d); invisible(gc())
  f_eta <- sprintf("data/processed/season_swing_eta_%d.rds", yr)
  if (file.exists(f_eta)) m[, eta := readRDS(f_eta)] else {
    m[, eta := season_baseline(m, "swing", CORES)]; saveRDS(m$eta, f_eta)
  }
  clamp_seq_distances(m)
  tr <- m[split == "train"]; te <- m[split == "test"]
  p_prev <- plogis(te$eta); out <- list()
  for (k in names(steps)) {
    cat("  +", k, "\n")
    f <- fit_offset(seq_formula(steps[[k]]), tr)
    p <- as.numeric(predict(f, newdata = te, type = "response"))
    out[[k]] <- data.table(year = yr, block = k, ll_gain(te$y, p, p_prev, te$game_pk))
    p_prev <- p
  }
  res <- rbindlist(out); saveRDS(res, f_out); blocks[[as.character(yr)]] <- res
  print(res)
  cat(yr, "took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min\n")
  rm(m, tr, te); invisible(gc())
}

# ---- Part 3: placebo-transition judgment --------------------------------------------
# Transitions between adjacent seasons. "clean" = no rule change and same data
# spec on both sides; 22->23 is confounded (pitch clock; also the 12-18 spec
# boundary) and 25->26 is the treatment (ABS challenge system).
TRANS <- data.table(from = c(2021, 2022, 2023, 2024, 2025),
                    to   = c(2022, 2023, 2024, 2025, 2026),
                    kind = c("placebo", "confounded", "placebo", "placebo", "treatment"))

placebo_judge <- function(v, se, label) {
  # v, se: named numeric vectors by year ("2021".."2026")
  tr <- copy(TRANS)
  tr[, `:=`(d  = v[as.character(to)] - v[as.character(from)],
            se_d = sqrt(se[as.character(to)]^2 + se[as.character(from)]^2))]
  pl <- tr[kind == "placebo" & !is.na(d)]
  tx <- tr[kind == "treatment"]
  excess <- max(0, var(pl$d) - mean(pl$se_d^2))
  ok <- tr[kind != "confounded" & !is.na(d)]
  data.table(metric = label,
             d_2526 = tx$d, se_2526 = tx$se_d,
             z_naive = tx$d / tx$se_d,
             placebo_sd = sd(pl$d), placebo_mean_se = sqrt(mean(pl$se_d^2)),
             excess_sd = sqrt(excess),
             z_adj = tx$d / sqrt(tx$se_d^2 + excess),
             n_placebo = nrow(pl),
             rank_abs = sum(abs(ok$d) <= abs(tx$d)),  # |d_2526| rank among clean transitions (incl. itself)
             n_trans = nrow(ok))
}

all <- lapply(list.files("output/season", pattern = "^20[0-9]{2}\\.rds$", full.names = TRUE), readRDS)
pick <- function(k) rbindlist(lapply(all, `[[`, k), fill = TRUE)
gains <- pick("gains"); base <- pick("base"); chisq <- pick("chisq"); levels <- pick("levels"); surf <- pick("surf")
tf <- pick("tf")
setorder(gains, stage, metric, run)
gains[, se := (ci_high - ci_low) / 3.92]
cat("\n==== Log-loss gains on each season's held-out games (6 seasons) ====\n"); print(gains)

jg <- rbindlist(lapply(split(gains[run != "2026_final"], by = c("stage", "metric")), function(g) {
  v <- setNames(g$diff, g$run); s <- setNames(g$se, g$run)
  placebo_judge(v, s, paste(g$stage[1], "|", g$metric[1]))
}))
cat("\n==== Placebo judgment: gains (d = change in diff; diff negative = model helps, so d > 0 = effect shrank) ====\n")
print(jg, digits = 3)

bl <- rbindlist(blocks)
bl[, se := (ci_high - ci_low) / 3.92]
cat("\n==== Swing blocks, 2021-2026 ====\n"); print(dcast(bl, block ~ year, value.var = "diff"))
jb <- rbindlist(lapply(split(bl, by = "block"), function(g) {
  v <- setNames(g$diff, as.character(g$year)); s <- setNames(g$se, as.character(g$year))
  placebo_judge(v, s, paste("swing block:", g$block[1]))
}))
cat("\n==== Placebo judgment: swing blocks ====\n")
print(jb, digits = 3)

fwrite(jg, "output/tables/abs_placebo_transitions.csv")
fwrite(jb, "output/tables/abs_placebo_blocks.csv")
fwrite(gains, "output/tables/season_gains.csv")
fwrite(base,  "output/tables/season_baselines.csv")
fwrite(bl,    "output/tables/abs_swing_blocks.csv")
fwrite(levels, "output/tables/season_levels.csv")
fwrite(tf,    "output/tables/season_times_faced.csv")
fwrite(surf,  "output/tables/season_surfaces.csv")

# ---- Figure: gains by season, now six seasons ---------------------------------------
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
  axis(1, at = x, labels = sub("_final", "\n(final)", g$run), padj = 0.5, cex.axis = 0.85)
  abline(v = max(which(!grepl("2026", g$run))) + 0.5, lty = 2, col = "grey60")
  abline(v = grep("^2022$", g$run) + 0.5, lty = 3, col = "grey80")
}
dev.off()
cat("Done.\n")
