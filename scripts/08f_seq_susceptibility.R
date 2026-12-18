# 08f: sequence susceptibility s_i, one multiplier per batter.
# Question: do batters differ in how much the population sequence effect
# moves them, and is that difference a real, repeatable trait?
# Design (agreed 2026-12-17/18):
#   - baseline = eta_G (08e: physics + batter RE + pitcher x pitch type RE
#     + batter x pitch type RE), so static matchup is already controlled.
#   - population sequence score sscore = link prediction of the cached 08e
#     sequence fit (models/bpt/seq_<stage>_G.rds, trained on 2023) minus eta_G.
#     2023 scores are in-sample, 2024 scores out-of-sample.
#   - s_i model: y ~ sscore_c + s(batter_f, bs="re")
#                 + s(batter_f, sscore_c, bs="re") + offset(eta_G).
#     The random slope is s_i (deviation from the population slope).
#   - (1) fit per year, test-retest correlation of the slope BLUPs
#     (+ permutation p), (2) transfer: 2023 fit predicts 2024, game-bootstrap
#     log-loss gain vs the fixed-slope model (headline: do individual
#     differences predict out of season?), (3) joint fit s_i vs tau
#     (batter_tau_pooled.csv) and chase rate (mechanism).
# Stages: swing and whiff. Runtime: ~1h per stage (table build + 4 RE fits),
# dominated by build_full_sequence_table; slim tables cached after first run.
# Cache: models/sseq/tab_<stage>.rds (slim table), models/sseq/fit_<stage>_<which>.rds
# (compact coefs). Output: output/tables/seq_suscept_{summary,batters_<stage>,cors}.csv

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
dir.create("models/sseq", showWarnings = FALSE, recursive = TRUE)

NEWBASE <- c(swing = "data/processed/swing_baseline_bpt_eta.rds",
             whiff = "data/processed/whiff_baseline_bpt_eta.rds")
SEQFIT  <- c(swing = "models/bpt/seq_swing_G.rds",
             whiff = "models/bpt/seq_whiff_G.rds")
MIN_RETEST <- c(swing = 500, whiff = 300)  # pitches per year to enter retest
if (SMOKE) MIN_RETEST <- c(swing = 50, whiff = 30)
N_PERM <- if (SMOKE) 200 else 2000

# ---- slim table per stage: KEY, y, eta_G, sscore, batter, year, game ----
slim_table <- function(stage) {
  cache <- paste0("models/sseq/tab_", stage, ".rds")
  if (file.exists(cache)) return(readRDS(cache))
  tb <- build_full_sequence_table(tau_seq, NEWBASE[[stage]],
          extra_cols = c("batter", "game_year", "plate_x", "plate_z_norm"))
  clamp_seq_distances(tb)
  tb[, eta := eta_G]
  fit <- readRDS(SEQFIT[[stage]])
  lp  <- as.numeric(predict(fit, newdata = tb, type = "link", discrete = TRUE))
  tb[, sscore := lp - eta_G]
  rm(fit); invisible(gc())
  out <- tb[, .(game_pk, at_bat_number, pitch_number, split, game_year,
                batter, y, eta_G, sscore,
                out_zone = abs(plate_x) > 0.83 | plate_z_norm < 0 | plate_z_norm > 1)]
  saveRDS(out, cache)
  out
}

# ---- compact random-slope fit ----
# returns list(b0, b1, re = data.table(batter, a_i, s_i), sd_int, sd_slope,
#              edf_int, edf_slope, n)
fit_si <- function(d, label, stage) {
  cache <- paste0("models/sseq/fit_", stage, "_", label, sfx, ".rds")
  if (file.exists(cache)) return(readRDS(cache))
  d <- copy(d)
  d[, batter_f := factor(batter)]
  f <- y ~ sscore_c + s(batter_f, bs = "re") + s(batter_f, sscore_c, bs = "re") +
       offset(eta_G)
  fit <- bam(f, family = binomial, data = d, discrete = TRUE, nthreads = 2)
  cf  <- coef(fit)
  lv  <- levels(d$batter_f)
  a_i <- cf[grep("^s\\(batter_f\\)\\.", names(cf))]
  s_i <- cf[grep("^s\\(sscore_c,batter_f\\)\\.", names(cf))]
  stopifnot(length(a_i) == length(lv), length(s_i) == length(lv))
  st  <- summary(fit)$s.table
  vc  <- tryCatch(gam.vcomp(fit), error = function(e) NULL)
  out <- list(b0 = unname(cf["(Intercept)"]), b1 = unname(cf["sscore_c"]),
              re = data.table(batter = as.integer(lv), a_i = unname(a_i),
                              s_i = unname(s_i)),
              edf_int = st["s(batter_f)", "edf"],
              edf_slope = st["s(sscore_c,batter_f)", "edf"],
              chi_slope = st["s(sscore_c,batter_f)", "Chi.sq"],
              vcomp = vc, n = nrow(d))
  saveRDS(out, cache)
  out
}

# hand-built prediction from a compact fit; unseen batters get a_i = s_i = 0
predict_si <- function(m, d, use_slope = TRUE) {
  re <- m$re[d, on = "batter", .(a_i, s_i)]
  re[is.na(a_i), `:=`(a_i = 0, s_i = 0)]
  eta <- d$eta_G + m$b0 + m$b1 * d$sscore_c + re$a_i
  if (use_slope) eta <- eta + re$s_i * d$sscore_c
  plogis(eta)
}

perm_p <- function(x, y, n = N_PERM) {
  r0 <- cor(x, y)
  rp <- replicate(n, cor(x, sample(y)))
  mean(abs(rp) >= abs(r0))
}

summary_rows <- list(); cor_rows <- list()
set.seed(2023)

for (stage in c("swing", "whiff")) {
  cat("\n==== stage:", stage, "====\n")
  d <- slim_table(stage)
  if (SMOKE) {
    g <- d[, unique(game_pk), by = game_year][, .(game_pk = sample(V1, 150)), by = game_year]
    d <- d[game_pk %in% g$game_pk]
  }
  mu <- d[split != "test", mean(sscore)]
  d[, sscore_c := sscore - mu]
  d23 <- d[split != "test"]; d24 <- d[split == "test"]

  m23 <- fit_si(d23, "2023", stage)
  m24 <- fit_si(d24, "2024", stage)
  mj  <- fit_si(d,   "joint", stage)
  cat(sprintf("pop slope b1: 2023 %.3f, 2024 %.3f, joint %.3f\n",
              m23$b1, m24$b1, mj$b1))
  cat(sprintf("slope RE edf: 2023 %.0f, 2024 %.0f (chi %.0f / %.0f)\n",
              m23$edf_slope, m24$edf_slope, m23$chi_slope, m24$chi_slope))

  # ---- (1) test-retest of s_i ----
  nb <- d[, .(n23 = sum(split != "test"), n24 = sum(split == "test")), by = batter]
  bt <- merge(merge(m23$re[, .(batter, s23 = s_i)],
                    m24$re[, .(batter, s24 = s_i)], by = "batter"),
              nb, by = "batter")
  bt <- merge(bt, mj$re[, .(batter, s_joint = s_i, a_joint = a_i)],
              by = "batter", all.x = TRUE)
  el <- bt[n23 >= MIN_RETEST[[stage]] & n24 >= MIN_RETEST[[stage]]]
  r  <- el[, cor(s23, s24)]; rs <- el[, cor(s23, s24, method = "spearman")]
  pp <- el[, perm_p(s23, s24)]
  cat(sprintf("retest (n=%d batters): pearson %.3f, spearman %.3f, perm p %.4f\n",
              nrow(el), r, rs, pp))

  # ---- (2) transfer: 2023 s_i predicts 2024 ----
  p_pop <- predict_si(m23, d24, use_slope = FALSE)
  p_si  <- predict_si(m23, d24, use_slope = TRUE)
  tr <- bootstrap_ll_diff(d24$y, p_si, p_pop, d24$game_pk)
  cat("transfer gain (neg = s_i helps on 2024):\n"); print(tr)
  tr <- list(diff = unname(tr[1]), ci_low = unname(tr[2]), ci_high = unname(tr[3]))

  summary_rows[[stage]] <- data.table(stage,
    b1_2023 = m23$b1, b1_2024 = m24$b1,
    edf_slope_2023 = m23$edf_slope, edf_slope_2024 = m24$edf_slope,
    chi_slope_2023 = m23$chi_slope, chi_slope_2024 = m24$chi_slope,
    n_retest = nrow(el), retest_r = r, retest_spearman = rs, retest_perm_p = pp,
    transfer_diff = tr$diff, transfer_lo = tr$ci_low, transfer_hi = tr$ci_high)

  # ---- (3) mechanism: joint s_i vs tau and chase ----
  if (stage == "swing") {
    ch <- d[, .(n = .N, k_ch = sum(y[out_zone]), n_ch = sum(out_zone)), by = batter]
    p0 <- d[out_zone == TRUE, mean(y)]
    ch[, chase_lgt := qlogis((k_ch + 50 * p0) / (n_ch + 50))]
    saveRDS(ch, paste0("models/sseq/chase", sfx, ".rds"))
  } else ch <- readRDS(paste0("models/sseq/chase", sfx, ".rds"))
  tt <- fread("output/tables/batter_tau_pooled.csv")
  mech <- merge(bt, ch[, .(batter, n_all = n, chase_lgt)], by = "batter")
  mech <- merge(mech, tt[, .(batter, tau_bar, err_var)], by = "batter", all.x = TRUE)
  mech <- mech[n23 + n24 >= 2 * MIN_RETEST[[stage]]]
  for (v in c("tau_bar", "chase_lgt")) {
    sub <- mech[!is.na(get(v))]
    if (nrow(sub) >= 20) {
      cor_rows[[paste(stage, v)]] <- data.table(stage, var = v, n = nrow(sub),
        r = sub[, cor(s_joint, get(v))],
        perm_p = sub[, perm_p(s_joint, get(v))])
    }
  }
  fwrite(bt, paste0("output/tables/seq_suscept_batters_", stage, sfx, ".csv"))
}

summ <- rbindlist(summary_rows)
cors <- rbindlist(cor_rows)
fwrite(summ, paste0("output/tables/seq_suscept_summary", sfx, ".csv"))
fwrite(cors, paste0("output/tables/seq_suscept_cors", sfx, ".csv"))
cat("\n==== summary ====\n"); print(summ)
cat("\n==== mechanism correlations ====\n"); print(cors)
cat("Done.\n")
