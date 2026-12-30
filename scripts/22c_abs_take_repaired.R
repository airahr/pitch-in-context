# 22c_abs_take_repaired.R
# The ABS natural experiment for the take stage, redone on the repaired take
# baseline. 22a/22b: the T3 baseline lacked the absolute height; with it, the
# umpire-memory gain on 2024 falls from -0.0024 to -0.0009. The season
# comparison of 06b/11c ("the umpire's zone of the day halved in 2026",
# z_adj 3.6) used T3 in every season, so it has to be asked again.
# For each season 2021-2026 (own 50/50 game split, seed = year, as 06b):
#   base T3      : season T3 fit                         (should reproduce 06b/11c)
#   base repaired: T3 + offset layer fitted on the season's training games,
#                  te(plate_z_abs, plate_z_norm) + location x velocity (22a's kept blocks)
#   on each base : umpire memory gain, sequence gain on top, level shifts
# 2026 twice: umpire's own call and the final call after challenges.
# Then the placebo-transition judgment of 11c (21->22, 23->24, 24->25 placebo;
# 22->23 excluded; 25->26 treatment) on both bases.
# Seasons are fitted within season only; no frozen stack is scored on 2025.
# Output: output/season_take_r/<tag>.rds, tables abs_take_repaired_{gains,judge,levels}.csv
# Runtime: ~2 h. SMOKE=1: 300 games per season, seasons 2025 and 2026 only.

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
DIR <- if (SMOKE) "output/season_take_r_smoke" else "output/season_take_r"
dir.create(DIR, showWarnings = FALSE, recursive = TRUE)
ump_form <- as.formula(paste("y ~ 1 + offset(eta) +", mem_terms("unn", c("cstr", "ball"))))
REPAIR <- y ~ count_state + pitch_type + offset(eta_T3) + te(plate_z_abs, plate_z_norm, k = c(6, 6)) +
  ti(plate_z_norm, release_speed, k = c(6, 5)) + ti(plate_x, release_speed, k = c(6, 5))

repair_layer <- function(m) {
  res <- parallel::mclapply(sort(unique(m$hand_group)), function(g) {
    tr  <- droplevels(m[split == "train" & hand_group == g])
    fit <- bam(REPAIR, family = binomial, data = tr, discrete = TRUE)
    idx <- which(m$hand_group == g); nd <- copy(m[idx])
    for (v in c("count_state", "pitch_type")) {
      lv <- levels(tr[[v]]); x <- as.character(nd[[v]])
      x[!x %in% lv] <- names(which.max(table(tr[[v]])))
      set(nd, j = v, value = factor(x, levels = lv))
    }
    list(idx = idx, eta = as.numeric(predict(fit, nd, type = "link")))
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error")
  if (any(bad)) stop(res[[which(bad)[1]]])
  eta <- rep(NA_real_, nrow(m)); for (r in res) eta[r$idx] <- r$eta
  stopifnot(!anyNA(eta)); eta
}

run_take <- function(d, yr, tag, y_col) {
  cat("  take stage (", tag, ")\n")
  m <- season_table(d, yr, "take", tau_seq, y_col = y_col)
  m[, plate_z_abs := plate_z]; clamp_cols(m, "plate_z_abs")
  m[, `:=`(count_state = factor(count_state), pitch_type = factor(pitch_type))]
  m[, eta_T3 := season_baseline(m, "take", CORES)]
  m[, eta_rep := repair_layer(m)]
  clamp_seq_distances(m)
  G <- list(); B <- list(); L <- list(); C <- list()
  for (base in c("T3", "repaired")) {
    m[, eta := if (base == "T3") eta_T3 else eta_rep]
    f_u <- fit_offset(ump_form, m[split == "train"])
    m[, eta_u := as.numeric(predict(f_u, newdata = m, type = "link"))]
    tr_u <- copy(m[split == "train"])[, eta := eta_u]; te <- m[split == "test"]
    te_u <- copy(te)[, eta := eta_u]
    f_s <- fit_offset(seq_formula(), tr_u)
    pb <- plogis(te$eta); pu <- plogis(te$eta_u)
    ps <- as.numeric(predict(f_s, newdata = te_u, type = "response"))
    bd <- pb > 0.2 & pb < 0.8
    G[[base]] <- rbind(
      data.table(base = base, run = tag, metric = "umpire memory", ll_gain(te$y, pu, pb, te$game_pk)),
      data.table(base = base, run = tag, metric = "umpire memory, borderline", ll_gain(te$y[bd], pu[bd], pb[bd], te$game_pk[bd])),
      data.table(base = base, run = tag, metric = "sequence | umpire baseline", ll_gain(te$y, ps, pu, te$game_pk)))
    B[[base]] <- data.table(base = base, run = tag, n_test = nrow(te), rate = mean(te$y), ll_baseline = log_loss(te$y, pb),
                            ll_umpire = log_loss(te$y, pu), ll_seq = log_loss(te$y, ps))
    L[[base]] <- data.table(base = base, run = tag, level_shifts(tr_u))
    C[[base]] <- rbind(data.table(base = base, run = tag, model = "umpire", chisq_table(f_u)),
                       data.table(base = base, run = tag, model = "sequence", chisq_table(f_s)))
    rm(f_u, f_s, tr_u, te, te_u); invisible(gc())
  }
  te <- m[split == "test"]
  rp <- data.table(base = "repaired", run = tag, metric = "repair vs T3", ll_gain(te$y, plogis(te$eta_rep), plogis(te$eta_T3), te$game_pk))
  list(gains = rbind(rbindlist(G), rp), base = rbindlist(B), levels = rbindlist(L), chisq = rbindlist(C))
}

for (yr in if (SMOKE) c(2025, 2026) else 2021:2026) {
  f_out <- sprintf("%s/%d.rds", DIR, yr)
  if (file.exists(f_out)) { cat("Season", yr, "already done, skipping\n"); next }
  t0 <- Sys.time(); cat("\n==== Season", yr, "====\n")
  d <- load_season(yr)
  if (SMOKE) { set.seed(1); d <- d[game_pk %in% sample(unique(game_pk), 300)] }
  add_season_features(d, tau_seq)
  res <- list(run_take(d, yr, as.character(yr), "cs_ump"))
  if (yr == 2026) res[[2]] <- run_take(d, yr, "2026_final", "is_called_strike")
  out <- lapply(names(res[[1]]), function(k) rbindlist(lapply(res, `[[`, k), fill = TRUE))
  names(out) <- names(res[[1]])
  saveRDS(out, f_out); print(out$gains); print(out$base)
  cat("Season", yr, "took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min\n")
  rm(d, res, out); invisible(gc())
}

all <- lapply(list.files(DIR, pattern = "^20[0-9]{2}\\.rds$", full.names = TRUE), readRDS)
pick <- function(k) rbindlist(lapply(all, `[[`, k), fill = TRUE)
gains <- pick("gains"); base <- pick("base"); levels <- pick("levels")
gains[, se := (ci_high - ci_low) / 3.92]; setorder(gains, base, metric, run)
cat("\n==== Gains on each season's held-out games ====\n"); print(gains, digits = 3)
cat("\nBaselines:\n"); print(base)
sfx <- if (SMOKE) "_smoke" else ""
fwrite(gains, paste0("output/tables/abs_take_repaired_gains", sfx, ".csv"))
fwrite(levels, paste0("output/tables/abs_take_repaired_levels", sfx, ".csv"))
fwrite(pick("chisq"), paste0("output/tables/abs_take_repaired_chisq", sfx, ".csv"))
lv <- levels[prev %in% c("called_strike", "whiff")]
cat("\nLevel shifts (logit, vs first pitch of the PA):\n")
print(dcast(lv[, .(base, rows, prev, run, logit = round(logit, 3))], base + rows + prev ~ run, value.var = "logit"))
if (SMOKE) { cat("Done (smoke).\n"); quit(save = "no") }

TRANS <- data.table(from = c(2021, 2022, 2023, 2024, 2025), to = c(2022, 2023, 2024, 2025, 2026),
                    kind = c("placebo", "confounded", "placebo", "placebo", "treatment"))
placebo_judge <- function(v, se, label) {
  tr <- copy(TRANS)
  tr[, `:=`(d = v[as.character(to)] - v[as.character(from)], se_d = sqrt(se[as.character(to)]^2 + se[as.character(from)]^2))]
  pl <- tr[kind == "placebo" & !is.na(d)]; tx <- tr[kind == "treatment"]
  excess <- max(0, var(pl$d) - mean(pl$se_d^2)); ok <- tr[kind != "confounded" & !is.na(d)]
  data.table(metric = label, d_2526 = tx$d, se_2526 = tx$se_d, z_naive = tx$d / tx$se_d, placebo_sd = sd(pl$d),
             excess_sd = sqrt(excess), z_adj = tx$d / sqrt(tx$se_d^2 + excess),
             rank_abs = sum(abs(ok$d) <= abs(tx$d)), n_trans = nrow(ok))
}
jg <- rbindlist(lapply(split(gains[run != "2026_final"], by = c("base", "metric")), function(g) {
  v <- setNames(g$diff, g$run); s <- setNames(g$se, g$run)
  placebo_judge(v, s, paste(g$base[1], "|", g$metric[1]))
}))
cat("\n==== Placebo judgment (d > 0 = effect shrank in 2026) ====\n"); print(jg, digits = 3)
fwrite(jg, "output/tables/abs_take_repaired_judge.csv")
cat("Done.\n")
