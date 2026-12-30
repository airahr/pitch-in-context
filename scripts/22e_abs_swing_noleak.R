# 22e_abs_swing_noleak.R
# Same as 22d, but the strike-zone bounds are replaced by batter-season medians before any
# feature is built: per-pitch sz_top/sz_bot depend on whether the batter swung (2021-2025),
# which leaks the outcome into plate_z_norm / proj_z_norm. Season baseline F is always refit.
# 22c: the "umpire's zone of the day halved in 2026" was produced by the take
# baseline lacking the absolute height; in 2026 the zone bounds are fixed by
# batter height, so the gap is smaller in that season only. The swing-stage ABS
# claim that survived 11c (lag1 block shrinks in 2026, z_adj 2.5) used a season
# swing baseline F with the same gap (13c: absolute height was the largest
# swing repair). Same check here.
# For each season 2021-2026 (own 50/50 split, seed = year):
#   base F       : season baseline F (cached score reused when its rows match)
#   base repaired: F + offset layer fitted on the season's training games:
#                  te(plate_z_abs, plate_z_norm) + location x velocity + location x movement
#   on each base : sequence blocks core -> + lag1 -> + nn, tf, pnn (increments)
# Then the placebo-transition judgment of 11c on both bases.
# Within-season fits only; no frozen stack is scored on 2025.
# Output: output/season_swing_nl/<yr>.rds, tables abs_swing_noleak_{gains,judge}.csv
# Runtime: ~4 h. SMOKE=1: 300 games, seasons 2025 and 2026.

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
DIR <- if (SMOKE) "output/season_swing_nl_smoke" else "output/season_swing_nl"
dir.create(DIR, showWarnings = FALSE, recursive = TRUE)
REPAIR <- y ~ count_state + pitch_type + offset(eta_F) + te(plate_z_abs, plate_z_norm, k = c(6, 6)) +
  ti(plate_z_norm, release_speed, k = c(6, 5)) + ti(plate_x, release_speed, k = c(6, 5)) +
  ti(plate_z_norm, pfx_z, k = c(6, 5)) + ti(plate_x_arm, pfx_x_arm, k = c(6, 5))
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
steps <- list(core = "core", lag1 = c("core", "lag1"), rest = c("core", "lag1", "nn", "tf", "pnn"))

for (yr in if (SMOKE) c(2025, 2026) else 2021:2026) {
  f_out <- sprintf("%s/%d.rds", DIR, yr)
  if (file.exists(f_out)) { cat("Season", yr, "already done, skipping\n"); next }
  t0 <- Sys.time(); cat("\n==== Season", yr, "====\n")
  d <- load_season(yr)
  d[, c("sz_top", "sz_bot") := .(median(sz_top, na.rm = TRUE), median(sz_bot, na.rm = TRUE)), by = batter]
  d[, plate_z_norm := (plate_z - sz_bot) / (sz_top - sz_bot)]
  if (SMOKE) { set.seed(1); d <- d[game_pk %in% sample(unique(game_pk), 300)] }
  add_season_features(d, tau_seq)
  m <- season_table(d, yr, "swing", tau_seq); rm(d); invisible(gc())
  f_eta <- sprintf("data/processed/season_swing_eta_%d.rds", yr)
  e <- NULL
  if (!is.null(e) && length(e) == nrow(m)) { cat("  cached F score reused\n"); m[, eta_F := e] } else {
    cat("  fitting season baseline F\n"); m[, eta_F := season_baseline(m, "swing", CORES)]
  }
  m[, plate_z_abs := plate_z]; clamp_cols(m, "plate_z_abs")
  m[, `:=`(count_state = factor(count_state), pitch_type = factor(pitch_type))]
  m[, eta_rep := repair_layer(m)]
  clamp_seq_distances(m)
  te_i <- m$split == "test"; out <- list()
  out[["rep"]] <- data.table(base = "repaired", year = yr, block = "repair vs F",
                             ll_gain(m$y[te_i], plogis(m$eta_rep[te_i]), plogis(m$eta_F[te_i]), m$game_pk[te_i]))
  for (base in c("F", "repaired")) {
    m[, eta := if (base == "F") eta_F else eta_rep]
    tr <- m[split == "train"]; te <- m[split == "test"]
    p0 <- plogis(te$eta); p_prev <- p0
    for (k in names(steps)) {
      cat("  ", base, "+", k, "\n")
      f <- fit_offset(seq_formula(steps[[k]]), tr)
      p <- as.numeric(predict(f, newdata = te, type = "response"))
      out[[paste(base, k)]] <- data.table(base = base, year = yr, block = k, ll_gain(te$y, p, p_prev, te$game_pk))
      p_prev <- p; rm(f); invisible(gc())
    }
    out[[paste(base, "total")]] <- data.table(base = base, year = yr, block = "total", ll_gain(te$y, p_prev, p0, te$game_pk))
    out[[paste(base, "ll")]] <- data.table(base = base, year = yr, block = "log loss of base", diff = log_loss(te$y, p0), ci_low = NA, ci_high = NA)
    rm(tr, te); invisible(gc())
  }
  res <- rbindlist(out); saveRDS(res, f_out); print(res)
  cat(yr, "took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min\n")
  rm(m); invisible(gc())
}

g <- rbindlist(lapply(list.files(DIR, pattern = "^20[0-9]{2}\\.rds$", full.names = TRUE), readRDS))
g[, se := (ci_high - ci_low) / 3.92]
cat("\n==== Increments by season (negative = helps) ====\n")
print(dcast(g[, .(base, block, year, diff = round(diff, 6))], base + block ~ year, value.var = "diff"))
fwrite(g, paste0("output/tables/abs_swing_noleak_gains", if (SMOKE) "_smoke" else "", ".csv"))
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
jg <- rbindlist(lapply(split(g[block != "log loss of base"], by = c("base", "block")), function(x) {
  v <- setNames(x$diff, x$year); s <- setNames(x$se, x$year)
  placebo_judge(v, s, paste(x$base[1], "|", x$block[1]))
}))
cat("\n==== Placebo judgment (d > 0 = effect shrank in 2026) ====\n"); print(jg, digits = 3)
fwrite(jg, "output/tables/abs_swing_noleak_judge.csv")
cat("Done.\n")
