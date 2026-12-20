# 08s: per-batter commit DISTANCE - the distance-stack replacement of the
# batter-level decision-point line (07c/08a was on the time grid, and its
# caches predate the 2026-12-18 spec fixes).
#   Part A (no fits): 2023/2024 per-batter D posteriors from the 08k
#     decision-grid eta caches (model C, in_sel fit, held = everything else).
#   Part B (20 group fits, cached): 2025/2026 within-season 50/50 fits on the
#     same distance grid, caches models/decision_point/eta_s<yr>_dist_<D>.rds.
#   Part C: retest pairs, ABS control (2026-2025 shift in ft), 4-year pooled
#     D_bar + reliability.
#   Part D: bat tracking correlations (disattenuated) and speed adaptation
#     (D_slow - D_fast) - distance versions of batter_tau_{tracking,adaptation}.
# Output: batter_D_{years,pooled,tracking,adaptation}.csv, batter_D.png.
# Runtime: Part B dominates, ~2-3 h. SMOKE=1: 300 games, tiny grid, 2026 only.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")
source("R/season_pipeline.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

CORES <- 4
SMOKE <- nzchar(Sys.getenv("SMOKE"))
dir.create("models/decision_point", showWarnings = FALSE, recursive = TRUE)

form_F <- swing_formulas()$F
f_terms <- attr(terms(form_F), "term.labels")
stopifnot("reformulate would drop the offset" = is.null(attr(terms(form_F), "offset")))
form_C <- reformulate(f_terms[!startsWith(f_terms, "ti(")], response = "y")

Ds <- seq(17.5, 40, by = 2.5)
MIN_FULL <- 500; MIN_HALF <- 250; MIN_SPEED <- 100
SEASONS <- c(2025, 2026)
if (SMOKE) { Ds_B <- c(25, 30) } else Ds_B <- Ds
if (SMOKE) { MIN_FULL <- MIN_HALF <- 50; MIN_SPEED <- 30; SEASONS <- 2026 }
dkeys <- sprintf("d_%.2f", Ds)

post_grid <- function(ll_dt, keys, vals, min_n) {
  keys <- intersect(keys, names(ll_dt))
  vv <- vals[match(keys, dkeys)]
  s <- ll_dt[, c(list(n = .N), lapply(.SD, sum)), by = batter, .SDcols = keys]
  s <- s[n >= min_n]
  if (!nrow(s)) return(data.table())
  mat <- as.matrix(s[, keys, with = FALSE])
  mat <- exp(mat - apply(mat, 1, max)); w <- mat / rowSums(mat)
  data.table(batter = as.integer(as.character(s$batter)), n = s$n,
             post_mean = as.numeric(w %*% vv),
             post_sd = sqrt(pmax(as.numeric(w %*% vv^2) - as.numeric(w %*% vv)^2, 0)))
}
ll_col <- function(eta, y) { p <- pmin(pmax(plogis(eta), 1e-6), 1 - 1e-6); y * log(p) + (1 - y) * log(1 - p) }

years <- list()

# ---- Part A: 2023/2024 from 08k caches (always full data) -------------------
cat("==== Part A: 2023/2024 from decision-grid caches ====\n")
d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d, stage = "swing")
rm(d); invisible(gc())
m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
h <- m[!m$in_sel, .(game_pk, batter, game_year, split, y, release_speed)]
rm(m); invisible(gc())
for (k in seq_along(Ds)) {
  f <- sprintf("models/decision_grid/eta_swing_dist_%.4f.rds", Ds[k])
  e <- readRDS(f)
  stopifnot(length(e) == nrow(h))
  set(h, j = dkeys[k], value = ll_col(e, h$y))
}
years[["2023"]] <- h[game_year == 2023]
years[["2024"]] <- h[game_year == 2024]
cat("rows 2023:", nrow(years[["2023"]]), " 2024:", nrow(years[["2024"]]), "\n")
rm(h); invisible(gc())

# ---- Part B: 2025/2026 within-season fits ------------------------------------
cat("==== Part B: season fits ====\n")
for (yr in SEASONS) {
  dd <- load_season(yr)
  ms <- season_table(dd, yr, "swing", tau = 0.25)
  rm(dd); invisible(gc())
  ms <- ms[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
  if (SMOKE) { set.seed(1); ms <- ms[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))] }
  hs <- ms[split == "test", .(game_pk, batter, y, release_speed)]
  for (k in seq_along(Ds_B)) {
    kk <- sprintf("d_%.2f", Ds_B[k])
    f <- sprintf("models/decision_point/eta_s%d_dist_%.2f.rds", yr, Ds_B[k])
    if (!SMOKE && file.exists(f)) e <- readRDS(f) else {
      cat("Fitting", kk, "(", yr, ")\n")
      tau_v <- pmax(ms$t_plate - time_to_y(PLATE_PLANES[["front"]] + Ds_B[k], ms$vy0, ms$ay), 0)
      set_projection(ms, tau_v)
      e <- fit_by_group(ms, form_C, ms$split == "train", ms$split == "test", CORES)
      if (!SMOKE) saveRDS(e, f)
    }
    set(hs, j = kk, value = ll_col(e, hs$y))
  }
  years[[as.character(yr)]] <- hs
  rm(ms); invisible(gc())
}

# ---- Part C: retest, ABS control, pooling -------------------------------------
cat("\n==== Part C: per-batter commit distance ====\n")
bat_yr <- rbindlist(lapply(names(years), function(yy) {
  r <- post_grid(years[[yy]], dkeys, Ds, if (yy %in% c("2023", "2024")) MIN_FULL else MIN_HALF)
  if (nrow(r)) r[, year := as.integer(yy)]; r
}), fill = TRUE)
wide <- dcast(bat_yr, batter ~ year, value.var = c("post_mean", "post_sd", "n"))
for (pr in list(c(2023, 2024), c(2024, 2025), c(2025, 2026))) {
  a <- paste0("post_mean_", pr[1]); b2 <- paste0("post_mean_", pr[2])
  if (all(c(a, b2) %in% names(wide))) {
    o <- wide[!is.na(get(a)) & !is.na(get(b2))]
    cat(sprintf("  %d vs %d: Pearson %.3f, Spearman %.3f, n = %d\n", pr[1], pr[2],
                cor(o[[a]], o[[b2]]), cor(o[[a]], o[[b2]], method = "spearman"), nrow(o)))
  }
}
if (all(c("post_mean_2025", "post_mean_2026") %in% names(wide))) {
  o <- wide[!is.na(post_mean_2025) & !is.na(post_mean_2026)]
  dlt <- o$post_mean_2026 - o$post_mean_2025
  cat(sprintf("  ABS control, 2026 - 2025 mean shift: %+.3f ft (SE %.3f, n %d)\n",
              mean(dlt), sd(dlt) / sqrt(length(dlt)), length(dlt)))
}
mcols <- grep("^post_mean_", names(wide), value = TRUE)
scols <- sub("mean", "sd", mcols)
wide[, k_years := rowSums(!is.na(as.matrix(.SD))), .SDcols = mcols]
wide[, D_bar := rowMeans(as.matrix(.SD), na.rm = TRUE), .SDcols = mcols]
wide[, err_var := rowMeans(as.matrix(.SD)^2, na.rm = TRUE) / k_years, .SDcols = scols]
pool <- wide[k_years >= 2]
rel <- max(1 - mean(pool$err_var) / var(pool$D_bar), 0.05)
cat(sprintf("  pooled: %d batters with >= 2 years, reliability of D_bar %.2f\n", nrow(pool), rel))
cat(sprintf("  league median D_bar: %.2f ft\n", median(pool$D_bar)))
cat("  top-5 earliest (largest D_bar):\n")
print(pool[order(-D_bar)][1:5, .(batter, k_years, D_bar)])
if (!SMOKE) fwrite(bat_yr, "output/tables/batter_D_years.csv")

# ---- Part D: bat tracking + speed adaptation ----------------------------------
cat("\n==== Part D: bat tracking ====\n")
bt_all <- rbindlist(lapply(if (SMOKE) 2025 else 2024:2026, function(yr) {
  raw <- sprintf("data/raw/stats_%d.csv", yr)
  cols <- intersect(c("bat_speed", "swing_length", "attack_angle", "swing_path_tilt",
                      "intercept_ball_minus_batter_pos_y_inches"), names(fread(raw, nrows = 0)))
  r <- fread(raw, select = c("batter", cols), na.strings = c("", "NA", "null"))
  setnames(r, "intercept_ball_minus_batter_pos_y_inches", "intercept_y", skip_absent = TRUE)
  r <- r[!is.na(bat_speed)]
  r <- r[, .SD[bat_speed >= quantile(bat_speed, 0.1)], by = batter]
  out <- r[, c(list(year = yr, n_swings = .N),
               lapply(.SD, mean, na.rm = TRUE)), by = batter,
           .SDcols = setdiff(names(r), "batter")]
  if ("intercept_y" %in% names(r)) out[r[, .(iy_sd = sd(intercept_y, na.rm = TRUE)), by = batter],
                                       iy_sd := i.iy_sd, on = "batter"]
  out
}), fill = TRUE)
bt <- bt_all[, c(list(n_swings = sum(n_swings)),
                 lapply(.SD, mean, na.rm = TRUE)), by = batter,
             .SDcols = setdiff(names(bt_all), c("batter", "year", "n_swings"))]
tb <- merge(pool[, .(batter, k_years, D_bar, err_var)], bt[n_swings >= 100], by = "batter")
vars <- intersect(c("bat_speed", "swing_length", "attack_angle", "swing_path_tilt", "intercept_y", "iy_sd"), names(tb))
res3 <- rbindlist(lapply(vars, function(vn) {
  o <- tb[!is.na(get(vn))]
  ct <- cor.test(o$D_bar, o[[vn]])
  data.table(variable = vn, n = nrow(o), r = ct$estimate, p = ct$p.value, r_disattenuated = ct$estimate / sqrt(rel))
}))
cat("pooled D_bar vs tracking (r_disattenuated divides by sqrt(reliability)):\n")
print(res3[, lapply(.SD, function(x) if (is.numeric(x)) round(x, 4) else x)])

adapt <- rbindlist(lapply(names(years), function(yy) {
  hh <- years[[yy]]
  qs <- quantile(hh$release_speed, c(1/3, 2/3))
  a_s <- post_grid(hh[release_speed <= qs[1]], dkeys, Ds, MIN_SPEED)
  a_f <- post_grid(hh[release_speed >= qs[2]], dkeys, Ds, MIN_SPEED)
  if (!nrow(a_s) || !nrow(a_f)) return(data.table())
  j <- merge(a_s[, .(batter, D_slow = post_mean)], a_f[, .(batter, D_fast = post_mean)], by = "batter")
  j[, year := as.integer(yy)]; j
}), fill = TRUE)
ad <- adapt[, .(k = .N, adapt = mean(D_slow - D_fast)), by = batter][k >= 2]
cat(sprintf("\nspeed adaptation (D_slow - D_fast), %d batters, mean %+.3f ft, sd %.3f\n",
            nrow(ad), mean(ad$adapt), sd(ad$adapt)))
ta <- merge(ad, bt[n_swings >= 100], by = "batter")
res4 <- rbindlist(lapply(intersect(c("intercept_y", "iy_sd", "bat_speed", "swing_length"), names(ta)), function(vn) {
  o <- ta[!is.na(get(vn))]
  ct <- cor.test(o$adapt, o[[vn]])
  data.table(variable = vn, n = nrow(o), r = ct$estimate, p = ct$p.value)
}))
cat("adaptation vs tracking:\n"); print(res4[, lapply(.SD, function(x) if (is.numeric(x)) round(x, 4) else x)])

if (!SMOKE) {
  fwrite(res3, "output/tables/batter_D_tracking.csv")
  fwrite(ad, "output/tables/batter_D_adaptation.csv")
  fwrite(tb, "output/tables/batter_D_pooled.csv")
  png("output/figures/batter_D.png", width = 1600, height = 1500, res = 140)
  par(mfrow = c(2, 2), mar = c(4.5, 4.5, 3, 1))
  pair_panel <- function(y1, y2, note) {
    c1 <- paste0("post_mean_", y1); c2 <- paste0("post_mean_", y2)
    if (!all(c(c1, c2) %in% names(wide))) return(invisible())
    o <- wide[!is.na(get(c1)) & !is.na(get(c2))]
    plot(o[[c1]], o[[c2]], pch = 19, col = adjustcolor("grey20", 0.5),
         xlab = sprintf("%d commit distance (ft)", y1), ylab = sprintf("%d commit distance (ft)", y2),
         main = sprintf("Same batter, %d vs %d (r = %.2f, %s)", y1, y2, cor(o[[c1]], o[[c2]]), note))
    abline(0, 1, lty = 3)
  }
  pair_panel(2023, 2024, "full seasons")
  pair_panel(2025, 2026, "half seasons")
  m4 <- paste0("post_mean_", 2023:2026)
  if (all(m4 %in% names(wide))) {
    ok <- wide[, rowSums(is.na(.SD)) == 0, .SDcols = m4]
    o <- copy(wide[ok])
    o[, `:=`(odd = (post_mean_2023 + post_mean_2025) / 2,
             even = (post_mean_2024 + post_mean_2026) / 2)]
    rh <- cor(o$odd, o$even)
    plot(o$odd, o$even, pch = 19, col = adjustcolor("grey20", 0.5),
         xlab = "Mean of 2023 + 2025 (ft)", ylab = "Mean of 2024 + 2026 (ft)",
         main = sprintf("Two-year means, split halves (r = %.2f; 4-yr reliability %.2f)",
                        rh, 2 * rh / (1 + rh)))
    abline(0, 1, lty = 3)
  }
  if ("iy_sd" %in% names(tb)) {
    o <- tb[!is.na(iy_sd)]
    plot(o$iy_sd, o$D_bar, pch = 19, col = adjustcolor("grey20", 0.5),
         xlab = "SD of contact depth (in), 2025-26", ylab = "Pooled commit distance (ft)",
         main = sprintf("vs contact-depth variability (r = %.2f)", cor(o$iy_sd, o$D_bar)))
    o[, bin := cut(iy_sd, quantile(iy_sd, seq(0, 1, 0.1)), include.lowest = TRUE)]
    bm <- o[, .(x = mean(iy_sd), yv = mean(D_bar)), by = bin]
    points(bm$x, bm$yv, pch = 15, col = "firebrick", cex = 1.4)
    abline(lm(o$D_bar ~ o$iy_sd), col = "firebrick")
  }
  dev.off()
}
cat("Done.\n")
