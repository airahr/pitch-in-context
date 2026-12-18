# 08a_tau_speed_batter.R
# Follow-up to 07c. Three questions.
#
# Part 1 (2023 sel fit, valid eval). Is the decision point a FUNCTION of pitch
#   speed rather than one fixed distance? 07c's tertiles hinted that slow
#   pitches are decided later AND closer (24.6 ft at 82 mph vs 30.9 ft at
#   95 mph), which neither a fixed time nor a fixed distance allows.
#   Row-wise rule D_i = D0 + c * (release_speed_i - 90), tau_i = time from
#   y = plate front + D_i to the plate. Grid D0 in {24.6, 27.8, 30.9} ft,
#   c in {0, 0.25, 0.5, 0.75, 1.0} ft/mph (the tertiles suggest c ~ 0.5;
#   negative c is excluded because both grids in 07c moved the same way).
#   c = 0 columns reuse 07c's cached distance fits. Best rule vs the best
#   fixed distance (27.8 ft) by game bootstrap on the validation games.
# Part 2 (2025, 2026; one 50/50 game split per season, seed = year, as 06b).
#   Per-batter decision point on the time grid for 2025 and 2026, fitted
#   within each season (train half) and scored on the other half, so with
#   2023/2024 from 07c's cached etas every batter gets up to 4 yearly
#   estimates: test-retest across consecutive years, pooled mean tau, and an
#   ABS control (2025 vs 2026 shift; ABS should not move decision timing).
# Part 3 (no fits). Bat tracking 2024-2026 (2025-26 add attack_angle,
#   swing_path_tilt and the contact-depth intercept_ball_minus_batter_pos_y).
#   Pooled per-batter tau vs each tracking variable, with an
#   attenuation-corrected r from the posterior SDs. Then per-batter speed
#   adaptation (posterior tau on slow-tertile minus fast-tertile pitches,
#   pooled over years) vs contact-depth mean and SD: batters who can move the
#   contact point should adapt the decision point more.
#
# Model C (02d/07c: F without the ti() interactions) throughout; tau is
# identified with C only (CLAUDE.md 8.5). 12 new group fits in Part 1 and
# 18 in Part 2, 5-10 min each, all cached in models/decision_point/;
# roughly 3-4 h in all. Occasional REML fits converge slowly (07c saw one
# tau take 2 h); the caches make a rerun cheap.
# Env: SMOKE=1 subsamples games, shrinks both grids and skips all caching.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")
source("R/season_pipeline.R")
source("R/surprisal.R")        # season_pipeline sourcing convention
source("R/sequence_features.R")
source("R/sequence_models.R")

CORES <- 4
SMOKE <- nzchar(Sys.getenv("SMOKE"))
V0 <- 90                        # mph centering for the speed rule
dir.create("models/decision_point", showWarnings = FALSE, recursive = TRUE)

form_F <- swing_formulas()$F
f_terms <- attr(terms(form_F), "term.labels")
form_C <- reformulate(f_terms[!startsWith(f_terms, "ti(")], response = "y")

taus <- seq(0.15, 0.35, by = 0.025)
D0s  <- c(24.6, 27.8, 30.9)
cs   <- c(0, 0.25, 0.5, 0.75, 1.0)
MIN_FULL <- 500; MIN_HALF <- 250; MIN_SPEED <- 100
if (SMOKE) { taus <- c(0.2, 0.25); D0s <- 27.8; cs <- c(0, 0.5); MIN_FULL <- MIN_HALF <- 50; MIN_SPEED <- 30 }

post_grid <- function(ll_dt, keys, vals, min_n) {
  s <- ll_dt[, c(list(n = .N), lapply(.SD, sum)), by = batter, .SDcols = keys]
  s <- s[n >= min_n]
  if (!nrow(s)) return(data.table())
  mat <- as.matrix(s[, keys, with = FALSE])
  mat <- exp(mat - apply(mat, 1, max)); w <- mat / rowSums(mat)
  data.table(batter = as.integer(as.character(s$batter)), n = s$n,
             post_mean = as.numeric(w %*% vals),
             post_sd = sqrt(pmax(as.numeric(w %*% vals^2) - as.numeric(w %*% vals)^2, 0)))
}
ll_col <- function(eta, y) { p <- pmin(pmax(plogis(eta), 1e-6), 1 - 1e-6); y * log(p) + (1 - y) * log(1 - p) }

# ---- Part 1: D(v) = D0 + c (v - 90) on 2023 ----------------------------------------
d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d)
rm(d); invisible(gc())
m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
if (SMOKE) { set.seed(1); m <- m[game_pk %in% sample(unique(game_pk), 300)] }
sel <- m$in_sel; held <- !m$in_sel

grid1 <- CJ(D0 = D0s, c = cs)
grid1[, key := fifelse(c == 0, sprintf("distance_%s", D0), sprintf("dline_%s_%s", D0, c))]
h <- m[held, .(game_pk, batter, game_year, split, y, release_speed)]
for (i in seq_len(nrow(grid1))) {
  g <- grid1[i]
  f <- sprintf("models/decision_point/eta_%s.rds", g$key)
  if (!SMOKE && file.exists(f)) e <- readRDS(f) else {
    cat("Fitting", g$key, "\n")
    Dv <- pmax(g$D0 + g$c * (m$release_speed - V0), 8)
    tau_v <- m$t_plate - time_to_y(PLATE_PLANES[["front"]] + Dv, m$vy0, m$ay)
    set_projection(m, tau_v)
    e <- fit_by_group(m, form_C, sel, held, CORES)
    if (!SMOKE) saveRDS(e, f)
  }
  set(h, j = g$key, value = ll_col(e, h$y))
}
v <- h[split == "valid"]
grid1[, valid_log_loss := sapply(key, function(k) -mean(v[[k]]))]
cat("\n==== Part 1: speed rule D0 + c (v - 90), validation log loss ====\n")
print(dcast(grid1, D0 ~ c, value.var = "valid_log_loss"))
best1 <- grid1[which.min(valid_log_loss)]
base1 <- grid1[D0 == 27.8 & c == 0]
cat(sprintf("\nBest rule: D0 = %.1f, c = %.2f (ll %.6f); fixed distance 27.8 ll %.6f\n",
            best1$D0, best1$c, best1$valid_log_loss, base1$valid_log_loss))
p_from_ll <- function(k) ifelse(v$y == 1, exp(v[[k]]), 1 - exp(v[[k]]))
boot_keys <- function(ka, kb) bootstrap_ll_diff(v$y, p_from_ll(ka), p_from_ll(kb), v$game_pk)
b <- boot_keys(best1$key, base1$key)
cat(sprintf("Best rule vs fixed 27.8 ft (negative = rule better): %.6f [%.6f, %.6f]\n", b[[1]], b[[2]], b[[3]]))
v[, speed := cut(release_speed, quantile(release_speed, c(0, 1/3, 2/3, 1)), include.lowest = TRUE,
                 labels = c("slow", "middle", "fast"))]
sp <- rbindlist(lapply(grid1$key, function(k) v[, .(key = k, ll = -mean(get(k))), by = speed]))
sp <- grid1[, .(key, D0, c)][sp, on = "key"]
sp[, rel := ll - min(ll), by = speed]
cat("\nBest rule per speed tertile (does c > 0 absorb the tertile mismatch?):\n")
print(sp[, .SD[which.min(ll)], by = speed][order(speed), .(speed, D0, c)])
if (!SMOKE) {
  fwrite(grid1, "output/tables/tau_speed_grid.csv")
  fwrite(sp, "output/tables/tau_speed_by_tertile.csv")
  png("output/figures/tau_speed.png", width = 1600, height = 700, res = 140)
  par(mfrow = c(1, 2), mar = c(4.5, 5, 3, 1))
  cols_d <- setNames(c("#2166AC", "grey40", "#B2182B"), D0s)
  plot(NA, xlim = range(cs), ylim = range(grid1$valid_log_loss),
       xlab = "c (ft per mph)", ylab = "Validation log loss", main = "D(v) = D0 + c (v - 90)")
  for (dd in D0s) { o <- grid1[D0 == dd][order(c)]; lines(o$c, o$valid_log_loss, type = "b", pch = 19, col = cols_d[as.character(dd)]) }
  legend("topright", legend = paste("D0 =", D0s, "ft"), col = cols_d, lwd = 2, bty = "n")
  cols_s <- c(slow = "#2166AC", middle = "grey40", fast = "#B2182B")
  o0 <- sp[D0 == best1$D0]
  plot(NA, xlim = range(cs), ylim = c(0, max(o0$rel) * 1.05), xlab = "c (ft per mph)",
       ylab = "Log loss minus tertile best", main = sprintf("By speed tertile at D0 = %.1f", best1$D0))
  for (q in names(cols_s)) { o <- o0[speed == q][order(c)]; lines(o$c, o$rel, type = "b", pch = 19, col = cols_s[q]) }
  legend("top", legend = names(cols_s), col = cols_s, lwd = 2, bty = "n")
  dev.off()
}

# ---- Part 2: per-batter tau, 2023-2026 ----------------------------------------------
tkeys <- sprintf("time_%s", taus)
for (k in seq_along(tkeys)) {          # 2023/2024 pointwise lls from 07c's caches
  f <- sprintf("models/decision_point/eta_%s.rds", tkeys[k])
  if (!SMOKE && file.exists(f)) e <- readRDS(f) else {
    cat("Fitting", tkeys[k], "(2023)\n")
    set_projection(m, taus[k])
    e <- fit_by_group(m, form_C, sel, held, CORES)
    if (!SMOKE) saveRDS(e, f)
  }
  set(h, j = tkeys[k], value = ll_col(e, h$y))
}
rm(m); invisible(gc())

years <- list()
years[["2023"]] <- h[game_year == 2023]
years[["2024"]] <- h[game_year == 2024]
for (yr in if (SMOKE) 2026 else c(2025, 2026)) {
  dd <- load_season(yr)
  ms <- season_table(dd, yr, "swing", tau = 0.25)
  rm(dd); invisible(gc())
  ms <- ms[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
  if (SMOKE) { set.seed(1); ms <- ms[game_pk %in% sample(unique(game_pk), 300)] }
  hs <- ms[split == "test", .(game_pk, batter, y, release_speed)]
  for (k in seq_along(tkeys)) {
    f <- sprintf("models/decision_point/eta_s%d_%s.rds", yr, tkeys[k])
    if (!SMOKE && file.exists(f)) e <- readRDS(f) else {
      cat("Fitting", tkeys[k], "(", yr, ")\n")
      set_projection(ms, taus[k])
      e <- fit_by_group(ms, form_C, ms$split == "train", ms$split == "test", CORES)
      if (!SMOKE) saveRDS(e, f)
    }
    set(hs, j = tkeys[k], value = ll_col(e, hs$y))
  }
  years[[as.character(yr)]] <- hs
  rm(ms); invisible(gc())
}

bat_yr <- rbindlist(lapply(names(years), function(yy) {
  r <- post_grid(years[[yy]], tkeys, taus, if (yy %in% c("2023", "2024")) MIN_FULL else MIN_HALF)
  if (nrow(r)) r[, year := as.integer(yy)]; r
}), fill = TRUE)
wide <- dcast(bat_yr, batter ~ year, value.var = c("post_mean", "post_sd", "n"))
cat("\n==== Part 2: per-batter decision point (time grid) ====\n")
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
  cat(sprintf("  ABS control, 2026 - 2025 mean shift: %+.4f s (SE %.4f, n %d)\n",
              mean(dlt), sd(dlt) / sqrt(length(dlt)), length(dlt)))
}
mcols <- grep("^post_mean_", names(wide), value = TRUE)
scols <- sub("mean", "sd", mcols)
wide[, k_years := rowSums(!is.na(as.matrix(.SD))), .SDcols = mcols]
wide[, tau_bar := rowMeans(as.matrix(.SD), na.rm = TRUE), .SDcols = mcols]
wide[, err_var := rowMeans(as.matrix(.SD)^2, na.rm = TRUE) / k_years, .SDcols = scols]
pool <- wide[k_years >= 2]
rel <- max(1 - mean(pool$err_var) / var(pool$tau_bar), 0.05)
cat(sprintf("  pooled: %d batters with >= 2 years, reliability of tau_bar %.2f\n", nrow(pool), rel))
if (!SMOKE) fwrite(bat_yr, "output/tables/batter_tau_years.csv")

# ---- Part 3: bat tracking and speed adaptation --------------------------------------
cat("\n==== Part 3: bat tracking 2024-2026 ====\n")
bt_all <- rbindlist(lapply(if (SMOKE) 2025 else 2024:2026, function(yr) {
  raw <- sprintf("data/raw/stats_%d.csv", yr)
  cols <- intersect(c("bat_speed", "swing_length", "attack_angle", "swing_path_tilt",
                      "intercept_ball_minus_batter_pos_y_inches"), names(fread(raw, nrows = 0)))
  r <- fread(raw, select = c("batter", cols), na.strings = c("", "NA", "null"))
  setnames(r, "intercept_ball_minus_batter_pos_y_inches", "intercept_y", skip_absent = TRUE)
  r <- r[!is.na(bat_speed)]
  r <- r[, .SD[bat_speed >= quantile(bat_speed, 0.1)], by = batter]   # competitive swings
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
tb <- merge(pool[, .(batter, k_years, tau_bar, err_var)], bt[n_swings >= 100], by = "batter")
vars <- intersect(c("bat_speed", "swing_length", "attack_angle", "swing_path_tilt", "intercept_y", "iy_sd"), names(tb))
res3 <- rbindlist(lapply(vars, function(vn) {
  o <- tb[!is.na(get(vn))]
  ct <- cor.test(o$tau_bar, o[[vn]])
  data.table(variable = vn, n = nrow(o), r = ct$estimate, p = ct$p.value, r_disattenuated = ct$estimate / sqrt(rel))
}))
cat("pooled tau_bar vs tracking (r_disattenuated divides by sqrt(reliability)):\n")
print(res3[, lapply(.SD, function(x) if (is.numeric(x)) round(x, 4) else x)])

# Speed adaptation: posterior tau on slow- vs fast-tertile pitches, pooled.
adapt <- rbindlist(lapply(names(years), function(yy) {
  hh <- years[[yy]]
  qs <- quantile(hh$release_speed, c(1/3, 2/3))
  a_s <- post_grid(hh[release_speed <= qs[1]], tkeys, taus, MIN_SPEED)
  a_f <- post_grid(hh[release_speed >= qs[2]], tkeys, taus, MIN_SPEED)
  j <- merge(a_s[, .(batter, tau_slow = post_mean)], a_f[, .(batter, tau_fast = post_mean)], by = "batter")
  j[, year := as.integer(yy)]; j
}), fill = TRUE)
ad <- adapt[, .(k = .N, adapt = mean(tau_slow - tau_fast)), by = batter][k >= 2]
cat(sprintf("\nspeed adaptation (tau_slow - tau_fast), %d batters, mean %+.4f s, sd %.4f\n",
            nrow(ad), mean(ad$adapt), sd(ad$adapt)))
ta <- merge(ad, bt[n_swings >= 100], by = "batter")
res4 <- rbindlist(lapply(intersect(c("intercept_y", "iy_sd", "bat_speed", "swing_length"), names(ta)), function(vn) {
  o <- ta[!is.na(get(vn))]
  ct <- cor.test(o$adapt, o[[vn]])
  data.table(variable = vn, n = nrow(o), r = ct$estimate, p = ct$p.value)
}))
cat("adaptation vs tracking:\n"); print(res4[, lapply(.SD, function(x) if (is.numeric(x)) round(x, 4) else x)])
if (!SMOKE) {
  fwrite(res3, "output/tables/batter_tau_tracking.csv")
  fwrite(ad, "output/tables/batter_tau_adaptation.csv")
  fwrite(tb, "output/tables/batter_tau_pooled.csv")
  # Four panels: the 2023-24 retest pair (full-season scoring on both axes,
  # the cleanest single-year look), the 2025-26 pair (half-season scoring,
  # noisier by construction), the split-half view of the pooled estimate
  # (two-year means; Spearman-Brown gives the 4-year reliability), and
  # contact-depth variability with decile means.
  png("output/figures/batter_tau.png", width = 1600, height = 1500, res = 140)
  par(mfrow = c(2, 2), mar = c(4.5, 4.5, 3, 1))
  pair_panel <- function(y1, y2, note) {
    c1 <- paste0("post_mean_", y1); c2 <- paste0("post_mean_", y2)
    if (!all(c(c1, c2) %in% names(wide))) return(invisible())
    o <- wide[!is.na(get(c1)) & !is.na(get(c2))]
    plot(o[[c1]], o[[c2]], pch = 19, col = adjustcolor("grey20", 0.5),
         xlab = sprintf("%d decision point (s)", y1), ylab = sprintf("%d decision point (s)", y2),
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
         xlab = "Mean of 2023 + 2025 (s)", ylab = "Mean of 2024 + 2026 (s)",
         main = sprintf("Two-year means, split halves (r = %.2f; 4-yr reliability %.2f)",
                        rh, 2 * rh / (1 + rh)))
    abline(0, 1, lty = 3)
  }
  if ("iy_sd" %in% names(tb)) {
    o <- tb[!is.na(iy_sd)]
    plot(o$iy_sd, o$tau_bar, pch = 19, col = adjustcolor("grey20", 0.5),
         xlab = "SD of contact depth (in), 2025-26", ylab = "Pooled decision point (s)",
         main = sprintf("vs contact-depth variability (r = %.2f)", cor(o$iy_sd, o$tau_bar)))
    o[, bin := cut(iy_sd, quantile(iy_sd, seq(0, 1, 0.1)), include.lowest = TRUE)]
    bm <- o[, .(x = mean(iy_sd), yv = mean(tau_bar)), by = bin]
    points(bm$x, bm$yv, pch = 15, col = "firebrick", cex = 1.4)
    abline(lm(o$tau_bar ~ o$iy_sd), col = "firebrick")
  }
  dev.off()
}
cat("Done.\n")
