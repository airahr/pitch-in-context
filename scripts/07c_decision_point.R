# 07c_decision_point.R
# When does the batter decide: a fixed TIME before the plate, or a fixed
# DISTANCE from the plate? And does it differ by batter?
#
# Part 1 (global). Swing baseline C (02d: F without the projected x late-break
#   interactions, so its fit depends clearly on the decision point) fitted on
#   the 2023 selection games for
#     time grid:     tau = 0.15, 0.175, ..., 0.35 s before the plate
#     distance grid: decision when the ball is D ft in front of the plate,
#                    tau_i = t_plate - t(y = 17/12 + D) per pitch.
#                    D values matched to the time grid: D_k = median distance
#                    the ball travels in its last tau_k seconds.
#   Compared on the 2023 validation games (log loss, game bootstrap).
# Part 2 (speed test, no extra fits). If batters decide at a fixed distance, the
#   best TIME point is earlier for slow pitches and later for fast ones; if at a
#   fixed time, it is the same for all speeds. Validation log loss by
#   release-speed tertile for every grid point.
# Part 3 (per batter, no extra fits). Each batter's log likelihood of his own
#   held-out pitches under every grid point -> posterior over the grid (flat
#   prior) -> posterior mean decision point. Estimated separately from 2023
#   (games not used for fitting) and 2024; test-retest correlation shows
#   whether batters really differ. Then related to bat tracking (2024 raw
#   Savant: bat_speed, swing_length), if those columns exist.
#
# 18 group fits, about 5-10 min each; every fit is cached in
# models/decision_point/ and skipped on a rerun.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")

CORES <- 4
if (!exists("MIN_PA_PITCHES")) MIN_PA_PITCHES <- 500   # batter's held-out pitches per year for Part 3
dir.create("models/decision_point", showWarnings = FALSE, recursive = TRUE)

d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d)
rm(d); invisible(gc())
m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]

form_F <- swing_formulas()$F
f_terms <- attr(terms(form_F), "term.labels")
form_C <- reformulate(f_terms[!startsWith(f_terms, "ti(")], response = "y")

# Distance (ft in front of the plate front) where the ball is tau s before the plate.
y_at <- function(t, vy0, ay) Y_REF + vy0 * t + 0.5 * ay * t^2
dist_before <- function(tau) y_at(m$t_plate - tau, m$vy0, m$ay) - PLATE_PLANES[["front"]]
tau_for_D <- function(D) m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D, m$vy0, m$ay)

taus <- seq(0.15, 0.35, by = 0.025)
Ds   <- sapply(taus, function(t) round(median(dist_before(t), na.rm = TRUE), 1))
cat("Matched grids (time s -> median distance ft):\n"); print(data.table(tau = taus, D = Ds))

sel  <- m$in_sel
held <- !m$in_sel                       # every row not used for fitting
grid <- rbind(data.table(kind = "time", value = taus, med_tau = taus),
              data.table(kind = "distance", value = Ds,
                         med_tau = sapply(Ds, function(D) median(tau_for_D(D), na.rm = TRUE))))
eta <- list()
for (i in seq_len(nrow(grid))) {
  g <- grid[i]; key <- sprintf("%s_%s", g$kind, g$value)
  f <- sprintf("models/decision_point/eta_%s.rds", key)
  if (file.exists(f)) { eta[[key]] <- readRDS(f); next }
  cat("Fitting", key, "\n")
  tau_v <- if (g$kind == "time") g$value else tau_for_D(g$value)
  set_projection(m, tau_v)
  e <- fit_by_group(m, form_C, sel, held, CORES)
  saveRDS(e, f); eta[[key]] <- e
}
grid[, key := sprintf("%s_%s", kind, value)]

# Pointwise log likelihood of the held-out rows for every grid point.
h <- m[held, .(game_pk, batter, game_year, split, y, release_speed)]
for (k in grid$key) {
  p <- pmin(pmax(plogis(eta[[k]]), 1e-6), 1 - 1e-6)
  set(h, j = k, value = h$y * log(p) + (1 - h$y) * log(1 - p))
}
v <- h[split == "valid"]

# ---- Part 1 --------------------------------------------------------------------------
grid[, valid_log_loss := sapply(key, function(k) -mean(v[[k]]))]
cat("\n==== Validation log loss ====\n"); print(grid[, .(kind, value, med_tau, valid_log_loss)])
best <- grid[, .SD[which.min(valid_log_loss)], by = kind]
cat("\nBest of each:\n"); print(best)
bt <- best[kind == "time", key]; bd <- best[kind == "distance", key]
b <- bootstrap_ll_diff(v$y, plogis(eta[[bd]][h$split == "valid"]), plogis(eta[[bt]][h$split == "valid"]), v$game_pk)
cat(sprintf("\nBest distance vs best time (negative = distance better): %.6f [%.6f, %.6f]\n", b[[1]], b[[2]], b[[3]]))
fwrite(grid[, .(kind, value, med_tau, valid_log_loss)], "output/tables/decision_point_grid.csv")

# ---- Part 2 --------------------------------------------------------------------------
v[, speed := cut(release_speed, quantile(release_speed, c(0, 1/3, 2/3, 1)), include.lowest = TRUE,
                 labels = c("slow", "middle", "fast"))]
sp <- rbindlist(lapply(grid$key, function(k)
  v[, .(key = k, ll = -mean(get(k)), n = .N, mph = mean(release_speed)), by = speed]))
sp <- grid[, .(key, kind, value, med_tau)][sp, on = "key"]
sp[, rel := ll - min(ll), by = .(kind, speed)]
cat("\n==== Best grid point by speed tertile ====\n")
print(sp[, .SD[which.min(ll)], by = .(kind, speed)][order(kind, speed), .(kind, speed, mph = round(mph, 1), value, med_tau)])
fwrite(sp, "output/tables/decision_point_by_speed.csv")

png("output/figures/decision_point_speed.png", width = 1600, height = 700, res = 140)
par(mfrow = c(1, 2), mar = c(4.5, 5, 3, 1))
cols <- c(slow = "#2166AC", middle = "grey40", fast = "#B2182B")
for (kd in c("time", "distance")) {
  s <- sp[kind == kd]
  plot(NA, xlim = range(s$value), ylim = c(0, max(s$rel) * 1.05),
       xlab = if (kd == "time") "Decision point: seconds before the plate" else "Decision point: feet in front of the plate",
       ylab = "Log loss minus the best (validation)", main = paste(kd, "grid, by pitch speed"))
  for (q in names(cols)) { o <- s[speed == q][order(value)]; lines(o$value, o$rel, type = "b", pch = 19, col = cols[q]) }
  legend("topleft", legend = sprintf("%s (%.0f mph)", names(cols), s[, mean(mph), by = speed][match(names(cols), speed), V1]),
         col = cols, lwd = 2, bty = "n")
}
dev.off()

# ---- Part 3 --------------------------------------------------------------------------
per_batter <- function(rows, kind_) {
  ks <- grid[kind == kind_, key]; vals <- grid[kind == kind_, value]
  ll <- rows[, lapply(.SD, sum), by = batter, .SDcols = ks]
  n  <- rows[, .N, by = batter]
  mat <- as.matrix(ll[, ..ks]); mat <- exp(mat - apply(mat, 1, max)); w <- mat / rowSums(mat)
  data.table(batter = as.integer(as.character(ll$batter)), n = n[match(ll$batter, batter), N],
             post_mean = as.numeric(w %*% vals), post_sd = sqrt(pmax(as.numeric(w %*% vals^2) - as.numeric(w %*% vals)^2, 0)))
}
bat <- list()
for (kd in c("time", "distance")) {
  a <- per_batter(h[game_year == 2023], kd)[n >= MIN_PA_PITCHES]
  c2 <- per_batter(h[game_year == 2024], kd)[n >= MIN_PA_PITCHES]
  j <- merge(a, c2, by = "batter", suffixes = c("_2023", "_2024"))
  j[, kind := kd]; bat[[kd]] <- j
  cat(sprintf("\n==== Per-batter decision point (%s grid), %d batters ====\n", kd, nrow(j)))
  cat(sprintf("  test-retest correlation 2023 vs 2024: Pearson %.3f, Spearman %.3f\n",
              cor(j$post_mean_2023, j$post_mean_2024), cor(j$post_mean_2023, j$post_mean_2024, method = "spearman")))
  cat(sprintf("  spread of batter means %.4f vs mean posterior SD %.4f (2024)\n", sd(j$post_mean_2024), mean(j$post_sd_2024)))
  set.seed(1)
  null <- replicate(1000, cor(j$post_mean_2023, sample(j$post_mean_2024)))
  cat(sprintf("  permutation p (one-sided): %.4f\n", mean(null >= cor(j$post_mean_2023, j$post_mean_2024))))
}
bat <- rbindlist(bat)

# Bat tracking (2024 raw Savant), if available.
raw <- "data/raw/stats_2024.csv"
hdr <- names(fread(raw, nrows = 0))
bt_cols <- intersect(c("bat_speed", "swing_length"), hdr)
if (length(bt_cols)) {
  r <- fread(raw, select = c("batter", bt_cols), na.strings = c("", "NA", "null"))
  r <- r[!is.na(get(bt_cols[1]))]
  # competitive swings only (Savant: bat speed above the batter's 10th percentile)
  r <- r[, .SD[get(bt_cols[1]) >= quantile(get(bt_cols[1]), 0.1)], by = batter]
  bm <- r[, c(list(n_swings = .N), lapply(.SD, mean)), by = batter, .SDcols = bt_cols]
  bat <- merge(bat, bm, by = "batter", all.x = TRUE)
  cat("\n==== Decision point vs bat tracking (2024) ====\n")
  for (kd in c("time", "distance")) for (bc in bt_cols) {
    o <- bat[kind == kd & !is.na(get(bc)) & n_swings >= 100]
    ct <- cor.test(o$post_mean_2024, o[[bc]])
    ct2 <- cor.test((o$post_mean_2023 + o$post_mean_2024) / 2, o[[bc]])
    cat(sprintf("  %-8s vs %-12s: r(2024) = %.3f (p %.3g), r(2023+2024 avg) = %.3f (p %.3g), n = %d\n",
                kd, bc, ct$estimate, ct$p.value, ct2$estimate, ct2$p.value, nrow(o)))
  }
} else cat("\nNo bat-tracking columns in", raw, "- skipping.\n")
fwrite(bat, "output/tables/decision_point_batters.csv")

png("output/figures/decision_point_batters.png", width = 1600, height = 750, res = 140)
par(mfrow = c(1, 1 + length(bt_cols)), mar = c(4.5, 4.5, 3, 1))
o <- bat[kind == "time"]
plot(o$post_mean_2023, o$post_mean_2024, pch = 19, col = adjustcolor("grey20", 0.5),
     xlab = "2023 decision point (s before plate)", ylab = "2024 decision point (s before plate)",
     main = sprintf("Same batter, two seasons (r = %.2f)", cor(o$post_mean_2023, o$post_mean_2024)))
abline(0, 1, lty = 3)
for (bc in bt_cols) {
  oo <- o[!is.na(get(bc)) & n_swings >= 100]
  plot(oo[[bc]], (oo$post_mean_2023 + oo$post_mean_2024) / 2, pch = 19, col = adjustcolor("grey20", 0.5),
       xlab = paste("2024", bc), ylab = "Decision point, 2023-24 average (s)",
       main = sprintf("vs %s (r = %.2f)", bc, cor(oo[[bc]], (oo$post_mean_2023 + oo$post_mean_2024) / 2)))
  abline(lm((oo$post_mean_2023 + oo$post_mean_2024) / 2 ~ oo[[bc]]), col = "firebrick")
}
dev.off()

png("output/figures/decision_point_curves.png", width = 1100, height = 700, res = 140)
par(mar = c(4.5, 5, 3, 1))
plot(NA, xlim = range(grid$med_tau), ylim = range(grid$valid_log_loss),
     xlab = "Decision point (median seconds before the plate)", ylab = "Validation log loss",
     main = "Fixed time vs fixed distance")
for (kd in c("time", "distance")) { o <- grid[kind == kd][order(med_tau)]
  lines(o$med_tau, o$valid_log_loss, type = "b", pch = 19, col = if (kd == "time") "grey20" else "firebrick") }
legend("top", legend = c("fixed time", "fixed distance"), col = c("grey20", "firebrick"), lwd = 2, bty = "n")
dev.off()
cat("Done.\n")
