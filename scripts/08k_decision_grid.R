# 08k: decision-point landscape, wider and finer (user request 2026-12-18).
# 07c mapped tau over 0.15-0.35 s (swing only, 0.025 steps) and 04a's whiff
# grid was censored at its 0.15 lower edge. Here, for BOTH stages (swing,
# whiff) and BOTH criteria (time before plate, distance in front of plate):
#   - a wide coarse grid, extended outward if the optimum sits on an edge,
#   - then midpoint refinements (half-step) across the basin of the optimum.
# Model C (F without the ti() interactions - the spec that identifies the
# decision point, rule 8.5), fitted on the 2023 selection games per hand
# group, scored on the 2023 validation games. Also: per-speed-tertile curves
# and the best-distance vs best-time game bootstrap per stage.
# NOTE: runs AFTER the 2026-12-18 reclassification (foul_tip -> whiff, bunts
# out of memory classes, mid-PA pitcher changes dropped), so the whiff stage
# here uses the new y. Every grid point is cached in models/decision_grid/
# and skipped on rerun; a full run is ~70-90 group fits, overnight.
# Output: output/tables/decision_grid.csv, decision_grid_speed.csv,
#         output/figures/decision_grid.png

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
CORES <- 4
dir.create("models/decision_grid", showWarnings = FALSE, recursive = TRUE)

d <- readRDS("data/processed/pitches.rds")

COARSE <- list(
  swing = list(time = seq(0.075, 0.450, by = 0.025), dist = seq(10.0, 45.0, by = 2.5)),
  whiff = list(time = seq(0.025, 0.300, by = 0.025), dist = seq(2.5, 40.0, by = 2.5)))
STEP <- list(time = 0.025, dist = 2.5)
if (SMOKE) COARSE <- list(
  swing = list(time = c(0.15, 0.25, 0.35), dist = c(15, 25, 35)),
  whiff = list(time = c(0.05, 0.15, 0.25), dist = c(10, 20, 30)))

all_rows <- list(); all_sp <- list()

for (stage in c("swing", "whiff")) {
  cat("\n==== stage:", stage, "====\n")
  m <- prepare_swing_features(d, stage = stage)
  m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
  if (SMOKE) { set.seed(1); m <- m[game_pk %in% sample(unique(game_pk), 300)] }

  form_F <- swing_formulas()$F
  f_terms <- attr(terms(form_F), "term.labels")
  form_C <- reformulate(f_terms[!startsWith(f_terms, "ti(")], response = "y")

  tau_for_D <- function(D) m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D, m$vy0, m$ay)
  sel  <- m$in_sel
  held <- !m$in_sel
  h <- m[held, .(game_pk, split, y, release_speed)]

  point_ll <- function(kind, value) {           # returns valid log loss, caches eta
    key <- sprintf("%s_%s_%.4f", stage, kind, value)
    f <- sprintf("models/decision_grid/eta_%s%s.rds", key, sfx)
    if (file.exists(f)) e <- readRDS(f) else {
      cat("fitting", key, "\n")
      tau_v <- if (kind == "time") value else tau_for_D(value)
      tau_v <- pmax(tau_v, 0)
      set_projection(m, tau_v)
      e <- fit_by_group(m, form_C, sel, held, CORES)
      saveRDS(e, f)
    }
    p <- pmin(pmax(plogis(e), 1e-6), 1 - 1e-6)
    ll <- h$y * log(p) + (1 - h$y) * log(1 - p)
    list(ll = -mean(ll[h$split == "valid"]), eta = e)
  }

  for (kind in c("time", "dist")) {
    vals <- COARSE[[stage]][[kind]]
    res <- new.env(); lls <- sapply(vals, function(v) point_ll(kind, v)$ll)
    done <- data.table(value = vals, ll = lls)
    # extend outward while the optimum sits on an edge (at most 4 steps each way)
    for (i in 1:4) {
      vstar <- done[which.min(ll), value]; s <- STEP[[kind]]
      ext <- NULL
      if (vstar == min(done$value) && vstar - s > 0) ext <- vstar - s
      if (vstar == max(done$value)) ext <- vstar + s
      if (is.null(ext) || SMOKE) break
      done <- rbind(done, data.table(value = ext, ll = point_ll(kind, ext)$ll))
    }
    # midpoint refinement across the basin: v* +- s/2, +- 3s/2
    vstar <- done[which.min(ll), value]; s <- STEP[[kind]]
    fine <- vstar + s * c(-1.5, -0.5, 0.5, 1.5) / 1
    fine <- setdiff(round(pmax(fine, 0.0001), 4), round(done$value, 4))
    for (v in fine) done <- rbind(done, data.table(value = v, ll = point_ll(kind, v)$ll))
    setorder(done, value)
    done[, `:=`(stage = stage, kind = kind)]
    all_rows[[paste(stage, kind)]] <- copy(done)

    # per-speed-tertile curves from the cached pointwise etas
    vq <- h[split == "valid"]
    vq[, speed := cut(release_speed, quantile(release_speed, c(0, 1/3, 2/3, 1)),
                      include.lowest = TRUE, labels = c("slow", "middle", "fast"))]
    sp <- rbindlist(lapply(done$value, function(v) {
      e <- point_ll(kind, v)$eta
      vq[, p := pmin(pmax(plogis(e[h$split == "valid"]), 1e-6), 1 - 1e-6)]
      vq[, .(stage, kind, value = v, ll = -mean(y * log(p) + (1 - y) * log(1 - p)),
             mph = mean(release_speed)), by = speed]
    }))
    all_sp[[paste(stage, kind)]] <- sp
  }

  # best distance vs best time, game bootstrap on validation
  g <- rbindlist(all_rows[paste(stage, c("time", "dist"))])
  bt <- g[kind == "time"][which.min(ll)]; bd <- g[kind == "dist"][which.min(ll)]
  et <- point_ll("time", bt$value)$eta; ed <- point_ll("dist", bd$value)$eta
  vv <- h$split == "valid"
  b <- bootstrap_ll_diff(h$y[vv], plogis(ed[vv]), plogis(et[vv]), h$game_pk[vv])
  cat(sprintf("\n%s best: time %.4f (ll %.6f), dist %.2f ft (ll %.6f)\n",
              stage, bt$value, bt$ll, bd$value, bd$ll))
  cat(sprintf("best dist vs best time (neg = distance better): %.6f [%.6f, %.6f]\n",
              b[[1]], b[[2]], b[[3]]))
}

grid_out <- rbindlist(all_rows); sp_out <- rbindlist(all_sp)
fwrite(grid_out, paste0("output/tables/decision_grid", sfx, ".csv"))
fwrite(sp_out, paste0("output/tables/decision_grid_speed", sfx, ".csv"))

png(paste0("output/figures/decision_grid", sfx, ".png"), width = 1700, height = 1400, res = 140)
par(mfrow = c(2, 2), mar = c(4.5, 5, 3, 1))
for (stg in c("swing", "whiff")) for (kd in c("time", "dist")) {
  gg <- grid_out[stage == stg & kind == kd][order(value)]
  plot(gg$value, gg$ll, type = "b", pch = 19,
       xlab = if (kd == "time") "seconds before the plate" else "feet in front of the plate",
       ylab = "validation log loss", main = paste(stg, "/", kd))
  abline(v = gg[which.min(ll), value], col = "#B2182B", lty = 2)
}
dev.off()
cat("Done.\n")
