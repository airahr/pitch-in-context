# 08o_bpt_seq_dist.R
# Downstream rebuild after the baseline switch (08n):
#   Part 1  batter x pitch-type RE layer (08e spec) on the new baselines
#           -> eta_G2 for every 2023+2024 pitch, saved per stage as
#           data/processed/{stage}_baseline_dist_bpt_eta.rds
#   Part 2  champion sequence spec (08l M1: 4-class memory + vector
#           surfaces for swing, OUT3 + swung vectors for whiff) refit on
#           eta_G2; 2024 gains (M0 vs base, M1 vs M0, M1 vs base) so the
#           headline sequence-effect numbers move onto the new baseline.
#           Feature tables are reused from models/vecmem/ (features do not
#           depend on the baseline; only the offset column is replaced).
#   Part 3  figures under the new champion spec: per-smooth contribution
#           surfaces (distance and vector), %p at a sample-average pitch,
#           masked < 200/cell -> final_surfaces_v2_{swing,whiff}.png and
#           vector_memory_surfaces_v2.png + grid CSVs.
# Note on reading the panels: the level of each by=has surface is shared
# between the distance and vector smooths of the same memory class, so
# within-panel SHAPE is meaningful, absolute level is not.
# Runtime: ~1.5h (bpt) + ~1h (4 seq fits) + minutes (figures).
# Caches: models/distbase/. Reruns skip finished parts.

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
KEY   <- c("game_pk", "at_bat_number", "pitch_number")
BASE  <- c(swing = paste0("data/processed/swing_baseline_dist_eta", sfx, ".rds"),
           whiff = paste0("data/processed/whiff_baseline_refit_eta", sfx, ".rds"))
# Swing: the distance-projection baseline LOST on 2024 (+0.000163
# [+0.000036, +0.000310] vs the time baseline, 08n), so it is NOT adopted;
# the existing bpt eta_G stays the swing baseline and Part 1 skips (file
# exists). Whiff keeps its rebuild: the y redefinition (foul_tip) requires
# it regardless of the projection question.
NEWG  <- c(swing = "data/processed/swing_baseline_bpt_eta.rds",
           whiff = paste0("data/processed/whiff_baseline_dist_bpt_eta", sfx, ".rds"))
TAB   <- c(swing = "models/vecmem/tab_swing.rds",
           whiff = "models/vecmem/tab_whiff.rds")
dir.create("models/distbase", showWarnings = FALSE, recursive = TRUE)

## ---- Part 1: batter x pitch-type layer -> eta_G2 ---------------------------

for (stage in names(BASE)) {
  if (file.exists(NEWG[[stage]])) { cat("Part 1", stage, ": cached\n"); next }
  cat("\n==== Part 1, stage:", stage, "====\n")
  d <- readRDS("data/processed/pitches.rds")
  m <- prepare_swing_data(d, stage = stage)
  rm(d); invisible(gc())
  base <- readRDS(BASE[[stage]])
  t <- merge(base, m[, c(KEY, "batter", "pitch_type"), with = FALSE], by = KEY)
  stopifnot(nrow(t) == nrow(base))
  rm(m); invisible(gc())
  setnames(t, "eta_B", "eta")
  t[, batter_f := factor(batter)]
  t[, batter_pt := factor(paste(batter, pitch_type, sep = "_"))]
  t[, pitch_type := factor(pitch_type)]

  tr <- droplevels(t[split != "test"])
  cat("fitting batter_pt RE on", nrow(tr), "rows\n")
  fit <- bam(y ~ pitch_type + s(batter_f, bs = "re") + s(batter_pt, bs = "re") + offset(eta),
             family = binomial, data = tr, discrete = TRUE, nthreads = 2)
  print(round(summary(fit)$s.table, 2))
  eta_G <- predict_with_unseen(fit, tr, t, re_vars = c("batter_f", "batter_pt"), type = "link")

  te_ <- t[split == "test"]
  b <- bootstrap_ll_diff(te_$y, plogis(eta_G[t$split == "test"]), plogis(te_$eta), te_$game_pk)
  cat(sprintf("2024: eta_G2 vs new base (neg = RE layer helps): %.6f [%.6f, %.6f]\n",
              b[[1]], b[[2]], b[[3]]))

  out <- t[, c(KEY, "split", "y"), with = FALSE]
  out[, `:=`(eta_B = t$eta, eta_G = eta_G)]
  saveRDS(out, NEWG[[stage]])
  rm(t, tr, te_, fit, base, out); invisible(gc())
}

## ---- Part 2: champion sequence spec on eta_G2 ------------------------------

VEC4 <- c("nn_dxp_swung", "nn_dzp_swung", "nn_dxd_swung", "nn_dzd_swung")
split_cols <- function(cols, s2) sub("swung", paste0("swung", s2), cols)
vec_terms <- function(classes) {
  unlist(lapply(classes, function(o) c(
    sprintf("te(nn_dxp_%s, nn_dzp_%s, by = has_nn_%s, k = c(6, 6))", o, o, o),
    sprintf("te(nn_dxd_%s, nn_dzd_%s, by = has_nn_%s, k = c(6, 6))", o, o, o))))
}
swung_split_terms <- function(pre) paste0(
  "te(", pre, "_tun_swung", c("z", "c"), ", ", pre, "_sep_swung", c("z", "c"),
  ", by = has_", pre, "_swung", c("z", "c"), ", k = c(6, 6))", collapse = " + ")

f_whiff0 <- seq_formula()
f_whiff1 <- update(f_whiff0,
  as.formula(paste("~ . +", paste(vec_terms("swung"), collapse = " + "))))
f_swing0 <- as.formula(paste("y ~ 1 + offset(eta) +",
  paste(c(SEQ_TERMS$core, SEQ_TERMS$lag1,
          mem_terms("nn", c("ball", "cstr")), swung_split_terms("nn"),
          SEQ_TERMS$tf,
          mem_terms("pnn", c("ball", "cstr")), swung_split_terms("pnn")),
        collapse = " + ")))
f_swing1 <- update(f_swing0,
  as.formula(paste("~ . +",
    paste(vec_terms(c("swungz", "swungc")), collapse = " + "))))
FORMS <- list(swing = list(M0 = f_swing0, M1 = f_swing1),
              whiff = list(M0 = f_whiff0, M1 = f_whiff1))

all_gains <- list(); all_terms <- list(); fits_keep <- list(); tabs_keep <- list()

for (stage in names(BASE)) {
  cat("\n==== Part 2, stage:", stage, "====\n")
  tb <- readRDS(TAB[[stage]])
  ng <- readRDS(NEWG[[stage]])
  tb[, eta := NULL]
  # take y from the NEW eta file too: the cached tab's y came from the OLD
  # base_file spine (build_sequence_table), which for whiff predates the
  # foul_tip -> whiff reclassification. Training on stale y against a
  # new-y-calibrated offset inflated the whiff seq gain to -0.00355 (artifact,
  # found 2026-12-19: foul-tip rows had y = 0 in the tab).
  cat("y rate before merge:", round(mean(tb$y), 4), "")
  tb[ng, on = KEY, `:=`(eta = i.eta_G, y = i.y)]
  cat("after:", round(mean(tb$y), 4), "\n")
  drop <- sum(is.na(tb$eta))
  cat("rows without new eta (dropped):", drop, "of", nrow(tb), "\n")
  if (!SMOKE) stopifnot(drop / nrow(tb) < 0.05)
  tb <- tb[!is.na(eta)]
  if (SMOKE) { set.seed(1); tb <- tb[game_pk %in% sample(unique(game_pk), min(400, uniqueN(game_pk)))] }

  tr <- tb[split != "test"]; te_ <- tb[split == "test"]
  fits <- list()
  for (which in c("M0", "M1")) {
    cache <- paste0("models/distbase/seq_", stage, "_", which, sfx, ".rds")
    if (file.exists(cache)) { fits[[which]] <- readRDS(cache); cat("seq", which, ": cached\n"); next }
    cat("fitting", stage, which, "on", nrow(tr), "rows\n")
    fits[[which]] <- fit_offset(FORMS[[stage]][[which]], tr)
    saveRDS(fits[[which]], cache)
  }
  p0 <- as.numeric(predict(fits$M0, te_, type = "response"))
  p1 <- as.numeric(predict(fits$M1, te_, type = "response"))
  pb <- plogis(te_$eta)
  row <- function(what, b) data.table(stage = stage, what = what,
                                      diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]])
  g <- rbind(row("seq M0 vs new baseline", bootstrap_ll_diff(te_$y, p0, pb, te_$game_pk)),
             row("M1 vs M0 (vectors)",     bootstrap_ll_diff(te_$y, p1, p0, te_$game_pk)),
             row("seq M1 vs new baseline", bootstrap_ll_diff(te_$y, p1, pb, te_$game_pk)))
  print(g); all_gains[[stage]] <- g

  s <- summary(fits$M1)$s.table
  all_terms[[stage]] <- data.table(stage = stage, term = rownames(s),
                                   edf = round(s[, "edf"], 1), chi = round(s[, "Chi.sq"], 1))
  fits_keep[[stage]] <- fits$M1
  tabs_keep[[stage]] <- tr
  rm(tb, te_, fits); invisible(gc())
}

fwrite(rbindlist(all_gains), paste0("output/tables/distbase_gains", sfx, ".csv"))
fwrite(rbindlist(all_terms), paste0("output/tables/distbase_terms", sfx, ".csv"))

## ---- Part 3: figures under the new champion spec ---------------------------

te_grid <- function(fit, dat, xv, zv, bv, p0, cx, cz, exclude_max = TRUE) {
  lab <- sprintf("te(%s,%s):%s", xv, zv, bv)
  i <- which(vapply(fit$smooth, function(s) s$label, "") == lab)
  if (length(i) != 1) return(NULL)
  sm <- fit$smooth[[i]]
  use <- dat[[bv]] == 1
  xd <- dat[[xv]][use]; zd <- dat[[zv]][use]
  if (exclude_max) { keep <- xd < max(dat[[xv]]) & zd < max(dat[[zv]]); xd <- xd[keep]; zd <- zd[keep] }
  gx <- seq(floor(min(xd) / cx) * cx + cx / 2, max(xd), by = cx)
  gz <- seq(floor(min(zd) / cz) * cz + cz / 2, max(zd), by = cz)
  g <- CJ(gx = gx, gz = gz)
  nd <- data.frame(g$gx, g$gz, 1); names(nd) <- c(xv, zv, bv)
  X <- PredictMat(sm, nd)
  eff <- as.numeric(X %*% coef(fit)[sm$first.para:sm$last.para])
  g[, dp := 100 * (plogis(qlogis(p0) + eff) - p0)]
  cnt <- data.table(gx = (floor(xd / cx)) * cx + cx / 2,
                    gz = (floor(zd / cz)) * cz + cz / 2)[, .(n = .N), by = .(gx, gz)]
  g[cnt, on = c("gx", "gz"), n := i.n]
  g[is.na(n), n := 0L]
  g
}

plot_tegrid <- function(g, main, xlab, ylab, lim = 10) {
  gm <- copy(g)[n < 200, dp := NA]
  if (!any(!is.na(gm$dp))) { plot.new(); title(main); return(invisible()) }
  kx <- gm[!is.na(dp), range(gx)]; kz <- gm[!is.na(dp), range(gz)]
  xs <- sort(unique(gm$gx)); zs <- sort(unique(gm$gz))
  z <- matrix(gm[order(gx, gz), dp], nrow = length(xs), byrow = TRUE)
  pal <- colorRampPalette(c("#2166AC", "#F7F7F7", "#B2182B"))(41)
  image(xs, zs, pmax(pmin(z, lim), -lim), zlim = c(-lim, lim), col = pal, main = main,
        xlim = kx + c(-1, 1), ylim = kz + c(-1, 1), xlab = xlab, ylab = ylab)
  contour(xs, zs, z, add = TRUE, levels = seq(-10, 10, 2), labcex = 0.7)
}

XL <- "Distance at decision point (in)"; YL <- "Distance at plate (in)"
for (stage in names(fits_keep)) {
  fit <- fits_keep[[stage]]; dat <- tabs_keep[[stage]]; pm <- mean(dat$y)
  mem_classes <- if (stage == "swing") c("swungz", "swungc", "ball", "cstr") else OUT3
  panels <- list()
  for (o in PREV_OUTS)
    panels[[paste0("prev_", o)]] <- list(x = "tunnel_in", y = "platesep_in", b = paste0("prev_", o),
                                         t = paste(stage, "| previous:", o), xl = XL, yl = YL)
  for (pre in c("nn", "pnn")) for (o in mem_classes)
    panels[[paste0(pre, "_", o)]] <- list(x = paste0(pre, "_tun_", o), y = paste0(pre, "_sep_", o),
                                          b = paste0("has_", pre, "_", o),
                                          t = paste0(stage, " | closest ", o, if (pre == "pnn") " (earlier PA)" else ""),
                                          xl = XL, yl = YL)
  grids <- list()
  for (nm in names(panels)) {
    p <- panels[[nm]]
    g <- te_grid(fit, dat, p$x, p$y, p$b, pm, 1, 2)
    if (is.null(g)) next
    g[, surface := nm]; grids[[nm]] <- g
  }
  ncol_ <- 4
  png(paste0("output/figures/final_surfaces_v2_", stage, sfx, ".png"),
      width = 600 * ncol_, height = 560 * ceiling(length(grids) / ncol_), res = 150)
  par(mfrow = c(ceiling(length(grids) / ncol_), ncol_), mar = c(4.5, 4.5, 3, 1))
  for (nm in names(grids)) plot_tegrid(grids[[nm]], panels[[nm]]$t, panels[[nm]]$xl, panels[[nm]]$yl)
  dev.off()
  fwrite(rbindlist(grids), paste0("output/tables/final_surfaces_v2_", stage, sfx, ".csv"))

  vec_classes <- if (stage == "swing") c("swungz", "swungc") else "swung"
  vgrids <- list(); vt <- c()
  for (o in vec_classes) for (pt in c("p", "d")) {
    g <- te_grid(fit, dat, paste0("nn_dx", pt, "_", o), paste0("nn_dz", pt, "_", o),
                 paste0("has_nn_", o), pm, 2, 2, exclude_max = FALSE)
    if (is.null(g)) next
    g[, surface := paste0(o, "_", pt)]
    vgrids[[paste0(o, "_", pt)]] <- g
    vt <- c(vt, paste0(stage, " | ", o, " memory, at ", if (pt == "p") "plate" else "decision pt"))
  }
  png(paste0("output/figures/vector_surfaces_v2_", stage, sfx, ".png"),
      width = 600 * 2, height = 560 * ceiling(length(vgrids) / 2), res = 150)
  par(mfrow = c(ceiling(length(vgrids) / 2), 2), mar = c(4.5, 4.5, 3, 1))
  for (i in seq_along(vgrids))
    plot_tegrid(vgrids[[i]], vt[i], "dx vs memory (in, + = inside)", "dz vs memory (in, + = up)", lim = 6)
  dev.off()
  fwrite(rbindlist(vgrids), paste0("output/tables/vector_surfaces_v2_", stage, sfx, ".csv"))
}
cat("Done.\n")
