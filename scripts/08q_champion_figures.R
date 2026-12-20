# 08q_champion_figures.R
# Redraw every sequence figure from the adopted champion fits (08j):
#   swing = models/champion/fit_swing_dist.rds on tab_swing_dist (28.75 ft
#   stack, platoon-split vectors, T3c chase-location layer),
#   whiff = models/champion/fit_whiff.rds on tab_whiff (new y).
# Replaces the GUIDE-linked figures in place (same filenames):
#   final_surfaces_v2_{swing,whiff}.png  - distance memory surfaces
#   vector_surfaces_v2_swing.png         - now PLATOON-SPLIT (sh/oh) + dd
#   vector_surfaces_v2_whiff.png         - pooled + dd
# New: t3c_location_swing.png - chase-memory location main surface + the six
# location x response ti() modulations.
# All grids also saved as CSV (redraw-from-table convention, 07a).
# Per-smooth contribution surfaces, %p at a sample-average pitch, cells with
# fewer than 200 pitches masked. Within-panel SHAPE is meaningful; the level
# is shared across the smooths of one memory class.
# Runtime: minutes (prediction on grids only).

library(data.table)
library(mgcv)
source("R/sequence_features.R")
source("R/sequence_models.R")

te_grid <- function(fit, dat, xv, zv, bv, p0, cx, cz, exclude_max = TRUE) {
  lab1 <- sprintf("te(%s,%s):%s", xv, zv, bv)
  lab2 <- sprintf("ti(%s,%s):%s", xv, zv, bv)
  i <- which(vapply(fit$smooth, function(s) s$label, "") %in% c(lab1, lab2))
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

# demean: by=has vector/location smooths share their level with the distance
# smooth of the same memory class, so only SHAPE is identified; those panels
# are centered on the n-weighted mean of the shown cells.
plot_tegrid <- function(g, main, xlab, ylab, lim = 10, demean = FALSE) {
  gm <- copy(g)[n < 200, dp := NA]
  if (demean && any(!is.na(gm$dp)))
    gm[, dp := dp - weighted.mean(dp, n * !is.na(dp), na.rm = TRUE)]
  if (!any(!is.na(gm$dp))) { plot.new(); title(main); return(invisible()) }
  kx <- gm[!is.na(dp), range(gx)]; kz <- gm[!is.na(dp), range(gz)]
  xs <- sort(unique(gm$gx)); zs <- sort(unique(gm$gz))
  z <- matrix(gm[order(gx, gz), dp], nrow = length(xs), byrow = TRUE)
  pal <- colorRampPalette(c("#2166AC", "#F7F7F7", "#B2182B"))(41)
  dx <- diff(xs[1:2]) / 2; dz <- diff(zs[1:2]) / 2
  image(xs, zs, pmax(pmin(z, lim), -lim), zlim = c(-lim, lim), col = pal, main = main,
        xlim = kx + c(-dx, dx) * 2, ylim = kz + c(-dz, dz) * 2, xlab = xlab, ylab = ylab)
  contour(xs, zs, z, add = TRUE, levels = seq(-lim, lim, by = 2), labcex = 0.8, lwd = 0.8)
}

XL <- "Distance at decision point (in)"; YL <- "Distance at plate (in)"

STAGES <- list(
  swing = list(fit = "models/champion/fit_swing_dist.rds",
               tab = "models/champion/tab_swing_dist.rds",
               mem = c("swungz", "swungc", "ball", "cstr")),
  whiff = list(fit = "models/champion/fit_whiff.rds",
               tab = "models/champion/tab_whiff.rds",
               mem = OUT3))

for (stage in names(STAGES)) {
  sp <- STAGES[[stage]]
  cat("\n====", stage, "====\n")
  fit <- readRDS(sp$fit)
  dat <- readRDS(sp$tab)
  pm <- mean(dat$y)

  ## distance surfaces -------------------------------------------------------
  panels <- list()
  for (o in PREV_OUTS)
    panels[[paste0("prev_", o)]] <- list(x = "tunnel_in", y = "platesep_in", b = paste0("prev_", o),
                                         t = paste(stage, "| previous:", o))
  for (pre in c("nn", "pnn")) for (o in sp$mem)
    panels[[paste0(pre, "_", o)]] <- list(x = paste0(pre, "_tun_", o), y = paste0(pre, "_sep_", o),
                                          b = paste0("has_", pre, "_", o),
                                          t = paste0(stage, " | closest ", o,
                                                     if (pre == "pnn") " (earlier PA)" else ""))
  grids <- list()
  for (nm in names(panels)) {
    p <- panels[[nm]]
    g <- te_grid(fit, dat, p$x, p$y, p$b, pm, 1, 2)
    if (is.null(g)) { cat("  missing smooth:", nm, "\n"); next }
    g[, surface := nm]; grids[[nm]] <- g
  }
  ncol_ <- 4
  png(paste0("output/figures/final_surfaces_v2_", stage, ".png"),
      width = 600 * ncol_, height = 560 * ceiling(length(grids) / ncol_), res = 150)
  par(mfrow = c(ceiling(length(grids) / ncol_), ncol_), mar = c(4.5, 4.5, 3, 1))
  for (nm in names(grids)) plot_tegrid(grids[[nm]], panels[[nm]]$t, XL, YL)
  dev.off()
  fwrite(rbindlist(grids), paste0("output/tables/final_surfaces_v2_", stage, ".csv"))
  cat("  distance panels:", length(grids), "\n")

  ## vector surfaces ---------------------------------------------------------
  VXL <- "dx vs memory (in, + = inside)"; VZL <- "dz vs memory (in, + = up)"
  vp <- list()
  if (stage == "swing") {
    for (o in c("swungz", "swungc")) for (h in c("sh", "oh")) {
      hl <- if (h == "sh") "same hand" else "opp hand"
      for (pt in c("p", "d"))
        vp[[paste(o, pt, h, sep = "_")]] <- list(
          x = paste0("nn_dx", pt, "_", o), y = paste0("nn_dz", pt, "_", o),
          b = paste0("has_nn_", o, "_", h),
          t = paste0("swing | ", o, ", at ", if (pt == "p") "plate" else "decision pt", ", ", hl))
      vp[[paste(o, "dd", h, sep = "_")]] <- list(
        x = paste0("nn_ddx_", o), y = paste0("nn_ddz_", o), b = paste0("has_nn_", o, "_", h),
        t = paste0("swing | ", o, ", unexpected break, ", hl))
    }
    vcols <- 3
  } else {
    for (pt in c("p", "d"))
      vp[[paste0("swung_", pt)]] <- list(
        x = paste0("nn_dx", pt, "_swung"), y = paste0("nn_dz", pt, "_swung"), b = "has_nn_swung",
        t = paste0("whiff | swung memory, at ", if (pt == "p") "plate" else "decision pt"))
    vp$swung_dd <- list(x = "nn_ddx_swung", y = "nn_ddz_swung", b = "has_nn_swung",
                        t = "whiff | swung memory, unexpected break")
    vcols <- 3
  }
  vgrids <- list()
  for (nm in names(vp)) {
    p <- vp[[nm]]
    g <- te_grid(fit, dat, p$x, p$y, p$b, pm, 2, 2, exclude_max = FALSE)
    if (is.null(g)) { cat("  missing vector smooth:", nm, "\n"); next }
    g[, surface := nm]; vgrids[[nm]] <- g
  }
  png(paste0("output/figures/vector_surfaces_v2_", stage, ".png"),
      width = 600 * vcols, height = 560 * ceiling(length(vgrids) / vcols), res = 150)
  par(mfrow = c(ceiling(length(vgrids) / vcols), vcols), mar = c(4.5, 4.5, 3, 1))
  for (nm in names(vgrids)) plot_tegrid(vgrids[[nm]], vp[[nm]]$t, VXL, VZL, lim = 6, demean = TRUE)
  dev.off()
  fwrite(rbindlist(vgrids), paste0("output/tables/vector_surfaces_v2_", stage, ".csv"))
  cat("  vector panels:", length(vgrids), "\n")

  ## T3c: chase-memory location layer (swing only) ---------------------------
  if (stage == "swing") {
    MXL <- "memory x (in, + = inside)"; MZL <- "memory height (zone-normalized)"
    tp <- list(
      main    = list(x = "nn_mxi_swungc", y = "nn_mzn_swungc", cx = 2,   cz = 0.2,
                     t = "chase memory location (main)",        xl = MXL, yl = MZL),
      mzn_dzp = list(x = "nn_mzn_swungc", y = "nn_dzp_swungc", cx = 0.2, cz = 2,
                     t = "memory height x dz at plate",          xl = MZL, yl = "dz at plate (in)"),
      mzn_dzd = list(x = "nn_mzn_swungc", y = "nn_dzd_swungc", cx = 0.2, cz = 2,
                     t = "memory height x dz at decision pt",    xl = MZL, yl = "dz at decision (in)"),
      mzn_ddz = list(x = "nn_mzn_swungc", y = "nn_ddz_swungc", cx = 0.2, cz = 2,
                     t = "memory height x unexpected break (z)", xl = MZL, yl = "ddz (in)"),
      mxi_dxp = list(x = "nn_mxi_swungc", y = "nn_dxp_swungc", cx = 2,   cz = 2,
                     t = "memory x  x dx at plate",              xl = MXL, yl = "dx at plate (in)"),
      mxi_dxd = list(x = "nn_mxi_swungc", y = "nn_dxd_swungc", cx = 2,   cz = 2,
                     t = "memory x  x dx at decision pt",        xl = MXL, yl = "dx at decision (in)"),
      mxi_ddx = list(x = "nn_mxi_swungc", y = "nn_ddx_swungc", cx = 2,   cz = 2,
                     t = "memory x  x unexpected break (x)",     xl = MXL, yl = "ddx (in)"))
    tgrids <- list()
    for (nm in names(tp)) {
      p <- tp[[nm]]
      g <- te_grid(fit, dat, p$x, p$y, "has_nn_swungc", pm, p$cx, p$cz, exclude_max = FALSE)
      if (is.null(g)) { cat("  missing t3c smooth:", nm, "\n"); next }
      g[, surface := nm]; tgrids[[nm]] <- g
    }
    png("output/figures/t3c_location_swing.png",
        width = 600 * 4, height = 560 * ceiling(length(tgrids) / 4), res = 150)
    par(mfrow = c(ceiling(length(tgrids) / 4), 4), mar = c(4.5, 4.5, 3, 1))
    for (nm in names(tgrids)) plot_tegrid(tgrids[[nm]], tp[[nm]]$t, tp[[nm]]$xl, tp[[nm]]$yl, lim = 6, demean = TRUE)
    dev.off()
    fwrite(rbindlist(tgrids), "output/tables/t3c_location_swing.csv")
    cat("  t3c panels:", length(tgrids), "\n")
  }
  rm(fit, dat); invisible(gc())
}
cat("Done.\n")
