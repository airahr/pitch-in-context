# 08l_vector_memory_plots.R
# Figures for 08l (vector memory): draw the fitted te(dx, dz) vector surfaces
# from the cached M1 fits, as probability change (%p) at a sample-average
# pitch, cells of 2x2 inches masked below 200 pitches (project convention).
# Axes: dx = inches, positive = inside (toward the batter, stand-mirrored);
# dz = inches, positive = above the remembered pitch.
# Question on the plot: is the whiff surface vertically asymmetric (bat is
# thin vertically), and do chase memories act in decision-point coordinates
# while in-zone-swing memories act in plate coordinates (the chi^2 story)?
# Pure plotting from models/vecmem/ caches; ~5 minutes, no fitting.
# Output: output/figures/vector_memory_surfaces.png
#         output/tables/vector_memory_surfaces.csv

library(data.table)
library(mgcv)

stopifnot(file.exists("models/vecmem/fit_whiff_M1.rds"))

CELL <- 2  # inches

# Contribution surface of one te(dx, dz, by = has) smooth, as %p change.
vec_grid <- function(fit, dat, xv, zv, hv, p0) {
  lab <- sprintf("te(%s,%s):%s", xv, zv, hv)
  i <- which(vapply(fit$smooth, function(s) s$label, "") == lab)
  stopifnot(length(i) == 1)
  sm <- fit$smooth[[i]]
  use <- dat[[hv]] == 1
  xr <- range(dat[[xv]][use]); zr <- range(dat[[zv]][use])
  gx <- seq(floor(xr[1] / CELL) * CELL + CELL / 2, xr[2], by = CELL)
  gz <- seq(floor(zr[1] / CELL) * CELL + CELL / 2, zr[2], by = CELL)
  g <- CJ(dx = gx, dz = gz)
  nd <- data.frame(g$dx, g$dz, 1)
  names(nd) <- c(xv, zv, hv)
  X <- PredictMat(sm, nd)
  eff <- as.numeric(X %*% coef(fit)[sm$first.para:sm$last.para])
  g[, dp := 100 * (plogis(qlogis(p0) + eff) - p0)]
  cnt <- dat[use == TRUE & get(hv) == 1,
             .(n = .N), by = .(dx = round((get(xv) - CELL / 2) / CELL) * CELL + CELL / 2,
                               dz = round((get(zv) - CELL / 2) / CELL) * CELL + CELL / 2)]
  g[cnt, on = c("dx", "dz"), n := i.n]
  g[is.na(n), n := 0L]
  g
}

plot_vec <- function(g, main, lim = 6) {
  gm <- copy(g)[n < 200, dp := NA]
  keep_x <- gm[!is.na(dp), range(dx)]; keep_z <- gm[!is.na(dp), range(dz)]
  xs <- sort(unique(gm$dx)); zs <- sort(unique(gm$dz))
  z <- matrix(gm[order(dx, dz), dp], nrow = length(xs), byrow = TRUE)
  pal <- colorRampPalette(c("#2166AC", "#F7F7F7", "#B2182B"))(41)
  image(xs, zs, pmax(pmin(z, lim), -lim), zlim = c(-lim, lim), col = pal, main = main,
        xlim = keep_x + c(-1, 1), ylim = keep_z + c(-1, 1),
        xlab = "dx vs memory (in, + = inside)", ylab = "dz vs memory (in, + = up)")
  if (any(!is.na(z))) contour(xs, zs, z, add = TRUE, levels = seq(-10, 10, 1), labcex = 0.7)
  abline(h = 0, v = 0, lty = 3)
}

panels <- list(
  list(stage = "whiff", fit = "models/vecmem/fit_whiff_M1.rds", tab = "models/vecmem/tab_whiff.rds",
       surf = list(c("nn_dxp_swung", "nn_dzp_swung", "has_nn_swung", "whiff | swung memory, at plate"),
                   c("nn_dxd_swung", "nn_dzd_swung", "has_nn_swung", "whiff | swung memory, at decision pt"))),
  list(stage = "swing", fit = "models/vecmem/fit_swing_M1.rds", tab = "models/vecmem/tab_swing.rds",
       surf = list(c("nn_dxp_swungz", "nn_dzp_swungz", "has_nn_swungz", "swing | in-zone-swing memory, at plate"),
                   c("nn_dxd_swungz", "nn_dzd_swungz", "has_nn_swungz", "swing | in-zone-swing memory, at decision pt"),
                   c("nn_dxp_swungc", "nn_dzp_swungc", "has_nn_swungc", "swing | chase memory, at plate"),
                   c("nn_dxd_swungc", "nn_dzd_swungc", "has_nn_swungc", "swing | chase memory, at decision pt"))))

grids <- list(); titles <- c()
for (p in panels) {
  fit <- readRDS(p$fit)
  dat <- readRDS(p$tab)[split != "test"]
  p0 <- mean(dat$y)
  for (s in p$surf) {
    cat("grid:", s[4], "\n")
    g <- vec_grid(fit, dat, s[1], s[2], s[3], p0)
    g[, `:=`(stage = p$stage, surface = sub(".*\\| ", "", s[4]))]
    grids[[s[4]]] <- g
    titles <- c(titles, s[4])
  }
  rm(fit, dat); invisible(gc())
}

dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/vector_memory_surfaces.png", width = 600 * 2, height = 560 * 3, res = 150)
par(mfrow = c(3, 2), mar = c(4.5, 4.5, 3, 1))
for (i in seq_along(grids)) plot_vec(grids[[i]], titles[i])
dev.off()

fwrite(rbindlist(grids), "output/tables/vector_memory_surfaces.csv")

for (i in seq_along(grids)) {
  g <- grids[[i]][n >= 200]
  cat(sprintf("%-45s up(dz>4): %+.2f  down(dz<-4): %+.2f  in(dx>4): %+.2f  out(dx<-4): %+.2f\n",
      titles[i], g[dz > 4, weighted.mean(dp, n)], g[dz < -4, weighted.mean(dp, n)],
      g[dx > 4, weighted.mean(dp, n)], g[dx < -4, weighted.mean(dp, n)]))
}
cat("Done.\n")
