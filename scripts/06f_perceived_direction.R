# 06f_perceived_direction.R
# Direction relative to the zone at the decision point as well as at the plate.
#   dcen  (plate)    = rc(current) - rc(remembered), rc = distance from the plate
#                      location to the zone centre (06c)
#   dproj (decision) = the same with the PROJECTED location at the decision
#                      point (where each pitch looked headed, tau s before the
#                      plate, gravity only): did the current pitch look like it
#                      was coming further into the zone than the remembered one?
# Negative = toward the zone centre. Both are differences of distances to the
# centre, so two pitches equally far from the centre on opposite sides get 0;
# this is why the unsigned decision-point distance (similarity) stays in the
# reference model.
# Models per stage (2023 fit / 2024 evaluation, offset on the stage baseline):
#   A  te(decision distance, plate distance)        (similarity, as before)
#   B  te(decision distance, dcen)                  (06c)
#   Q  te(decision distance, dproj)                 similarity x perceived direction
#   P  te(dproj, dcen)                              perceived x actual direction
# Surfaces of P show e.g. "looked like coming in, went out" directly.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

tau <- readRDS("models/swing_v3_spec.rds")$best_tau
DC <- c("dcen_prev", paste0("nn_dc_", OUT3), paste0("pnn_dc_", OUT3))
DP <- sub("dc", "dp", sub("dcen", "dproj", DC))          # dproj_prev, nn_dp_*, pnn_dp_*

# Runs the memory features a second time with rc = distance of the projected
# location to the zone centre, keeps those directions as dproj / *_dp, and
# restores the plate-based ones.
prep <- function(d) {
  add_prev_relation(d, tau)
  add_projected_location(d, tau)
  keep <- d[, ..DC]
  d[, rc := 12 * sqrt(proj_x^2 + (proj_z - (sz_top + sz_bot) / 2)^2)]
  add_prev_relation(d, tau); add_nearest_memory(d, tau); add_prev_pa_memory(d, tau)
  for (i in seq_along(DC)) set(d, j = DP[i], value = d[[DC[i]]])
  for (v in DC) set(d, j = v, value = keep[[v]])
  d[, rc := 12 * sqrt(plate_x^2 + (plate_z - (sz_top + sz_bot) / 2)^2)]
  invisible(d)
}

MEMS <- c(setNames(lapply(PREV_OUTS, function(o) list(ind = paste0("prev_", o), x = "tunnel_in", y = "platesep_in",
                                                      dc = "dcen_prev", dp = "dproj_prev")), paste0("prev_", PREV_OUTS)),
          setNames(lapply(OUT3, function(o) list(ind = paste0("has_nn_", o), x = paste0("nn_tun_", o),
                                                 y = paste0("nn_sep_", o), dc = paste0("nn_dc_", o), dp = paste0("nn_dp_", o))),
                   paste0("nn_", OUT3)),
          setNames(lapply(OUT3, function(o) list(ind = paste0("has_pnn_", o), x = paste0("pnn_tun_", o),
                                                 y = paste0("pnn_sep_", o), dc = paste0("pnn_dc_", o), dp = paste0("pnn_dp_", o))),
                   paste0("pnn_", OUT3)))
te_term <- function(x, y, by) sprintf("te(%s, %s, by = %s, k = c(6, 6))", x, y, by)
core <- paste(SEQ_TERMS$core, "times_faced", sep = " + ")
mk <- function(xf, yf) as.formula(paste("y ~ 1 + offset(eta) +", core, "+",
                                        paste(sapply(MEMS, function(m) te_term(m[[xf]], m[[yf]], m$ind)), collapse = " + ")))
forms <- list(A = mk("x", "y"), B = mk("x", "dc"), Q = mk("x", "dp"), P = mk("dp", "dc"))

clamp_signed <- function(t) {
  for (m in MEMS) for (v in c(m$dc, m$dp)) {
    b <- quantile(t[split != "test" & get(m$ind) == 1, get(v)], c(.005, .995))
    set(t, j = v, value = pmin(pmax(t[[v]], b[1]), b[2]))
  }
  invisible(t)
}
# Surface of P (both axes signed) for one memory.
p_grid <- function(fit, data, p0, m, all_inds, min_n = 200) {
  grid <- CJ(x = seq(-20, 20, by = 1), y = seq(-30, 30, by = 2))
  nd <- data[rep(1, nrow(grid))]
  nd[, (m$dp) := grid$x]; nd[, (m$dc) := grid$y]
  for (v in all_inds) set(nd, j = v, value = as.numeric(v == m$ind))
  nd[, eta := qlogis(p0)]
  tm  <- predict(fit, newdata = nd, type = "terms")
  col <- grep(paste0("te\\(", m$dp, ",", m$dc, "\\):", m$ind, "$"), colnames(tm))
  out <- data.table(x = grid$x, y = grid$y, dp = 100 * (plogis(qlogis(p0) + tm[, col]) - p0))
  sub <- data[get(m$ind) == 1]
  sub <- sub[get(m$dp) < max(get(m$dp)) & get(m$dp) > min(get(m$dp)) & get(m$dc) < max(get(m$dc)) & get(m$dc) > min(get(m$dc))]
  cnt <- sub[, .N, by = .(x = round(get(m$dp)), y = 2 * round(get(m$dc) / 2))]
  out[cnt, on = .(x, y), n := i.N]
  out[is.na(n) | n < min_n, dp := NA]
  out
}
plot_p <- function(g, main, lim, L) {
  pal <- colorRampPalette(c("#2166AC", "#F7F7F7", "#B2182B"))(41)
  g <- copy(g); xs <- sort(unique(g$x)); ys <- sort(unique(g$y)); setorder(g, x, y)
  z <- matrix(g$dp, nrow = length(xs), byrow = TRUE)
  image(xs, ys, pmax(pmin(z, lim), -lim), zlim = c(-lim, lim), col = pal, main = main, xlim = L$x, ylim = L$y,
        xlab = "At decision point: toward centre (-) / away (+), in",
        ylab = "At plate: toward centre (-) / away (+), in")
  abline(h = 0, v = 0, lty = 3, col = "grey40")
  if (any(!is.na(z))) contour(xs, ys, z, add = TRUE, levels = seq(-10, 10, 2), labcex = 0.7)
}

stages <- list(swing = list(file = "data/processed/swing_baseline_v3_eta.rds", eta = "eta_F"),
               whiff = list(file = "data/processed/whiff_baseline_eta.rds",    eta = "eta_F"),
               take  = list(file = "data/processed/take_baseline_ump_eta.rds", eta = "eta_best"))
SHOW <- c("nn_swung", "nn_ball", "nn_cstr", "pnn_swung", "prev_ball", "prev_called_strike")
LAB  <- c(SURF_LABEL, prev_ball = "previous pitch: ball", prev_called_strike = "previous pitch: called strike")
all_ind <- unlist(lapply(MEMS, `[[`, "ind"))
res <- list()
for (st in names(stages)) {
  cat("\n==== Stage:", st, "====\n")
  tb <- build_full_sequence_table(tau, stages[[st]]$file, extra_cols = c(DC, DP), eta_col = stages[[st]]$eta, prep = prep)
  clamp_seq_distances(tb); clamp_signed(tb)
  tr <- tb[split != "test"]; te <- tb[split == "test"]; p0 <- mean(tr$y)
  cat("Correlation of perceived and actual direction:\n")
  print(sapply(MEMS, function(m) round(tr[get(m$ind) == 1, cor(get(m$dp), get(m$dc))], 3)))
  fits <- lapply(names(forms), function(nm) { cat("Fitting", nm, "\n"); fit_offset(forms[[nm]], tr) })
  names(fits) <- names(forms)
  p <- lapply(fits, function(f) as.numeric(predict(f, newdata = te, type = "response")))
  pb <- plogis(te$eta)
  cmp <- rbindlist(c(list(data.table(comparison = "A vs baseline", t(bootstrap_ll_diff(te$y, p$A, pb, te$game_pk)))),
                     lapply(c("B", "Q", "P"), function(nm)
                       data.table(comparison = paste(nm, "vs A"), t(bootstrap_ll_diff(te$y, p[[nm]], p$A, te$game_pk))))))
  setnames(cmp, c("comparison", "diff", "ci_low", "ci_high"))
  cat("2024 log loss (B: decision distance x plate direction, Q: decision distance x perceived direction,\n",
      "P: perceived x plate direction):\n"); print(cmp)

  lim <- if (st == "swing") 10 else 6
  gP <- lapply(SHOW, function(k) p_grid(fits$P, tr, p0, MEMS[[k]], all_ind))
  ok <- rbindlist(lapply(gP, function(g) g[!is.na(dp), .(x, y)]))
  L  <- list(x = c(5 * floor((min(ok$x) - 1) / 5), 5 * ceiling((max(ok$x) + 1) / 5)),
             y = c(5 * floor((min(ok$y) - 2) / 5), 5 * ceiling((max(ok$y) + 2) / 5)))
  png(sprintf("output/figures/direction_P_%s.png", st), width = 1500, height = 1000, res = 130)
  par(mfrow = c(2, 3), mar = c(4.5, 4.5, 3, 1))
  for (i in seq_along(SHOW)) plot_p(gP[[i]], paste(st, "|", LAB[SHOW[i]]), lim, L)
  dev.off()
  fwrite(rbindlist(lapply(seq_along(SHOW), function(i) data.table(memory = SHOW[i], gP[[i]]))),
         sprintf("output/tables/direction_P_%s.csv", st))
  res[[st]] <- data.table(stage = st, cmp)
  rm(tb, tr, te, fits, p); invisible(gc())
}
fwrite(rbindlist(res), "output/tables/perceived_direction_ci.csv")
cat("Done.\n")
