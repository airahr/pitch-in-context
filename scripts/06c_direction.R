# 06c_direction.R
# Does the direction of a pitch relative to the remembered pitch matter, not
# just the distance? The surfaces so far use two unsigned distances, so a pitch
# 10 in further INTO the zone than an earlier ball and one 10 in further OUT
# share a cell. Direction here is relative to the centre of the strike zone:
#   dcen = rc(current) - rc(remembered),   rc = distance to the zone centre (in)
#   dcen < 0: the current pitch came in toward the centre; > 0: it went out.
# The baseline already has the current pitch's own location, so given it,
# dcen says where the remembered pitch was relative to the zone.
#
# Three models per stage (2023 fit, 2024 evaluation, offset on the stage
# baseline, distances clamped):
#   A  as before: te(decision-point distance, plate distance) per memory
#   B  plate distance replaced by dcen: te(decision-point distance, dcen)
#   C  A with every memory surface split by direction: "in" (dcen < 0) and
#      "out" (dcen >= 0), same two distances
# C vs A tests whether direction adds anything; B vs A whether it carries more
# than the plate distance. Stages: swing, whiff, take (on the umpire baseline).

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

tau <- readRDS("models/swing_v3_spec.rds")$best_tau
DC_COLS <- c("dcen_prev", paste0("nn_dc_", OUT3), paste0("pnn_dc_", OUT3))
stages <- list(swing = list(file = "data/processed/swing_baseline_v3_eta.rds", eta = "eta_F"),
               whiff = list(file = "data/processed/whiff_baseline_eta.rds",    eta = "eta_F"),
               take  = list(file = "data/processed/take_baseline_ump_eta.rds", eta = "eta_best"))

# memory definitions: indicator, decision-point distance, plate distance, dcen
MEMS <- c(setNames(lapply(PREV_OUTS, function(o) list(ind = paste0("prev_", o), x = "tunnel_in", y = "platesep_in",
                                                      dc = "dcen_prev")), paste0("prev_", PREV_OUTS)),
          setNames(lapply(OUT3, function(o) list(ind = paste0("has_nn_", o), x = paste0("nn_tun_", o),
                                                 y = paste0("nn_sep_", o), dc = paste0("nn_dc_", o))), paste0("nn_", OUT3)),
          setNames(lapply(OUT3, function(o) list(ind = paste0("has_pnn_", o), x = paste0("pnn_tun_", o),
                                                 y = paste0("pnn_sep_", o), dc = paste0("pnn_dc_", o))), paste0("pnn_", OUT3)))
te_term <- function(x, y, by) sprintf("te(%s, %s, by = %s, k = c(6, 6))", x, y, by)
core <- paste(SEQ_TERMS$core, "times_faced", sep = " + ")
form_A <- as.formula(paste("y ~ 1 + offset(eta) +", core, "+",
                           paste(sapply(MEMS, function(m) te_term(m$x, m$y, m$ind)), collapse = " + ")))
form_B <- as.formula(paste("y ~ 1 + offset(eta) +", core, "+",
                           paste(sapply(MEMS, function(m) te_term(m$x, m$dc, m$ind)), collapse = " + ")))
form_C <- as.formula(paste("y ~ 1 + offset(eta) +", core, "+",
                           paste(sapply(MEMS, function(m) paste(te_term(m$x, m$y, paste0(m$ind, "_in")),
                                                                te_term(m$x, m$y, paste0(m$ind, "_out")), sep = " + ")),
                                 collapse = " + ")))

add_direction_split <- function(t) {
  for (m in MEMS) {
    set(t, j = paste0(m$ind, "_in"),  value = t[[m$ind]] * (t[[m$dc]] < 0))
    set(t, j = paste0(m$ind, "_out"), value = t[[m$ind]] * (t[[m$dc]] >= 0))
  }
  invisible(t)
}
clamp_dc <- function(t) {
  for (m in MEMS) {
    b <- quantile(t[split != "test" & get(m$ind) == 1, get(m$dc)], c(.005, .995))
    set(t, j = m$dc, value = pmin(pmax(t[[m$dc]], b[1]), b[2]))
  }
  invisible(t)
}

# Surface over (decision-point distance, dcen) for model B.
dc_grid <- function(fit, data, p0, m, all_inds, min_n = 200) {
  grid <- CJ(x = seq(0, 25, by = 1), y = seq(-30, 30, by = 2))
  nd <- data[rep(1, nrow(grid))]
  nd[, (m$x) := grid$x]; nd[, (m$dc) := grid$y]
  for (v in all_inds) set(nd, j = v, value = as.numeric(v == m$ind))
  nd[, eta := qlogis(p0)]
  tm  <- predict(fit, newdata = nd, type = "terms")
  col <- grep(paste0("te\\(", m$x, ",", m$dc, "\\):", m$ind, "$"), colnames(tm))
  out <- data.table(x = grid$x, y = grid$y, dp = 100 * (plogis(qlogis(p0) + tm[, col]) - p0))
  sub <- data[get(m$ind) == 1]
  sub <- sub[get(m$x) < max(get(m$x)) & get(m$dc) < max(get(m$dc)) & get(m$dc) > min(get(m$dc))]
  cnt <- sub[, .N, by = .(x = round(get(m$x)), y = 2 * round(get(m$dc) / 2))]
  out[cnt, on = .(x, y), n := i.N]
  out[is.na(n) | n < min_n, dp := NA]
  out
}
plot_dc <- function(g, main, lim = 10, xlim = c(0, 25), ylim = c(-30, 30)) {
  pal <- colorRampPalette(c("#2166AC", "#F7F7F7", "#B2182B"))(41)
  g <- copy(g); xs <- sort(unique(g$x)); ys <- sort(unique(g$y)); setorder(g, x, y)
  z <- matrix(g$dp, nrow = length(xs), byrow = TRUE)
  image(xs, ys, pmax(pmin(z, lim), -lim), zlim = c(-lim, lim), col = pal, main = main, xlim = xlim, ylim = ylim,
        xlab = "Distance at decision point (in)", ylab = "Toward zone centre (-)  /  away (+), in")
  abline(h = 0, lty = 3, col = "grey40")
  if (any(!is.na(z))) contour(xs, ys, z, add = TRUE, levels = seq(-10, 10, 2), labcex = 0.7)
}
dc_limits <- function(gs) {
  ok <- rbindlist(lapply(gs, function(g) g[!is.na(dp), .(x, y)]))
  list(x = c(0, 5 * ceiling((max(ok$x) + 1) / 5)), y = c(5 * floor((min(ok$y) - 2) / 5), 5 * ceiling((max(ok$y) + 2) / 5)))
}
# Surface of model C for one memory, "in" or "out" half (counts use that half).
c_grid <- function(fit, data, p0, m, side, all_inds)
  lag_surface_grid(fit, data, p0, m$x, m$y, paste0(m$ind, "_", side), all_inds)

all_ind_B <- unlist(lapply(MEMS, `[[`, "ind"))
all_ind_C <- c(paste0(all_ind_B, "_in"), paste0(all_ind_B, "_out"))
SHOW <- c("nn_swung", "nn_ball", "nn_cstr", "pnn_swung", "prev_ball", "prev_called_strike")
LAB  <- c(SURF_LABEL, prev_ball = "previous pitch: ball", prev_called_strike = "previous pitch: called strike")
res <- list()
for (st in names(stages)) {
  cat("\n==== Stage:", st, "====\n")
  tb <- build_full_sequence_table(tau, stages[[st]]$file, extra_cols = DC_COLS, eta_col = stages[[st]]$eta,
                                  prep = function(d) add_prev_relation(d, tau))
  clamp_seq_distances(tb); clamp_dc(tb); add_direction_split(tb)
  tr <- tb[split != "test"]; te <- tb[split == "test"]
  p0 <- mean(tr$y)
  cat("Share of remembered pitches with the current pitch closer to the zone centre:\n")
  print(sapply(MEMS, function(m) round(tr[get(m$ind) == 1, mean(get(m$dc) < 0)], 3)))

  fits <- list(A = fit_offset(form_A, tr), B = fit_offset(form_B, tr), C = fit_offset(form_C, tr))
  p <- lapply(fits, function(f) as.numeric(predict(f, newdata = te, type = "response")))
  pb <- plogis(te$eta)
  cmp <- rbindlist(list(
    data.table(comparison = "A vs baseline", t(bootstrap_ll_diff(te$y, p$A, pb, te$game_pk))),
    data.table(comparison = "B (direction) vs A (distance)", t(bootstrap_ll_diff(te$y, p$B, p$A, te$game_pk))),
    data.table(comparison = "C (split in/out) vs A", t(bootstrap_ll_diff(te$y, p$C, p$A, te$game_pk)))))
  setnames(cmp, c("comparison", "diff", "ci_low", "ci_high"))
  cat("2024 log loss:\n"); print(cmp)
  sC <- summary(fits$C)$s.table
  cat("Chi-sq, model C (in / out):\n")
  print(rbindlist(lapply(names(MEMS), function(k) {
    m <- MEMS[[k]]
    data.table(memory = k,
               chisq_in  = round(sC[grep(paste0(":", m$ind, "_in$"),  rownames(sC)), "Chi.sq"], 1),
               chisq_out = round(sC[grep(paste0(":", m$ind, "_out$"), rownames(sC)), "Chi.sq"], 1))
  })))

  lim <- if (st == "swing") 10 else 6
  gB <- lapply(SHOW, function(k) dc_grid(fits$B, tr, p0, MEMS[[k]], all_ind_B)); LB <- dc_limits(gB)
  png(sprintf("output/figures/direction_B_%s.png", st), width = 1500, height = 1000, res = 130)
  par(mfrow = c(2, 3), mar = c(4.5, 4.5, 3, 1))
  for (i in seq_along(SHOW)) plot_dc(gB[[i]], paste(st, "|", LAB[SHOW[i]]), lim, LB$x, LB$y)
  dev.off()
  fwrite(rbindlist(lapply(seq_along(SHOW), function(i) data.table(memory = SHOW[i], gB[[i]]))),
         sprintf("output/tables/direction_B_%s.csv", st))
  kk <- c("nn_swung", "nn_ball", "nn_cstr")
  gC <- list(); tC <- c()
  for (sd in c("in", "out")) for (k in kk) {
    gC[[length(gC) + 1]] <- c_grid(fits$C, tr, p0, MEMS[[k]], sd, all_ind_C)
    tC <- c(tC, paste0(st, " | ", LAB[k], " | ", ifelse(sd == "in", "came in", "went out")))
  }
  plot_grid_list(gC, tC, sprintf("output/figures/direction_C_%s.png", st), ncol = 3, lim = lim)
  fwrite(rbindlist(lapply(seq_along(gC), function(i) data.table(panel = tC[i], gC[[i]]))),
         sprintf("output/tables/direction_C_%s.csv", st))
  res[[st]] <- data.table(stage = st, cmp)
  rm(tb, tr, te, fits, p); invisible(gc())
}
fwrite(rbindlist(res), "output/tables/direction_ci.csv")
cat("Done.\n")
