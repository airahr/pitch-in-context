# Shared pieces for the full sequence model (from 04e on):
#   core   surprisal, same pitch type, velocity difference
#   lag1   tunnel surface by the previous pitch's outcome
#   nn     closest earlier pitch in the PA, per outcome class
#   tf     times this batter has faced this pitcher in the game
#   pnn    closest pitch from earlier PAs of the same game, per outcome class
# Needs R/sequence_features.R and R/surprisal.R.

OUT3 <- c("swung", "ball", "cstr")
SEQ_KEY <- c("game_pk", "at_bat_number", "pitch_number")
mem_cols <- function(pre) c(paste0("has_", pre, "_", OUT3), paste0(pre, "_tun_", OUT3), paste0(pre, "_sep_", OUT3))

SEQ_TERMS <- local({
  nn <- function(pre) paste0("te(", pre, "_tun_", OUT3, ", ", pre, "_sep_", OUT3, ", by = has_", pre, "_", OUT3,
                             ", k = c(6, 6))", collapse = " + ")
  list(core = "s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8)",
       lag1 = paste0("te(tunnel_in, platesep_in, by = prev_", PREV_OUTS, ", k = c(6, 6))", collapse = " + "),
       nn   = nn("nn"),
       tf   = "times_faced",
       pnn  = nn("pnn"))
})
# Memory surfaces for prefix `pre` ("nn", "pnn", "unn") and the given outcome classes.
mem_terms <- function(pre, outs) paste0("te(", pre, "_tun_", outs, ", ", pre, "_sep_", outs, ", by = has_", pre, "_",
                                         outs, ", k = c(6, 6))", collapse = " + ")
seq_formula <- function(blocks = names(SEQ_TERMS), extra = NULL)
  as.formula(paste("y ~ 1 + offset(eta) +", paste(c(unlist(SEQ_TERMS[blocks]), extra), collapse = " + ")))

# Baseline score + every sequence feature, one row per modelled pitch.
#   extra_cols: further columns of pitches.rds to carry along
#   eta_col: baseline score column of base_file used as the offset
#   prep: optional function(d) run on the pitch table before features are taken
#         (e.g. to add umpire memory or the pitch count); list its columns in extra_cols
build_full_sequence_table <- function(tau, base_file, extra_cols = NULL, eta_col = "eta_F", prep = NULL,
                                      y_col = NULL) {
  d <- readRDS("data/processed/pitches.rds")
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)
  add_nearest_memory(d, tau)
  add_prev_pa_memory(d, tau)
  if (!is.null(prep)) prep(d)
  extra <- c(mem_cols("nn"), mem_cols("pnn"), "times_faced", extra_cols)
  feat  <- d[, c(SEQ_KEY, extra), with = FALSE]
  rm(d); invisible(gc())
  t <- build_sequence_table(tau, eta_col = eta_col, base_file = base_file, y_col = y_col)
  t[feat, on = SEQ_KEY, (extra) := mget(paste0("i.", extra))]
  stopifnot(!anyNA(t[, c(mem_cols("nn"), mem_cols("pnn"), "times_faced"), with = FALSE]))
  t
}

# Clamps every distance variable at its upper quantile q among pitches where it
# is defined, using rows with split != "test" only. A few extreme pitches
# (bounced breaking balls) otherwise stretch the smooths' range.
clamp_seq_distances <- function(t, q = 0.995) {
  pairs <- list(c("has_prev", "tunnel_in"), c("has_prev", "platesep_in"))
  for (pre in c("nn", "pnn", "unn", "ubn")) for (o in OUT3) for (v in c("tun", "sep"))
    if (paste0(pre, "_", v, "_", o) %in% names(t))
      pairs[[length(pairs) + 1]] <- c(paste0("has_", pre, "_", o), paste0(pre, "_", v, "_", o))
  for (p in pairs) {
    b <- quantile(t[split != "test" & get(p[1]) == 1, get(p[2])], q)
    set(t, j = p[2], value = pmin(t[[p[2]]], b))
  }
  invisible(t)
}

SURFS <- c(paste0("prev_", PREV_OUTS), paste0("nn_", OUT3), "pnn_swung", "pnn_ball", "pnn_cstr")
surf_vars <- function(s) {
  if (startsWith(s, "prev_")) return(list(ind = s, x = "tunnel_in", y = "platesep_in"))
  pre <- sub("_.*", "", s); o <- sub(".*_", "", s)
  list(ind = paste0("has_", pre, "_", o), x = paste0(pre, "_tun_", o), y = paste0(pre, "_sep_", o))
}

# All surfaces of a fitted sequence model, unmasked, with pitches per cell.
all_surfaces <- function(fit, data, p0, surfs = SURFS) {
  g1 <- tunnel_surface_grid(fit, data, p0, min_n = 1, template = data[1])
  g1[, surface := paste0("prev_", prev)]
  g2 <- rbindlist(lapply(surfs[!startsWith(surfs, "prev_")], function(s) {
    v <- surf_vars(s); pre <- sub("_.*", "", s)
    g <- lag_surface_grid(fit, data, p0, v$x, v$y, v$ind, paste0("has_", pre, "_", OUT3), min_n = 1)
    g[, surface := s]
  }))
  out <- rbind(g1[, .(surface, tunnel_in, platesep_in, dp, n)], g2[, .(surface, tunnel_in, platesep_in, dp, n)])
  out[is.na(n), n := 0L]
  out[surface %in% surfs]
}
mask_cells <- function(g, min_n = 200) copy(g)[n < min_n, dp := NA]

surface_agreement <- function(ga, gb, min_n = 200) {
  both <- merge(mask_cells(ga, min_n), mask_cells(gb, min_n), by = c("surface", "tunnel_in", "platesep_in"),
                suffixes = c("_a", "_b"))
  both[!is.na(dp_a) & !is.na(dp_b), .(cells = .N, correlation = round(cor(dp_a, dp_b), 3),
                                      mean_abs_diff_pp = round(mean(abs(dp_a - dp_b)), 2)), by = surface]
}

SURF_LABEL <- c(prev_ball = "previous pitch: ball", prev_called_strike = "previous pitch: called strike",
                prev_whiff = "previous pitch: whiff", prev_foul = "previous pitch: foul",
                nn_swung = "closest swung (this PA)", nn_ball = "closest ball (this PA)",
                nn_cstr = "closest called strike (this PA)", pnn_swung = "closest swung (earlier PA)",
                pnn_ball = "closest ball (earlier PA)", pnn_cstr = "closest called strike (earlier PA)",
                unn_ball = "closest ball (other batters)", unn_cstr = "closest called strike (other batters)",
                ubn_ball = "closest borderline ball (other batters)",
                ubn_cstr = "closest borderline called strike (other batters)")

# All panels share axis limits that cover the cells with data.
#   labels: panel titles (default: stage | SURF_LABEL)
plot_surfaces <- function(g, file, stage, surfs, ncol = 4, min_n = 200, lim = 10, labels = NULL) {
  nrow <- ceiling(length(surfs) / ncol)
  gs <- lapply(surfs, function(s) mask_cells(g[surface == s], min_n))
  L  <- surface_limits(gs)
  if (is.null(labels)) labels <- paste(stage, "|", SURF_LABEL[surfs])
  png(file, width = 600 * ncol, height = 560 * nrow, res = 150)
  par(mfrow = c(nrow, ncol), mar = c(4.5, 4.5, 3, 1))
  for (i in seq_along(surfs)) plot_surface(gs[[i]], labels[i], lim = lim, xlim = L$x, ylim = L$y)
  dev.off()
}
# Several separate grids (each with tunnel_in, platesep_in, dp) on shared axes.
plot_grid_list <- function(gs, titles, file, ncol, lim = 10, width = 600, height = 560) {
  L <- surface_limits(gs)
  png(file, width = width * ncol, height = height * ceiling(length(gs) / ncol), res = 150)
  par(mfrow = c(ceiling(length(gs) / ncol), ncol), mar = c(4.5, 4.5, 3, 1))
  for (i in seq_along(gs)) plot_surface(gs[[i]], titles[i], lim = lim, xlim = L$x, ylim = L$y)
  dev.off()
}

fit_offset <- function(f, data) bam(f, family = binomial, data = data, discrete = TRUE, nthreads = 2)
