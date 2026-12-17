# 04d_sparse_cells_steals.R
# 1. Where the surfaces have data: pitches per cell, surfaces drawn with
#    min_n = 50 and min_n = 200, and what the pitches in isolated cells are.
# 2. Runner events: pitches after which a runner moved or was put out with no
#    ball in play (mostly steal attempts; also wild pitches, passed balls,
#    pickoffs, balks). The batter may swing to protect the runner.
#    Also counts pitched intentional balls.
# 3. Sensitivity: refit the swing and whiff sequence models with runner-event
#    pitches removed as targets (they stay in every pitch's history) and
#    compare surfaces and 2024 log loss.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")

tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
key  <- c("game_pk", "at_bat_number", "pitch_number")
OUT3 <- c("swung", "ball", "cstr")
mem  <- function(pre) c(paste0("has_", pre, "_", OUT3), paste0(pre, "_tun_", OUT3), paste0(pre, "_sep_", OUT3))

# ---- Features ----------------------------------------------------------------
d <- readRDS("data/processed/pitches.rds")
d <- setalloccol(d)
cat("Pitched intentional balls (description == 'intent_ball'):", d[description == "intent_ball", .N], "\n")
add_nearest_memory(d, tau_seq)
add_prev_pa_memory(d, tau_seq)
setorder(d, game_pk, at_bat_number, pitch_number)

# Runner event on pitch t: base/out/score state changes between pitch t and
# pitch t+1 of the same PA (no ball in play is possible there), or, for the
# last pitch of a PA, an event naming a steal, caught stealing or pickoff.
for (v in c("on_1b", "on_2b", "on_3b")) set(d, j = paste0(".", v), value = fcoalesce(as.numeric(d[[v]]), 0))
d[, runners_on := as.integer((.on_1b > 0) + (.on_2b > 0) + (.on_3b > 0))]
d[, `:=`(.n1 = shift(.on_1b, -1), .n2 = shift(.on_2b, -1), .n3 = shift(.on_3b, -1),
         .no = shift(outs_when_up, -1), .ns = shift(bat_score, -1)), by = pa_id]
steal_ev <- "stolen_base|caught_stealing|pickoff|strikeout_double_play"
d[, runner_event := fifelse(is.na(.n1),
                            runners_on > 0 & grepl(steal_ev, fcoalesce(events, "")),
                            runners_on > 0 & (.n1 != .on_1b | .n2 != .on_2b | .n3 != .on_3b |
                                              .no != outs_when_up | .ns != bat_score))]
d[is.na(runner_event), runner_event := FALSE]
d[, `:=`(ptype = pitch_type, n_balls = balls, n_strikes = strikes)]
d[, c(".on_1b", ".on_2b", ".on_3b", ".n1", ".n2", ".n3", ".no", ".ns") := NULL]

extra <- c(mem("nn"), mem("pnn"), "times_faced", "runner_event", "runners_on", "ptype", "n_balls", "n_strikes")
feat  <- d[, c(key, extra), with = FALSE]
attach_extra <- function(t) { t[feat, on = key, (extra) := mget(paste0("i.", extra))]; t }
sw <- attach_extra(build_sequence_table(tau_seq))
wh <- attach_extra(build_sequence_table(tau_seq, base_file = "data/processed/whiff_baseline_eta.rds"))
stopifnot(!anyNA(sw[, ..extra[1:19]]), !anyNA(wh[, ..extra[1:19]]))
rm(feat); invisible(gc())

core <- "s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8)"
lag1 <- paste0("te(tunnel_in, platesep_in, by = prev_", PREV_OUTS, ", k = c(6, 6))", collapse = " + ")
nn   <- function(pre) paste0("te(", pre, "_tun_", OUT3, ", ", pre, "_sep_", OUT3, ", by = has_", pre, "_", OUT3,
                             ", k = c(6, 6))", collapse = " + ")
form_seq <- as.formula(paste("y ~ 1 + offset(eta) +", core, "+", lag1, "+", nn("nn"), "+ times_faced +", nn("pnn")))
fitb <- function(f, data) bam(f, family = binomial, data = data, discrete = TRUE, nthreads = 2)

SURFS <- c(paste0("prev_", PREV_OUTS), paste0("nn_", OUT3), "pnn_swung")
surf_vars <- function(s) {
  if (startsWith(s, "prev_")) return(list(ind = s, x = "tunnel_in", y = "platesep_in"))
  pre <- sub("_.*", "", s); o <- sub(".*_", "", s)
  list(ind = paste0("has_", pre, "_", o), x = paste0(pre, "_tun_", o), y = paste0(pre, "_sep_", o))
}
# All surfaces of a fit, unmasked (min_n = 1), with pitch counts per cell.
surf <- function(fit, data, p0) {
  g1 <- tunnel_surface_grid(fit, data, p0, min_n = 1, template = data[1])
  g1[, surface := paste0("prev_", prev)]
  g2 <- rbindlist(lapply(SURFS[!startsWith(SURFS, "prev_")], function(s) {
    v <- surf_vars(s); pre <- sub("_.*", "", s)
    g <- lag_surface_grid(fit, data, p0, v$x, v$y, v$ind, paste0("has_", pre, "_", OUT3), min_n = 1)
    g[, surface := s]
  }))
  out <- rbind(g1[, .(surface, tunnel_in, platesep_in, dp, n)], g2[, .(surface, tunnel_in, platesep_in, dp, n)])
  out[is.na(n), n := 0L]
  out
}
mask <- function(g, min_n) copy(g)[n < min_n, dp := NA]

# Cells kept at min_n = 50 with at most one kept neighbour (of 8).
isolated_cells <- function(g) {
  k <- g[n >= 50, .(surface, tunnel_in, platesep_in, n, dp)]
  offs <- CJ(dx = -1:1, dy = c(-2, 0, 2))[!(dx == 0 & dy == 0)]
  pr <- k[, .(dx = offs$dx, dy = offs$dy), by = .(surface, tunnel_in, platesep_in)]
  pr[, `:=`(nx = tunnel_in + dx, ny = platesep_in + dy)]
  pr[k, on = .(surface, nx = tunnel_in, ny = platesep_in), hit := TRUE]
  iso <- pr[, .(neighbours = sum(hit %in% TRUE)), by = .(surface, tunnel_in, platesep_in)][neighbours <= 1]
  merge(iso, k, by = c("surface", "tunnel_in", "platesep_in"))
}
# What the pitches in those cells are.
describe_cells <- function(iso, data) {
  if (!nrow(iso)) return(data.table())
  rbindlist(lapply(unique(iso$surface), function(s) {
    v <- surf_vars(s)
    r <- data[get(v$ind) == 1, .(tunnel_in = pmin(round(get(v$x)), 25),
                                 platesep_in = pmin(2 * round(get(v$y) / 2), 60),
                                 y, runner_event, ptype, n_balls, n_strikes)]
    r <- r[iso[surface == s], on = .(tunnel_in, platesep_in), nomatch = 0L]
    r[, {
      tp <- sort(table(ptype), decreasing = TRUE)
      .(surface = s, n = .N, dp_pp = round(dp[1], 1), y_rate = round(mean(y), 3),
        runner_event = round(mean(runner_event), 3), two_strikes = round(mean(n_strikes == 2), 2),
        three_balls = round(mean(n_balls == 3), 2),
        top_types = paste0(names(tp)[1:min(3, length(tp))], " ", round(100 * tp[1:min(3, length(tp))] / .N),
                           "%", collapse = ", "))
    }, by = .(tunnel_in, platesep_in)]
  }))
}

plot_n <- function(g, main) {
  xs <- sort(unique(g$tunnel_in)); ys <- sort(unique(g$platesep_in))
  setorder(g, tunnel_in, platesep_in)
  z <- matrix(log10(pmax(g$n, 1)), nrow = length(xs), byrow = TRUE)
  z[z == 0] <- NA
  image(xs, ys, z, col = hcl.colors(30, "viridis"), main = main,
        xlab = "Distance at decision point (in)", ylab = "Distance at plate (in)")
  contour(xs, ys, z, add = TRUE, levels = log10(c(50, 200, 1000, 5000)),
          labels = c("50", "200", "1000", "5000"), labcex = 0.7, col = "white")
}

# ---- Runner events: how many, and are those swings unusual? ------------------
cat("\nRunner events among modelled pitches\n")
for (st in c("swing", "whiff")) {
  t <- if (st == "swing") sw else wh
  grp <- t[, .(pitches = .N, observed = mean(y), predicted = mean(plogis(eta))),
           by = .(state = fifelse(runners_on == 0, "bases empty",
                                  fifelse(runner_event, "runner event", "runners on, no event")))]
  grp[, `:=`(share = round(pitches / sum(pitches), 4), obs_minus_pred_pp = round(100 * (observed - predicted), 2),
             observed = round(observed, 3), predicted = round(predicted, 3))]
  cat("Stage:", st, "(y = swing / whiff given swing; predicted = baseline without sequence)\n"); print(grp)
}

# ---- Fits: all targets vs runner events removed --------------------------------
res <- list(); figs <- list()
for (st in c("swing", "whiff")) {
  t  <- if (st == "swing") sw else wh
  tr <- t[split != "test"]; te <- t[split == "test"]
  p0 <- mean(tr$y)
  cat("\n==== Stage:", st, "====\n")
  f_all <- fitb(form_seq, tr)
  f_ex  <- fitb(form_seq, tr[runner_event == FALSE])

  g_all <- surf(f_all, tr, p0); g_ex <- surf(f_ex, tr, p0)
  figs[[st]] <- g_all

  cat("Cells per surface at min_n = 50 and 200:\n")
  print(g_all[, .(cells_50 = sum(n >= 50), cells_200 = sum(n >= 200)), by = surface])

  iso <- isolated_cells(g_all)
  cat("Isolated cells (kept at min_n = 50, <= 1 kept neighbour):", nrow(iso), "\n")
  cat("Stage overall: y rate", round(mean(tr$y), 3), "| runner-event share", round(mean(tr$runner_event), 4), "\n")
  desc <- describe_cells(iso, tr)
  if (nrow(desc)) print(desc[order(-abs(dp_pp))][1:min(.N, 30)])

  both <- merge(mask(g_all, 200), mask(g_ex, 200), by = c("surface", "tunnel_in", "platesep_in"),
                suffixes = c("_all", "_ex"))
  sc <- both[!is.na(dp_all) & !is.na(dp_ex), .(cells = .N, correlation = round(cor(dp_all, dp_ex), 3),
                                              max_abs_diff_pp = round(max(abs(dp_all - dp_ex)), 2)), by = surface]
  cat("Surfaces, all targets vs runner events removed (min_n = 200):\n"); print(sc)

  ok <- te[runner_event == FALSE]; ev <- te[runner_event == TRUE]
  pa <- as.numeric(predict(f_all, newdata = ok, type = "response"))
  pe <- as.numeric(predict(f_ex,  newdata = ok, type = "response"))
  pb <- plogis(ok$eta)
  ll <- data.table(stage = st, rows = c("2024 without runner events", "2024 runner events only"),
                   n = c(nrow(ok), nrow(ev)),
                   baseline = c(log_loss(ok$y, pb), log_loss(ev$y, plogis(ev$eta))),
                   seq_all  = c(log_loss(ok$y, pa),
                                log_loss(ev$y, as.numeric(predict(f_all, newdata = ev, type = "response")))),
                   seq_excl = c(log_loss(ok$y, pe), NA))
  print(ll)
  ci <- rbind(t(bootstrap_ll_diff(ok$y, pa, pb, ok$game_pk)), t(bootstrap_ll_diff(ok$y, pe, pb, ok$game_pk)),
              t(bootstrap_ll_diff(ok$y, pe, pa, ok$game_pk)))
  ci <- data.table(stage = st, comparison = c("seq_all vs baseline", "seq_excl vs baseline", "seq_excl vs seq_all"), ci)
  setnames(ci, c("stage", "comparison", "diff", "ci_low", "ci_high"))
  cat("2024 pitches without runner events:\n"); print(ci)
  res[[st]] <- list(sc = data.table(stage = st, sc), ll = ll, ci = ci, iso = if (nrow(desc)) data.table(stage = st, desc))
}

# ---- Figure: whiff stage, masks and counts -------------------------------------
show <- c("prev_whiff", "prev_foul", "nn_swung", "nn_cstr", "pnn_swung")
for (st in c("swing", "whiff")) {
  png(paste0("output/figures/sparse_cells_", st, ".png"), width = 3000, height = 1800, res = 150)
  par(mfrow = c(3, 5), mar = c(4.5, 4.5, 3, 1))
  for (mn in c(50, 200)) for (s in show) plot_surface(mask(figs[[st]][surface == s], mn), paste(st, "|", s, "| min_n", mn))
  for (s in show) plot_n(copy(figs[[st]][surface == s]), paste(st, "|", s, "| pitches per cell"))
  dev.off()
}

fwrite(rbindlist(lapply(res, `[[`, "sc")), "output/tables/steal_sensitivity_surfaces.csv")
fwrite(rbindlist(lapply(res, `[[`, "ci")), "output/tables/steal_sensitivity_ci.csv")
fwrite(rbindlist(lapply(res, `[[`, "iso"), fill = TRUE), "output/tables/isolated_cells.csv")
cat("Done.\n")
