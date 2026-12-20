# Evaluation helpers for binary probability models.

log_loss <- function(y, p, eps = 1e-12) {
  p <- pmin(pmax(p, eps), 1 - eps)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}

brier <- function(y, p) mean((y - p)^2)

# Mean prediction vs observed rate by bins of predicted probability.
calibration_table <- function(y, p, n_bins = 10) {
  bins <- cut(p, breaks = unique(quantile(p, seq(0, 1, length.out = n_bins + 1))),
              include.lowest = TRUE)
  data.table::data.table(bin = bins, y = y, p = p)[
    , .(n = .N, mean_pred = mean(p), obs_rate = mean(y)), by = bin][order(mean_pred)]
}

score_table <- function(y, preds) {
  data.table::rbindlist(lapply(names(preds), function(m) data.table::data.table(
    model = m, log_loss = log_loss(y, preds[[m]]), brier = brier(y, preds[[m]])
  )))
}

# Game-level bootstrap of the log-loss difference between two models
# (a minus b; negative means a is better). Pitches in the same game are not
# independent, so we resample games, not pitches.
bootstrap_ll_diff <- function(y, p_a, p_b, game, B = 200, seed = 1, cluster = NULL) {
  set.seed(seed)
  eps <- 1e-12
  ll <- function(p) -(y * log(pmin(pmax(p, eps), 1 - eps)) + (1 - y) * log(pmin(pmax(1 - p, eps), 1)))
  if (is.null(cluster)) cluster <- game
  dt <- data.table::data.table(game = cluster, d = ll(p_a) - ll(p_b))
  per_game <- dt[, .(s = sum(d), n = .N), by = game]
  stats <- replicate(B, {
    idx <- sample.int(nrow(per_game), replace = TRUE)
    sum(per_game$s[idx]) / sum(per_game$n[idx])
  })
  c(estimate = sum(per_game$s) / sum(per_game$n), quantile(stats, c(.025, .975)))
}
