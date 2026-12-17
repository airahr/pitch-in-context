# Batter expectation model q_b(k | history) and surprisal S = -log q_b(k_t | h_t).
#
# Version 1: a pitcher-specific Markov model on (count, previous pitch type),
# smoothed by hierarchical Dirichlet back-off (the same idea as partial pooling):
#
#   q(k | p)          = (n[p,k]        + a3 * league[k])   / (n[p]        + a3)
#   q(k | p, c)       = (n[p,c,k]      + a2 * q(k | p))    / (n[p,c]      + a2)
#   q(k | p, c, prev) = (n[p,c,prev,k] + a1 * q(k | p, c)) / (n[p,c,prev] + a1)
#
# Each level is the posterior mean of a Dirichlet-multinomial whose prior is
# centred on the level above; a1, a2, a3 are the prior concentrations.
#
# Counts are taken within the same season and leave-one-out (the pitch itself
# is removed), so a pitch never "expects" itself. This uses only pitch types,
# never the swing outcome, so it is not label leakage: it plays the role of
# the scouting report a batter has on the pitcher.

#   cap: surprisal is capped (default 8, i.e. q >= 3.4e-4). Above that are a few
#   hundred pitches a pitcher almost never throws, often pitch-type label noise;
#   left uncapped they reach about 22 and would dominate the smooth.
compute_surprisal <- function(d, alpha = c(a1 = 20, a2 = 20, a3 = 20), cap = 8) {
  a1 <- alpha[["a1"]]; a2 <- alpha[["a2"]]; a3 <- alpha[["a3"]]

  x <- d[, .(season = game_year, pitcher,
             cnt  = paste0(balls, "-", strikes),
             prev = fifelse(is.na(prev_pitch_type) | prev_pitch_type == "",
                            fifelse(pitch_number == 1L, "START", "UN"), prev_pitch_type),
             k    = fifelse(is.na(pitch_type) | pitch_type == "", "UN", pitch_type))]

  # League distribution by season, leave-one-out with add-one (Laplace) smoothing.
  n_types <- uniqueN(x$k)
  x[, n_s := .N, by = season]
  x[, league := (.N - 1 + 1) / (n_s - 1 + n_types), by = .(season, k)]

  # Level 3: pitcher.
  x[, n_pk := .N - 1L, by = .(season, pitcher, k)]
  x[, n_p  := .N - 1L, by = .(season, pitcher)]
  x[, q_p  := (n_pk + a3 * league) / (n_p + a3)]

  # Level 2: pitcher x count.
  x[, n_pck := .N - 1L, by = .(season, pitcher, cnt, k)]
  x[, n_pc  := .N - 1L, by = .(season, pitcher, cnt)]
  x[, q_pc  := (n_pck + a2 * q_p) / (n_pc + a2)]

  # Level 1: pitcher x count x previous pitch type.
  x[, n_pcvk := .N - 1L, by = .(season, pitcher, cnt, prev, k)]
  x[, n_pcv  := .N - 1L, by = .(season, pitcher, cnt, prev)]
  x[, q_pcv  := (n_pcvk + a1 * q_pc) / (n_pcv + a1)]

  pmin(-log(x$q_pcv), cap)
}
