# champion.R
# The frozen sequence model, in one place (frozen 2026-12-20 after 11b;
# baseline and coefficients replaced by the repaired stack r2 on 2026-12-21;
# seen-cloud layer added jointly = stack r3 on 2026-12-24; swing baseline
# repaired a third time = stack r4 on 2026-12-27, contact stays r3; swing
# rebuilt on leak-free zone bounds = stack r5 on 2026-12-31).
#
# Everything that defines the champion lives here: the decision plane, the
# memory classes, the feature build, the clamp protocol, the formula and the
# paths of the frozen fits. Scripts must call these functions instead of
# copying the pieces (08j / 08r / 08p / 11b each carried their own copy; this
# file replaces all four, and scripts/12a_champion_verify.R proves that it
# reproduces their tables and scores exactly).
#
# Stages
#   swing  P(swing | pitch).  Memory coordinates on the y = 28.75 ft plane
#          (row-wise tau). Swung memories are split into in-zone (swungz) and
#          chase (swungc).
#   whiff  P(whiff | swing).  No interior decision point exists (08k), memory
#          coordinates stay at tau = 0.25 s. Swung memories are pooled.
#
# How a table is made (same code for the training seasons and any new season):
#   feat <- champion_features(d, stage)            raw features, one row per pitch
#   tab  <- champion_table(feat, spine, stage)     + baseline eta, clamps, derived
# With bounds = NULL the clamp bounds are computed from rows with
# split != "test" and returned in attr(tab, "bounds"); for any other season
# pass the stored training bounds (champion_bounds(stage)) so that nothing is
# re-estimated on the season being scored.
#
# Needs: R/trajectory.R, R/surprisal.R, R/sequence_features.R, R/sequence_models.R.

CHAMPION <- list(
  d_ft          = 28.75,   # swing decision plane, ft in front of the plate (08k)
  tau_fixed     = 0.25,    # s; whiff memory coordinates, and swing fallback when tau is NA
  key           = c("game_pk", "at_bat_number", "pitch_number"),
  classes       = list(swing = c("ball", "cstr", "swungz", "swungc"),
                       whiff = c("swung", "ball", "cstr")),
  # classes whose memory LOCATION enters (main surface + 6 modulation terms)
  loc_classes   = list(swing = c("swungz", "swungc"), whiff = "swung"),
  # classes with earlier-PA (pnn) vector surfaces; none survived for whiff (08r C)
  pnn_vec       = list(swing = c("swungz", "swungc"), whiff = character()),
  # classes with same-PA (nn) vector surfaces: plate, decision plane, difference
  nn_vec        = list(swing = c("ball", "cstr"), whiff = c("ball", "cstr")),
  # same-PA vector surfaces without the difference surface (whiff: dropped in 11b)
  nn_vec_nodd   = list(swing = character(), whiff = "swung"),
  # standard stack since 2026-12-31: swing = r5, contact = r3.
  # r5 (swing only; 23a-23f): Savant's per-pitch sz_top / sz_bot depend on whether
  # the batter swung, and the r2-r4 swing baselines read that. r5 = same spec with
  # the zone bounds replaced by batter-season medians (champion_zone_fix) from the
  # baseline F up; pa_res is the running residual against the r5 champion.
  # A swing table for any season must be built from champion_zone_fix(d).
  # r3 (18a): baseline repaired twice (13a, 13c), champion formula + seen-cloud /
  # repeat layer (R/seencloud.R) fitted jointly on it.
  # r4 (swing only; 13f, 18b, 18c): baseline repaired a third time (three-way
  # location x movement smooths), same formula refitted on it. Contact kept no
  # block in 13f, so its stack is r3.
  # The tables carry the layer's features, eta_G and eta_champ of their stack.
  spine         = c(swing = "data/processed/swing_baseline_repair3_z_eta.rds",
                    whiff = "data/processed/whiff_baseline_repair2_eta.rds"),
  fit           = c(swing = "models/champion/fit_swing_r5.rds",
                    whiff = "models/champion/fit_whiff_r3.rds"),
  tab           = c(swing = "models/champion/final_tab_swing_r5.rds",
                    whiff = "models/champion/final_tab_whiff_r3.rds"),
  tab25         = c(swing = "models/champion/final_tab25_swing_r5.rds",
                    whiff = "models/champion/final_tab25_whiff_r3.rds"),
  layer_bounds  = c(swing = "models/champion/r5_layer_bounds_swing.rds",
                    whiff = "models/champion/r3_bounds_whiff.rds"),
  bounds        = c(swing = "models/champion/r5_bounds_swing.rds",
                    whiff = "models/champion/final_bounds_whiff.rds")
)

# Zone bounds that cannot carry the swing decision: batter-season medians.
# Returns a copy of the pitch table; the per-pitch values stay in sz_top_raw / sz_bot_raw.
champion_zone_fix <- function(d) {
  d <- copy(d)
  d[, `:=`(sz_top_raw = sz_top, sz_bot_raw = sz_bot)]
  d[, c("sz_top", "sz_bot") := .(median(sz_top_raw, na.rm = TRUE), median(sz_bot_raw, na.rm = TRUE)),
    by = .(game_year, batter)]
  d[is.na(sz_top_raw) | is.na(sz_bot_raw), c("sz_top", "sz_bot") := NA_real_]
  d[, plate_z_norm := (plate_z - sz_bot) / (sz_top - sz_bot)]
  d
}

# Swing stack r4 (standard 2026-12-27 to 12-31). Its level numbers contain the
# zone-bound leak; kept so that 18b / 18c / 20a reproduce.
CHAMPION_R4 <- list(
  spine = c(swing = "data/processed/swing_baseline_repair3_eta.rds",
            whiff = "data/processed/whiff_baseline_repair2_eta.rds"),
  fit   = c(swing = "models/champion/fit_swing_r4.rds",
            whiff = "models/champion/fit_whiff_r3.rds"),
  tab   = c(swing = "models/champion/final_tab_swing_r4.rds",
            whiff = "models/champion/final_tab_whiff_r3.rds"),
  tab25 = c(swing = "models/champion/final_tab25_swing_r4.rds",
            whiff = "models/champion/final_tab25_whiff_r3.rds"))

# Stack r2 (2026-12-21 to 12-24): same baseline, champion formula without the
# seen-cloud layer (13d). Kept so that 14a-18a reproduce their numbers.
SPINE_R2 <- c(swing = "data/processed/swing_baseline_repair2_eta.rds",
              whiff = "data/processed/whiff_baseline_repair2_eta.rds")
# Stack r3 (standard 2026-12-24 to 12-27; still the contact stack).
CHAMPION_R3 <- list(
  spine = SPINE_R2,
  fit   = c(swing = "models/champion/fit_swing_r3.rds",
            whiff = "models/champion/fit_whiff_r3.rds"),
  tab   = c(swing = "models/champion/final_tab_swing_r3.rds",
            whiff = "models/champion/final_tab_whiff_r3.rds"),
  tab25 = c(swing = "models/champion/final_tab25_swing_r3.rds",
            whiff = "models/champion/final_tab25_whiff_r3.rds"))
CHAMPION_R2 <- list(
  spine = SPINE_R2,
  fit   = c(swing = "models/champion/fit_swing_r2.rds",
            whiff = "models/champion/fit_whiff_r2.rds"),
  tab   = c(swing = "models/champion/final_tab_swing_r2.rds",
            whiff = "models/champion/final_tab_whiff_r2.rds"),
  tab25 = c(swing = "models/champion/final_tab25_swing_r2.rds",
            whiff = "models/champion/final_tab25_whiff_r2.rds"))

# The stack frozen on 2026-12-20 (F + batter layer, no repair). Kept so that
# 12a / 13b / 09a, which document that stack, still reproduce their numbers.
# The formula, features and clamp bounds are the same in both stacks; only the
# baseline offset and the fitted coefficients differ.
CHAMPION_V0 <- list(
  spine = c(swing = "data/processed/swing_baseline_dist_bpt_eta.rds",
            whiff = "data/processed/whiff_baseline_dist_bpt_eta.rds"),
  fit   = c(swing = "models/champion/fit_swing_final.rds",
            whiff = "models/champion/fit_whiff_final.rds"),
  tab   = c(swing = "models/champion/final_tab_swing.rds",
            whiff = "models/champion/final_tab_whiff.rds"),
  tab25 = c(swing = "models/champion/final_tab25_swing.rds",
            whiff = "models/champion/final_tab25_whiff.rds"))

VEC4 <- c("dxp", "dzp", "dxd", "dzd")

# Seconds before plate arrival at which the batter's view is evaluated.
champion_tau <- function(d, stage) {
  if (stage == "whiff") return(CHAMPION$tau_fixed)
  tau <- pmax(d$t_plate - time_to_y(PLATE_PLANES[["front"]] + CHAMPION$d_ft, d$vy0, d$ay), 0)
  tau[is.na(tau)] <- CHAMPION$tau_fixed
  tau
}

# In-zone rule that splits swung memories into swungz / swungc.
# NOTE (audit C1): x uses the ball-edge half width (0.83 ft), z uses the ball
# centre (0..1 of the zone height). The frozen fits were trained with exactly
# this rule, so it must not change without refitting.
champion_in_zone <- function(d)
  abs(d$plate_x) <= 0.83 & d$plate_z_norm >= 0 & d$plate_z_norm <= 1 &
    !is.na(d$plate_x) & !is.na(d$plate_z_norm)

# Raw (unclamped) champion features for every pitch of `d`.
# `d` is a pitch table as produced by 01_prepare_data / load_season; it is
# sorted and gains helper columns by reference. Returns a new table keyed by
# CHAMPION$key.
champion_features <- function(d, stage) {
  stopifnot(stage %in% c("swing", "whiff"))
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)
  tau <- champion_tau(d, stage)
  d[, surprisal := compute_surprisal(d, alpha = c(a1 = 20, a2 = 20, a3 = 20), cap = 8)]
  add_prev_relation(d, tau)
  add_prev_outcome(d)

  nn_cols  <- function(o) c(paste0("has_nn_", o), paste0("nn_", c("tun", "sep", VEC4), "_", o))
  pnn_cols <- function(o) c(paste0("has_pnn_", o), paste0("pnn_", c("tun", "sep", VEC4), "_", o))
  if (stage == "whiff") {
    add_nearest_memory(d, tau); add_prev_pa_memory(d, tau)
  } else {
    # one memory pass per swung sub-class; ball / cstr do not depend on the
    # swung definition, so they come out of either pass unchanged
    iz <- champion_in_zone(d)
    w0 <- d$is_whiff; f0 <- d$is_foul
    for (s in c("z", "c")) {
      m <- if (s == "z") iz else !iz
      set(d, j = "is_whiff", value = w0 & m); set(d, j = "is_foul", value = f0 & m)
      add_nearest_memory(d, tau); add_prev_pa_memory(d, tau)
      from <- c(nn_cols("swung"), pnn_cols("swung"))
      for (cl in from) set(d, j = sub("swung$", paste0("swung", s), cl), value = d[[cl]])
    }
    set(d, j = "is_whiff", value = w0); set(d, j = "is_foul", value = f0)
  }
  cls  <- CHAMPION$classes[[stage]]
  keep <- c(CHAMPION$key, "strikes", "surprisal", "has_prev", "same_type", "dvelo",
            "tunnel_in", "platesep_in", "prev_out", paste0("prev_", PREV_OUTS), "times_faced",
            "stand", "p_throws", "plate_x", "plate_z", "sz_bot", "sz_top",
            unlist(lapply(cls, nn_cols)), unlist(lapply(cls, pnn_cols)))
  d[, ..keep]
}

# Baseline eta + features -> the model table: clamps and derived columns.
#   feat    champion_features() output
#   spine   table with CHAMPION$key, y, eta_G (and split when bounds = NULL)
#   bounds  NULL = estimate from split != "test"; otherwise the stored list
champion_table <- function(feat, spine, stage, bounds = NULL) {
  estimate <- is.null(bounds)
  if (estimate) { stopifnot("split" %in% names(spine)); bounds <- list() }
  t <- merge(spine, feat, by = CHAMPION$key)
  stopifnot(nrow(t) == nrow(spine))
  t[, two_strikes := factor(fifelse(strikes == 2, "two", "lt2"), levels = c("lt2", "two"))]
  t[, eta := eta_G]
  t[, hand_group := paste(stand, p_throws, sep = "_")]
  t[, x_in := 12 * plate_x * fifelse(stand == "L", 1, -1)]

  # clamp `col` among rows where `has` == 1: upper tail only, or both tails
  clamp <- function(col, has, both) {
    if (estimate) {
      q <- quantile(t[split != "test" & get(has) == 1, get(col)], c(0.005, 0.995))
      bounds[[col]] <<- if (both) unname(q) else c(-Inf, unname(q[2]))
    }
    b <- bounds[[col]]
    if (is.null(b)) stop("no stored clamp bound for ", col)
    set(t, j = col, value = pmin(pmax(t[[col]], b[1]), b[2]))
  }
  cls <- CHAMPION$classes[[stage]]
  clamp("tunnel_in", "has_prev", FALSE); clamp("platesep_in", "has_prev", FALSE)
  for (pre in c("nn", "pnn")) for (o in cls) {
    h <- paste0("has_", pre, "_", o)
    for (v in c("tun", "sep")) clamp(paste0(pre, "_", v, "_", o), h, FALSE)
    # signed components, then the plate-minus-decision difference built from
    # the clamped components ("unexpected break" relative to the memory)
    for (v in VEC4) clamp(paste0(pre, "_", v, "_", o), h, TRUE)
    for (ax in c("x", "z")) {
      dd <- paste0(pre, "_dd", ax, "_", o)
      set(t, j = dd, value = t[[paste0(pre, "_d", ax, "p_", o)]] - t[[paste0(pre, "_d", ax, "d_", o)]])
      clamp(dd, h, TRUE)
    }
  }
  # where the remembered pitch was: current location minus the clamped plate
  # difference, x in inches toward the batter, z in zone-height units
  for (o in CHAMPION$loc_classes[[stage]]) {
    h <- paste0("has_nn_", o); mx <- paste0("nn_mxi_", o); mz <- paste0("nn_mzn_", o)
    set(t, j = mx, value = fifelse(t[[h]] == 1, t$x_in - t[[paste0("nn_dxp_", o)]], 0))
    set(t, j = mz, value = fifelse(t[[h]] == 1,
        (t$plate_z - t[[paste0("nn_dzp_", o)]] / 12 - t$sz_bot) / (t$sz_top - t$sz_bot), 0))
    clamp(mx, h, TRUE); clamp(mz, h, TRUE)
  }
  need <- setdiff(all.vars(champion_formula(stage)), names(t))
  if (length(need)) stop("champion table lacks: ", paste(need, collapse = ", "))
  stopifnot(!anyNA(t[, all.vars(champion_formula(stage)), with = FALSE]))
  setattr(t, "bounds", bounds)
  t
}

champion_bounds <- function(stage) readRDS(CHAMPION$bounds[[stage]])

# The frozen formula, as a vector of term strings (champion_terms) or a formula.
champion_terms <- function(stage) {
  dist  <- function(pre, o) sprintf("te(%s_tun_%s, %s_sep_%s, by = has_%s_%s, k = c(6, 6))", pre, o, pre, o, pre, o)
  vec   <- function(pre, o, which) sprintf("te(%s_d%s_%s, %s_d%s_%s, by = has_%s_%s, k = c(6, 6))",
                                           pre, paste0("x", which), o, pre, paste0("z", which), o, pre, o)
  vec3  <- function(pre, o) c(vec(pre, o, "p"), vec(pre, o, "d"),
                              sprintf("te(%s_ddx_%s, %s_ddz_%s, by = has_%s_%s, k = c(6, 6))", pre, o, pre, o, pre, o))
  loc   <- function(o) c(
    sprintf("te(nn_mxi_%s, nn_mzn_%s, by = has_nn_%s, k = c(5, 5))", o, o, o),
    sprintf("ti(nn_mzn_%s, nn_%s_%s, by = has_nn_%s, k = c(5, 5))", o, c("dzp", "dzd", "ddz"), o, o),
    sprintf("ti(nn_mxi_%s, nn_%s_%s, by = has_nn_%s, k = c(5, 5))", o, c("dxp", "dxd", "ddx"), o, o))
  cls <- CHAMPION$classes[[stage]]
  c("s(surprisal, by = two_strikes, k = 8)", "same_type", "s(dvelo, k = 8)",
    sprintf("te(tunnel_in, platesep_in, by = prev_%s, k = c(6, 6))", PREV_OUTS),
    "times_faced",
    unlist(lapply(cls, function(o) c(dist("nn", o), dist("pnn", o)))),
    unlist(lapply(CHAMPION$nn_vec[[stage]], function(o) vec3("nn", o))),
    unlist(lapply(CHAMPION$nn_vec_nodd[[stage]], function(o) c(vec("nn", o, "p"), vec("nn", o, "d")))),
    unlist(lapply(CHAMPION$pnn_vec[[stage]], function(o) vec3("pnn", o))),
    unlist(lapply(CHAMPION$loc_classes[[stage]], loc)))
}
# layer = TRUE adds the seen-cloud / repeat layer (cloud_terms, R/seencloud.R):
# that is the r3 / r4 champion. layer = FALSE is the r2 / v0 formula.
champion_formula <- function(stage, layer = FALSE) {
  tm <- champion_terms(stage)
  if (layer) {
    if (!exists("cloud_terms")) stop("source R/seencloud.R for the r3 layer")
    tm <- c(tm, cloud_terms(stage))
  }
  as.formula(paste("y ~ 1 + offset(eta) +", paste(tm, collapse = " + ")))
}

champion_fit <- function(stage, version = c("std", "r4", "r3", "r2", "v0"))
  readRDS(switch(match.arg(version), std = CHAMPION, r4 = CHAMPION_R4, r3 = CHAMPION_R3, r2 = CHAMPION_R2, v0 = CHAMPION_V0)$fit[[stage]])

# P(y = 1) under the frozen champion for a champion_table().
champion_predict <- function(tab, stage, fit = champion_fit(stage))
  as.numeric(predict(fit, tab, type = "response"))
