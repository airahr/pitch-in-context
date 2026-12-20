# Within-season pipeline (06b): the same steps for every season, so effect
# sizes can be compared across 2023-2026.
#   - games of the season split 50/50 at random: "train" (fit) / "test" (evaluate)
#   - baselines refitted on the season's own training games
#   - fixed specifications chosen earlier on 2023 (decision time tau, swing
#     baseline F, take baseline T3, full sequence model); no new selection
# Needs: data.table, mgcv and R/evaluation.R, trajectory.R, swing_data.R,
# swing_features.R, surprisal.R, sequence_features.R, sequence_models.R.

NON_PITCH_DESC <- c("automatic_strike", "automatic_ball", "swinging_pitchout")

# One season's pitches. Pitch-clock "automatic" balls/strikes are not pitches
# (no ball thrown), so they are dropped and the previous pitch type recomputed.
# cs_ump / ball_ump: the umpire's own call (in 2026, before an ABS overturn).
load_season <- function(yr) {
  f <- if (yr <= 2022) "data/processed/pitches_2021_2022.rds" else if (yr <= 2024) "data/processed/pitches.rds" else "data/processed/pitches_2025_2026.rds"
  d <- readRDS(f)[game_year == yr]
  d <- setalloccol(d)
  cat(yr, ": dropping", d[description %in% NON_PITCH_DESC, .N], "non-pitch rows\n")
  d <- d[!description %in% NON_PITCH_DESC]
  setorder(d, game_pk, at_bat_number, pitch_number)
  d[, prev_pitch_type := shift(pitch_type, 1L), by = pa_id]
  d[, `:=`(cs_ump = is_called_strike, ball_ump = is_ball)]
  if ("overturned" %in% names(d)) {
    flip <- d[, challenged == TRUE & overturned %in% TRUE & (is_called_strike | is_ball)]
    d[flip, `:=`(cs_ump = !is_called_strike, ball_ump = !is_ball)]
    cat(yr, ": umpire's original call restored for", sum(flip), "overturned pitches\n")
  }
  d
}

# Every sequence feature used so far, on the whole season.
add_season_features <- function(d, tau) {
  d[, surprisal := compute_surprisal(d, alpha = c(a1 = 20, a2 = 20, a3 = 20), cap = 8)]
  add_prev_relation(d, tau)
  add_prev_outcome(d)
  add_nearest_memory(d, tau)
  add_prev_pa_memory(d, tau)
  add_umpire_memory(d, tau, cs_col = "cs_ump", ball_col = "ball_ump")
  d[, pitch_count := seq_len(.N), by = .(game_pk, pitcher)]
  invisible(d)
}

# Modelling table for one stage, with the season's own 50/50 game split.
#   y_col: outcome column (default: the stage's usual outcome)
season_table <- function(d, yr, stage, tau, y_col = NULL, seed = yr) {
  m <- prepare_swing_data(d, stage = stage, ref_year = yr)
  if (!is.null(y_col)) m[, y := as.integer(get(y_col))]
  set.seed(seed)
  g <- unique(m$game_pk)
  fit_g <- sample(g, round(length(g) / 2))
  m[, split := fifelse(game_pk %in% fit_g, "train", "test")]
  m[, plate_x_raw := plate_x]
  m[, plate_x_arm := arm(plate_x, p_throws)]
  m[, pitcher_pt  := factor(paste(pitcher, pitch_type, sep = "_"))]
  m[, hand_group  := paste0(stand, "_", p_throws)]
  clamp_cols(m, c("plate_x", "plate_z_norm", "plate_x_arm", "pfx_x_arm", "pfx_z", "release_speed"))
  if (stage == "take") add_count_grp(m)
  if (stage %in% c("swing", "whiff")) set_projection(m, tau)
  m
}

# Baseline score for every row, fitted on the training games.
season_baseline <- function(m, stage, cores = 4, save_prefix = NULL) {
  if (stage == "take") {
    f <- take_formulas()$T3; re <- TAKE_RE$T3
  } else {
    f <- swing_formulas()$F; re <- RE3
  }
  fit_by_group(m, f, m$split == "train", rep(TRUE, nrow(m)), cores, save_prefix, re_vars = re)
}

ll_gain <- function(y, p_new, p_old, game) {
  b <- bootstrap_ll_diff(y, p_new, p_old, game)
  data.table(diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]])
}
chisq_table <- function(fit) {
  s <- summary(fit)$s.table
  data.table(term = rownames(s), edf = s[, "edf"], chisq = s[, "Chi.sq"], p = s[, "p-value"])
}
level_shifts <- function(tr) {
  tr <- copy(tr)
  tr[, prev_out_f := relevel(factor(prev_out), ref = "none")]
  tr[, borderline := plogis(eta) > 0.2 & plogis(eta) < 0.8]
  one <- function(data, set) {
    s <- summary(glm(y ~ offset(eta) + prev_out_f, family = binomial, data = data))$coefficients
    s <- s[grepl("prev_out_f", rownames(s)), 1:2, drop = FALSE]
    data.table(rows = set, prev = sub("prev_out_f", "", rownames(s)), logit = s[, 1], se = s[, 2])
  }
  rbind(one(tr, "all"), one(tr[borderline == TRUE], "borderline"))
}
