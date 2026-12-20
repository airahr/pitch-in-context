# Feature preparation shared by the swing-stage scripts from 02c on.

arm <- function(x, p_throws) fifelse(p_throws == "R", -x, x)

# Adds split labels: 2024 = test; 20% of 2023 games = valid; rest = train.
# in_sel marks a random half of the training games, used for fast selection.
add_splits <- function(m, seed = 2023, valid_share = 0.2, sel_share = 0.5) {
  stopifnot("add_splits expects 2023/2024 data only" = all(m$game_year %in% c(2023, 2024)))
  set.seed(seed)
  g23     <- unique(m[game_year == 2023, game_pk])
  valid_g <- sample(g23, round(valid_share * length(g23)))
  train_g <- setdiff(g23, valid_g)
  sel_g   <- sample(train_g, round(sel_share * length(train_g)))
  m[, split := fcase(game_year == 2024, "test", game_pk %in% valid_g, "valid", default = "train")]
  m[, in_sel := split == "train" & game_pk %in% sel_g]
  invisible(m)
}

# Clamps continuous inputs to the 0.5-99.5% range of the 2023 training rows,
# so smooths do not extrapolate into nearly empty regions.
clamp_cols <- function(m, cols) {
  for (v in cols) {
    b <- quantile(m[split == "train", get(v)], c(.005, .995), na.rm = TRUE)
    set(m, j = v, value = pmin(pmax(m[[v]], b[1]), b[2]))
  }
  invisible(m)
}

prepare_swing_features <- function(d, stage = "swing") {
  m <- prepare_swing_data(d, stage = stage)
  add_splits(m)
  m[, plate_x_raw := plate_x]                 # unclamped, for late break
  m[, plate_x_arm := arm(plate_x, p_throws)]
  m[, pitcher_pt  := factor(paste(pitcher, pitch_type, sep = "_"))]
  m[, hand_group  := paste0(stand, "_", p_throws)]   # batter side _ pitcher hand
  clamp_cols(m, c("plate_x", "plate_z_norm", "plate_x_arm", "pfx_x_arm", "pfx_z", "release_speed"))
  m
}

# Projected location at decision time tau and the late break after it.
set_projection <- function(m, tau) {
  add_projected_location(m, tau)
  m[, late_x := plate_x_raw - proj_x]
  m[, `:=`(late_x_arm = arm(late_x, p_throws), proj_x_arm = arm(proj_x, p_throws))]
  clamp_cols(m, c("proj_x", "proj_z_norm", "proj_x_arm", "late_x_arm", "late_z"))
}

# Model formulas. Fitted separately inside each hand group, so batter side
# and same-side matchup are constant and drop out.
swing_formulas <- function() {
  # count_state already contains the two-strike main effect needed by the
  # `by = two_strikes` smooths, so two_strikes is not added separately.
  common <- "y ~ count_state + pitch_type +
    s(release_speed, k = 10) + te(pfx_x_arm, pfx_z, k = c(6, 6)) +
    s(batter, bs = 're') + s(pitcher, bs = 're') + s(pitcher_pt, bs = 're')"
  list(
    E = as.formula(paste(common, "+
      te(plate_x, plate_z_norm, by = two_strikes, k = c(10, 10)) +
      ti(plate_x_arm, pfx_x_arm, k = c(6, 6)) + ti(plate_z_norm, pfx_z, k = c(6, 6)) +
      ti(plate_x_arm, pfx_z, k = c(6, 6))     + ti(plate_z_norm, pfx_x_arm, k = c(6, 6))")),
    F = as.formula(paste(common, "+
      te(proj_x, proj_z_norm, by = two_strikes, k = c(10, 10)) +
      te(late_x_arm, late_z, k = c(6, 6)) +
      ti(proj_x_arm, late_x_arm, k = c(6, 6)) + ti(proj_z_norm, late_z, k = c(6, 6)) +
      ti(proj_x_arm, late_z, k = c(6, 6))     + ti(proj_z_norm, late_x_arm, k = c(6, 6))"))
  )
}

RE3 <- c("batter", "pitcher", "pitcher_pt")

# Fits one formula separately in each hand group, in parallel (forked
# processes, one core each). Returns the link-scale prediction for `pred_rows`.
#   train_rows, pred_rows: logical vectors over m
#   re_vars: random-effect variables in `formula` (default batter, pitcher, pitcher_pt)
fit_by_group <- function(m, formula, train_rows, pred_rows, cores = 4, save_prefix = NULL, re_vars = RE3) {
  groups <- sort(unique(m$hand_group))
  res <- parallel::mclapply(groups, function(g) {
    tr <- droplevels(m[train_rows & hand_group == g])
    pr <- m[pred_rows & hand_group == g]
    t0 <- Sys.time()
    fit <- bam(formula, family = binomial, data = tr, discrete = TRUE, nthreads = 1)
    eta <- predict_with_unseen(fit, tr, pr, re_vars, type = "link")
    if (!is.null(save_prefix)) saveRDS(fit, paste0(save_prefix, "_", g, ".rds"))
    list(idx = which(pred_rows & m$hand_group == g), eta = eta,
         minutes = as.numeric(difftime(Sys.time(), t0, units = "mins")))
  }, mc.cores = cores, mc.preschedule = FALSE)

  failed <- vapply(res, function(r) inherits(r, "try-error") || is.null(r$eta), logical(1))
  if (any(failed)) stop("Group fit failed: ", paste(groups[failed], collapse = ", "),
                        "\n", paste(unlist(res[failed]), collapse = "\n"))
  cat("  minutes per group:", paste(groups, round(sapply(res, `[[`, "minutes"), 1), sep = "=", collapse = "  "), "\n")

  eta <- rep(NA_real_, nrow(m))
  for (i in seq_along(res)) {
    r <- res[[i]]
    if (length(r$eta) != length(r$idx))
      stop("Group ", groups[i], ": ", length(r$eta), " predictions for ", length(r$idx), " rows")
    eta[r$idx] <- r$eta
  }
  eta[pred_rows]
}

# Take stage (no swing): called strike vs ball, decided by the umpire where the
# ball crosses the plate, so the actual plate location is used (no projection).
#   count_grp: pitcher ahead (0-2, 1-2), batter ahead (2-0, 3-0, 3-1), even (rest);
#   the zone is known to shrink when the pitcher is ahead and grow when behind.
add_count_grp <- function(m) {
  m[, count_grp := factor(fcase(count_state %in% c("0-2", "1-2"), "pitcher_ahead",
                                count_state %in% c("2-0", "3-0", "3-1"), "batter_ahead",
                                default = "even"), levels = c("even", "pitcher_ahead", "batter_ahead"))]
  invisible(m)
}
take_formulas <- function() {
  common <- "y ~ count_state + pitch_type +
    s(release_speed, k = 10) + te(pfx_x_arm, pfx_z, k = c(6, 6)) +
    s(batter, bs = 're') + s(pitcher, bs = 're')"
  list(
    T1 = as.formula(paste(common, "+ te(plate_x, plate_z_norm, k = c(12, 12))")),
    T2 = as.formula(paste(common, "+ te(plate_x, plate_z_norm, by = count_grp, k = c(12, 12))")),
    T3 = as.formula(paste(common, "+ te(plate_x, plate_z_norm, by = count_grp, k = c(12, 12)) +
      s(catcher, bs = 're')"))
  )
}
TAKE_RE <- list(T1 = c("batter", "pitcher"), T2 = c("batter", "pitcher"), T3 = c("batter", "pitcher", "catcher"))
