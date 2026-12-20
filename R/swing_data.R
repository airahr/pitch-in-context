# Builds the swing-stage modelling table. Same filters and variables as
# scripts/02_swing_baseline.R, so every swing model uses identical rows.

# stage = "swing": all pitches, y = swung.
# stage = "whiff": swings only, y = missed (whiff). Same filters otherwise.
# stage = "take":  pitches not swung at (hit-by-pitch excluded), y = called strike.
#   ref_year: season whose pitch-type counts decide which types are lumped as OTHER
prepare_swing_data <- function(d, rare_min = 2000, stage = c("swing", "whiff", "take"), ref_year = 2023) {
  stage <- match.arg(stage)
  m <- d[pa_complete == TRUE & has_physics == TRUE & is_bunt == FALSE &
         description != "pitchout" & !is.na(plate_z_norm)]
  pa_mult <- d[, uniqueN(pitcher), by = pa_id][V1 > 1, pa_id]
  m <- m[!pa_id %in% pa_mult]
  if (stage == "whiff") m <- m[is_swing == TRUE]
  if (stage == "take")  m <- m[is_swing == FALSE & is_hbp == FALSE]

  m[, pfx_x_arm := fifelse(p_throws == "R", -pfx_x, pfx_x)]
  m[, same_side := factor(p_throws == stand)]
  m[, stand := factor(stand)]
  m[, two_strikes := factor(fifelse(strikes == 2, "two", "lt2"), levels = c("lt2", "two"))]
  m[, loc_group := interaction(stand, two_strikes, drop = TRUE)]

  m[, pitch_type_raw := pitch_type]
  m[is.na(pitch_type) | pitch_type == "", pitch_type := "UN"]
  pt_counts <- m[game_year == ref_year, .N, by = pitch_type]
  stopifnot("ref_year not present in data" = nrow(pt_counts) > 0)
  rare <- pt_counts[N < rare_min, pitch_type]
  m[pitch_type %in% rare | !pitch_type %in% pt_counts$pitch_type, pitch_type := "OTHER"]
  m[, pitch_type := factor(pitch_type)]

  m[, batter  := factor(batter)]
  m[, pitcher := factor(pitcher)]
  m[, catcher := factor(fielder_2)]
  m[, y := as.integer(switch(stage, swing = is_swing, whiff = is_whiff, take = is_called_strike))]
  m
}

# Predicts on new data when some batters or pitchers were not in the training
# data: their random effect is set to zero (population mean).
predict_with_unseen <- function(fit, train, test, re_vars = c("batter", "pitcher"),
                                type = c("response", "link")) {
  type <- match.arg(type)
  newd <- copy(test)
  seen <- list()
  for (v in re_vars) {
    lv <- levels(train[[v]])
    seen[[v]] <- as.character(newd[[v]]) %in% lv
    newd[, (v) := as.character(get(v))]
    newd[!seen[[v]], (v) := lv[1]]
    newd[, (v) := factor(get(v), levels = lv)]
  }
  model_vars <- all.vars(formula(fit))
  for (v in intersect(names(newd), model_vars)) {
    if (is.factor(train[[v]]) && !(v %in% re_vars)) {
      lv   <- levels(train[[v]])
      mode <- names(which.max(table(train[[v]])))
      vals <- as.character(newd[[v]])
      vals[!vals %in% lv] <- mode   # e.g. a pitch type never seen in this group
      newd[, (v) := factor(vals, levels = lv)]
    }
  }
  # Full linear predictor, then remove the random-effect contribution for
  # players not seen in training. (bam's discrete predict does not return the
  # "constant" attribute of type = "terms", so we do not rebuild eta from terms.)
  re_terms <- paste0("s(", re_vars, ")")
  eta <- as.numeric(predict(fit, newdata = newd, type = "link"))
  tm  <- predict(fit, newdata = newd, type = "terms", terms = re_terms)
  for (v in re_vars) {
    col <- paste0("s(", v, ")")
    eta <- eta - fifelse(seen[[v]], 0, as.numeric(tm[, col]))
  }
  stopifnot("prediction length does not match newdata" = length(eta) == nrow(newd))
  if (type == "link") eta else plogis(eta)
}
