# Sequence features for the pitch t, built from earlier pitches in the same
# plate appearance. Uses only pitch information, never the outcome being
# predicted.

# Position (ft) at `tau` seconds before plate arrival.
decision_position <- function(d, tau) {
  t_d <- d$t_plate - tau
  list(x = d$x50 + d$vx0 * t_d + 0.5 * d$ax * t_d^2,
       z = d$z50 + d$vz0 * t_d + 0.5 * d$az * t_d^2)
}

# Outcome of the previous pitch in the same plate appearance, as 0/1 indicators.
# (A ball in play ends the plate appearance, so it never precedes a pitch.)
#   prev_out: none / ball / called_strike / whiff / foul / other
add_prev_outcome <- function(d) {
  d[, out_now := fcase(is_bunt, "other", is_ball, "ball", is_called_strike, "called_strike",
                       is_whiff, "whiff", is_foul, "foul", default = "other")]
  d[, prev_out := shift(out_now), by = pa_id]
  d[is.na(prev_out), prev_out := "none"]
  for (o in c("ball", "called_strike", "whiff", "foul"))
    set(d, j = paste0("prev_", o), value = as.numeric(d$prev_out == o & d$has_prev == 1))
  d[, out_now := NULL]
  invisible(d)
}

# Builds the swing-stage table used by the offset scripts (03c on):
# baseline score + all sequence features, one row per modelled pitch.
build_sequence_table <- function(tau, eta_col = "eta_F",
                                 base_file = "data/processed/swing_baseline_v3_eta.rds",
                                 y_col = NULL) {
  d <- readRDS("data/processed/pitches.rds")
  d[, surprisal := compute_surprisal(d, alpha = c(a1 = 20, a2 = 20, a3 = 20), cap = 8)]
  add_prev_relation(d, tau)
  add_prev_outcome(d)
  key  <- c("game_pk", "at_bat_number", "pitch_number")
  feat <- c("strikes", "surprisal", "has_prev", "same_type", "dvelo", "tunnel_in", "platesep_in",
            "prev_out", paste0("prev_", PREV_OUTS), y_col)
  base <- readRDS(base_file)
  m <- merge(base, d[, c(key, feat), with = FALSE], by = key)
  stopifnot(nrow(m) == nrow(base))
  if (!is.null(y_col)) {
    bad <- m[y != as.integer(get(y_col)), .N]
    if (bad > 0) stop(base_file, ": ", bad, " rows with y != pitches$", y_col,
                      " (stale base_file; rebuild the eta file)")
    m[, (y_col) := NULL]
  }
  m[, two_strikes := factor(fifelse(strikes == 2, "two", "lt2"), levels = c("lt2", "two"))]
  m[, eta := get(eta_col)]
  m
}

PREV_OUTS <- c("ball", "called_strike", "whiff", "foul")

# Change in swing probability (percentage points) implied by the
# outcome-specific tunnel surfaces of a fitted model, on a grid, for a pitch
# whose baseline swing probability is p0. Cells with fewer than min_n pitches
# in `data` for that previous outcome are set to NA. Pitches outside the grid
# (beyond 25 / 60 in) are not counted, so they never fill the corner cell.
#   template: optional one-row data.table with every other model variable
#   (needed for joint models, whose predict() wants all covariates present;
#   their values do not affect the extracted tunnel terms).
tunnel_surface_grid <- function(fit, data, p0, min_n = 200, template = NULL) {
  grid <- CJ(tunnel_in = seq(0, 25, by = 1), platesep_in = seq(0, 60, by = 2))
  rbindlist(lapply(PREV_OUTS, function(o) {
    nd <- copy(grid)
    if (!is.null(template)) {
      extra <- setdiff(names(template), names(nd))
      nd <- cbind(nd, template[rep(1, nrow(nd)), ..extra])
    }
    nd[, `:=`(eta = qlogis(p0), surprisal = 1, two_strikes = factor("lt2", levels = c("lt2", "two")),
              same_type = 0, dvelo = 0, has_prev = 1)]
    for (oo in PREV_OUTS) set(nd, j = paste0("prev_", oo), value = as.numeric(oo == o))
    tm <- predict(fit, newdata = nd, type = "terms")
    f  <- tm[, grep(paste0("prev_", o, "$"), colnames(tm))]
    nd[, dp := 100 * (plogis(qlogis(p0) + f) - p0)]
    # pitches at the clamp bound (== the maximum) are left out of the counts
    sub <- data[get(paste0("prev_", o)) == 1]
    sub <- sub[tunnel_in < max(tunnel_in) & platesep_in < max(platesep_in)]
    cnt <- sub[, .N, by = .(tunnel_in = round(tunnel_in), platesep_in = 2 * round(platesep_in / 2))]
    nd[cnt, on = .(tunnel_in, platesep_in), n := i.N]
    nd[is.na(n) | n < min_n, dp := NA]
    nd[, .(prev = o, tunnel_in, platesep_in, dp, n)]
  }))
}

# Axis limits covering the non-empty cells of one or more surfaces (shared
# by all panels of a figure), rounded up to 5 in, starting at 0.
surface_limits <- function(gs, pad = 1) {
  ok <- rbindlist(lapply(gs, function(g) g[!is.na(dp), .(tunnel_in, platesep_in)]))
  if (!nrow(ok)) return(list(x = c(0, 25), y = c(0, 60)))
  list(x = c(0, 5 * ceiling((max(ok$tunnel_in) + pad) / 5)),
       y = c(0, 5 * ceiling((max(ok$platesep_in) + 2 * pad) / 5)))
}
plot_surface <- function(g, main, lim = 10, xlim = NULL, ylim = NULL) {
  if (is.null(xlim) || is.null(ylim)) {
    L <- surface_limits(list(g))
    if (is.null(xlim)) xlim <- L$x
    if (is.null(ylim)) ylim <- L$y
  }
  pal <- colorRampPalette(c("#2166AC", "#F7F7F7", "#B2182B"))(41)
  g <- copy(g)
  xs <- sort(unique(g$tunnel_in)); ys <- sort(unique(g$platesep_in))
  setorder(g, tunnel_in, platesep_in)
  z <- matrix(g$dp, nrow = length(xs), byrow = TRUE)
  image(xs, ys, pmax(pmin(z, lim), -lim), zlim = c(-lim, lim), col = pal, main = main,
        xlim = xlim, ylim = ylim, xlab = "Distance at decision point (in)", ylab = "Distance at plate (in)")
  if (any(!is.na(z))) contour(xs, ys, z, add = TRUE, levels = seq(-10, 10, 2), labcex = 0.7)
}

# Adds features describing the relation between pitch t and pitch t-1:
#   has_prev      1 if the previous pitch exists and has tracking data, else 0
#   same_type     previous pitch was the same pitch type
#   dvelo         velocity difference (mph), current minus previous
#   tunnel_in     distance between the two pitches at the decision point (in)
#   platesep_in   distance between the two pitches at the plate (in)
# Rows without a usable previous pitch get has_prev = 0 and placeholder values;
# the model multiplies those terms by has_prev, so placeholders have no effect.
# Distance (in) from the plate location to the centre of the batter's strike
# zone (x = 0, z = midpoint of sz_bot and sz_top). For a pair of pitches,
# dcen = rc(current) - rc(earlier): negative = the current pitch came in toward
# the zone centre, positive = it went out.
add_zone_radius <- function(d) {
  if (!"rc" %in% names(d)) d[, rc := 12 * sqrt(plate_x^2 + (plate_z - (sz_top + sz_bot) / 2)^2)]
  invisible(d)
}

add_prev_relation <- function(d, tau) {
  pos <- decision_position(d, tau)
  d[, `:=`(x_dec = pos$x, z_dec = pos$z)]
  setattr(d, "x_dec_tau", tau)
  add_zone_radius(d)
  d[, `:=`(
    p_rc    = shift(rc),
    p_type  = shift(pitch_type),  p_velo = shift(release_speed),
    p_xdec  = shift(x_dec),       p_zdec = shift(z_dec),
    p_px    = shift(plate_x),     p_pz   = shift(plate_z),
    p_phys  = shift(has_physics)
  ), by = pa_id]

  d[, has_prev := as.numeric(pitch_number > 1 & p_phys %in% TRUE & has_physics)]
  d[, `:=`(
    same_type   = as.numeric(has_prev == 1 & pitch_type == p_type),
    dvelo       = release_speed - p_velo,
    tunnel_in   = 12 * sqrt((x_dec - p_xdec)^2 + (z_dec - p_zdec)^2),
    platesep_in = 12 * sqrt((plate_x - p_px)^2 + (plate_z - p_pz)^2),
    dcen_prev   = rc - p_rc
  )]
  d[has_prev == 0 | is.na(dcen_prev), dcen_prev := 0]
  for (v in c("dvelo", "tunnel_in", "platesep_in")) {
    med <- median(d[has_prev == 1, get(v)], na.rm = TRUE)
    d[has_prev == 0 | is.na(get(v)), (v) := med]
  }
  d[is.na(same_type), same_type := 0]
  d[, c("p_type", "p_velo", "p_xdec", "p_zdec", "p_px", "p_pz", "p_phys", "p_rc") := NULL]
  invisible(d)
}

# Relation between pitch t and pitch t-l (l >= 2) in the same plate appearance:
#   has_l{l}      1 if pitch t-l exists and both pitches have tracking data
#   tun_l{l}      distance between the two pitches at the decision point (in)
#   sep_l{l}      distance between the two pitches at the plate (in)
#   swung_l{l}, ball_l{l}, cstr_l{l}
#                 outcome of pitch t-l: swung (whiff or foul) / taken for a ball /
#                 taken for a called strike, as 0/1 indicators (0 when has_l = 0)
# Outcomes are grouped into three, because pitches further back are rarer.
add_lag_relation <- function(d, tau, l) {
  if (!"x_dec" %in% names(d) || !isTRUE(all.equal(attr(d, "x_dec_tau"), tau))) {
    pos <- decision_position(d, tau)
    d[, `:=`(x_dec = pos$x, z_dec = pos$z)]
    setattr(d, "x_dec_tau", tau)
  }
  d[, .out := fcase(is_bunt, "other", is_whiff | is_foul, "swung", is_ball, "ball",
                    is_called_strike, "cstr", default = "other")]
  d[, `:=`(.xd = shift(x_dec, l), .zd = shift(z_dec, l), .px = shift(plate_x, l),
           .pz = shift(plate_z, l), .ph = shift(has_physics, l), .o = shift(.out, l)), by = pa_id]
  h <- paste0("has_l", l); tn <- paste0("tun_l", l); sp <- paste0("sep_l", l)
  d[, (h)  := as.numeric(pitch_number > l & .ph %in% TRUE & has_physics)]
  d[, (tn) := 12 * sqrt((x_dec - .xd)^2 + (z_dec - .zd)^2)]
  d[, (sp) := 12 * sqrt((plate_x - .px)^2 + (plate_z - .pz)^2)]
  for (v in c(tn, sp)) {
    med <- median(d[get(h) == 1, get(v)], na.rm = TRUE)
    d[get(h) == 0 | is.na(get(v)), (v) := med]
  }
  for (o in c("swung", "ball", "cstr"))
    set(d, j = paste0(o, "_l", l), value = as.numeric(d[[h]] == 1 & d$.o %in% o))
  d[, c(".out", ".xd", ".zd", ".px", ".pz", ".ph", ".o") := NULL]
  invisible(d)
}

# Change in swing probability (pp) implied by the term `te(<x>,<y>):<ind>` of a
# fitted model, on a grid, for a pitch with baseline swing probability p0.
# `template` = one row of the model data (supplies every other variable).
lag_surface_grid <- function(fit, data, p0, xvar, yvar, ind, all_inds, min_n = 200) {
  grid <- CJ(x = seq(0, 25, by = 1), y = seq(0, 60, by = 2))
  nd <- data[rep(1, nrow(grid))]
  nd[, (xvar) := grid$x]; nd[, (yvar) := grid$y]
  for (v in all_inds) set(nd, j = v, value = as.numeric(v == ind))
  nd[, eta := qlogis(p0)]
  tm  <- predict(fit, newdata = nd, type = "terms")
  col <- grep(paste0("te\\(", xvar, ",", yvar, "\\):", ind, "$"), colnames(tm))
  out <- data.table(tunnel_in = grid$x, platesep_in = grid$y,
                    dp = 100 * (plogis(qlogis(p0) + tm[, col]) - p0))
  sub <- data[get(ind) == 1]
  sub <- sub[get(xvar) < max(get(xvar)) & get(yvar) < max(get(yvar))]   # drop pitches at the clamp bound
  cnt <- sub[, .N, by = .(tunnel_in = round(get(xvar)), platesep_in = 2 * round(get(yvar) / 2))]
  out[cnt, on = .(tunnel_in, platesep_in), n := i.N]
  out[is.na(n) | n < min_n, dp := NA]
  out
}

# Memory of the whole plate appearance so far, summarised by outcome.
# For each earlier pitch class o in {swung, ball, cstr} (swung = whiff or foul,
# ball / cstr = taken for a ball / a called strike), find the earlier pitch of
# that class closest to pitch t, closeness = sqrt(tunnel^2 + plate separation^2),
# and record:
#   has_nn_<o>    1 if the PA has an earlier tracked pitch of class o
#   nn_tun_<o>    its distance to pitch t at the decision point (in)
#   nn_sep_<o>    its distance to pitch t at the plate (in)
#   nn_back_<o>   how many pitches back it was (0 when has_nn_<o> = 0)
add_nearest_memory <- function(d, tau) {
  old <- grep("^(has_nn|nn_(tun|sep|back|dc|dxp|dzp|dxd|dzd))_(swung|ball|cstr)$", names(d), value = TRUE)
  if (length(old)) d[, (old) := NULL]
  if (!"x_dec" %in% names(d) || !isTRUE(all.equal(attr(d, "x_dec_tau"), tau))) {
    pos <- decision_position(d, tau)
    d[, `:=`(x_dec = pos$x, z_dec = pos$z)]
    setattr(d, "x_dec_tau", tau)
  }
  d[, .out := fcase(is_bunt, "other", is_whiff | is_foul, "swung", is_ball, "ball",
                    is_called_strike, "cstr", default = "other")]
  add_zone_radius(d)
  cur <- d[has_physics == TRUE, .(pa_id, pn = pitch_number, xd = x_dec, zd = z_dec,
                                  px = plate_x, pz = plate_z, crc = rc, st = stand)]
  prv <- d[has_physics == TRUE & .out != "other",
           .(pa_id, ppn = pitch_number, pxd = x_dec, pzd = z_dec, ppx = plate_x, ppz = plate_z, prc = rc, out = .out)]
  # every (current pitch, earlier pitch) pair in the same plate appearance;
  # dxp/dzp (plate) and dxd/dzd (decision point) are the signed components of
  # the current - remembered difference, x mirrored so positive = toward the
  # batter (inside) for both stands, in inches
  pr <- prv[cur, on = .(pa_id, ppn < pn), nomatch = 0L, allow.cartesian = TRUE,
            .(pa_id, pn = i.pn, back = i.pn - x.ppn, out,
              tun = 12 * sqrt((i.xd - x.pxd)^2 + (i.zd - x.pzd)^2),
              sep = 12 * sqrt((i.px - x.ppx)^2 + (i.pz - x.ppz)^2),
              dc  = i.crc - x.prc,
              dxp = 12 * (i.px - x.ppx) * fifelse(i.st == "L", 1, -1),
              dzp = 12 * (i.pz - x.ppz),
              dxd = 12 * (i.xd - x.pxd) * fifelse(i.st == "L", 1, -1),
              dzd = 12 * (i.zd - x.pzd))]
  pr[, dist := sqrt(tun^2 + sep^2)]
  nn <- pr[pr[, .I[which.min(dist)], by = .(pa_id, pn, out)]$V1]
  NNV <- c("tun", "sep", "back", "dc", "dxp", "dzp", "dxd", "dzd")
  w  <- dcast(nn, pa_id + pn ~ out, value.var = NNV)
  for (o in c("swung", "ball", "cstr")) {
    for (v in NNV) {
      col <- paste0(v, "_", o)
      if (!col %in% names(w)) w[, (col) := NA_real_]
    }
    setnames(w, paste0(NNV, "_", o), paste0("nn_", NNV, "_", o))
  }
  cols <- grep("^nn_", names(w), value = TRUE)
  d[w, on = .(pa_id, pitch_number = pn), (cols) := mget(paste0("i.", cols))]
  for (o in c("swung", "ball", "cstr")) {
    h <- paste0("has_nn_", o)
    d[, (h) := as.numeric(!is.na(get(paste0("nn_tun_", o))) & has_physics)]
    for (v in paste0("nn_", c("tun", "sep"), "_", o)) {
      med <- median(d[get(h) == 1, get(v)])
      d[get(h) == 0 | is.na(get(v)), (v) := med]
    }
    for (v in paste0("nn_", c("back", "dc", "dxp", "dzp", "dxd", "dzd"), "_", o))
      d[get(h) == 0 | is.na(get(v)), (v) := 0]
  }
  d[, .out := NULL]
  invisible(d)
}

# Memory across plate appearances: pitches the same batter saw from the same
# pitcher in EARLIER plate appearances of the same game. For each outcome class
# o (swung / ball / cstr), the closest such pitch to pitch t:
#   has_pnn_<o>, pnn_tun_<o>, pnn_sep_<o>  (same definitions as add_nearest_memory)
# Also adds times_faced = 1, 2, 3+ (this batter vs this pitcher in this game).
add_prev_pa_memory <- function(d, tau) {
  old <- grep("^(has_pnn|pnn_(tun|sep|dc|dxp|dzp|dxd|dzd))_(swung|ball|cstr)$", names(d), value = TRUE)
  if (length(old)) d[, (old) := NULL]
  if (!"x_dec" %in% names(d) || !isTRUE(all.equal(attr(d, "x_dec_tau"), tau))) {
    pos <- decision_position(d, tau)
    d[, `:=`(x_dec = pos$x, z_dec = pos$z)]
    setattr(d, "x_dec_tau", tau)
  }
  d[, .out := fcase(is_bunt, "other", is_whiff | is_foul, "swung", is_ball, "ball",
                    is_called_strike, "cstr", default = "other")]
  add_zone_radius(d)
  cur <- d[has_physics == TRUE, .(game_pk, pitcher, batter, ab = at_bat_number, pn = pitch_number,
                                  xd = x_dec, zd = z_dec, px = plate_x, pz = plate_z, crc = rc, st = stand)]
  prv <- d[has_physics == TRUE & .out != "other",
           .(game_pk, pitcher, batter, pab = at_bat_number, pxd = x_dec, pzd = z_dec,
             ppx = plate_x, ppz = plate_z, prc = rc, out = .out)]
  # vector components mirror add_nearest_memory: current - remembered, x mirrored
  # so positive = toward the batter (inside), inches
  pr <- prv[cur, on = .(game_pk, pitcher, batter, pab < ab), nomatch = 0L, allow.cartesian = TRUE,
            .(game_pk, ab = i.ab, pn = i.pn, out,
              tun = 12 * sqrt((i.xd - x.pxd)^2 + (i.zd - x.pzd)^2),
              sep = 12 * sqrt((i.px - x.ppx)^2 + (i.pz - x.ppz)^2),
              dc  = i.crc - x.prc,
              dxp = 12 * (i.px - x.ppx) * fifelse(i.st == "L", 1, -1),
              dzp = 12 * (i.pz - x.ppz),
              dxd = 12 * (i.xd - x.pxd) * fifelse(i.st == "L", 1, -1),
              dzd = 12 * (i.zd - x.pzd))]
  pr[, dist := sqrt(tun^2 + sep^2)]
  nn <- pr[pr[, .I[which.min(dist)], by = .(game_pk, ab, pn, out)]$V1]
  PV <- c("tun", "sep", "dc", "dxp", "dzp", "dxd", "dzd")
  w  <- dcast(nn, game_pk + ab + pn ~ out, value.var = PV)
  for (o in c("swung", "ball", "cstr")) {
    for (v in PV) {
      col <- paste0(v, "_", o)
      if (!col %in% names(w)) w[, (col) := NA_real_]
      setnames(w, col, paste0("pnn_", col))
    }
  }
  cols <- grep("^pnn_", names(w), value = TRUE)
  d[w, on = .(game_pk, at_bat_number = ab, pitch_number = pn), (cols) := mget(paste0("i.", cols))]
  for (o in c("swung", "ball", "cstr")) {
    h <- paste0("has_pnn_", o)
    d[, (h) := as.numeric(!is.na(get(paste0("pnn_tun_", o))) & has_physics)]
    for (v in paste0("pnn_", c("tun", "sep"), "_", o)) {
      med <- median(d[get(h) == 1, get(v)])
      d[get(h) == 0 | is.na(get(v)), (v) := med]
    }
    for (v in paste0("pnn_", c("dc", "dxp", "dzp", "dxd", "dzd"), "_", o))
      d[get(h) == 0 | is.na(get(v)), (v) := 0]
  }
  d[, times_faced := factor(pmin(pa_in_game_pair, 3L), levels = 1:3, labels = c("1", "2", "3+"))]
  d[, .out := NULL]
  invisible(d)
}

# Placebo for cross-PA memory: pitches the same batter saw from the same pitcher
# in their PREVIOUS MEETING in another game of the same season. Same summary as
# add_prev_pa_memory, with prefix xnn_:
#   has_xnn_<o>, xnn_tun_<o>, xnn_sep_<o>, and days_since_meeting.
# If the same-game effect is in-game learning, this should be much weaker; if it
# reflects how this pitcher pitches this batter in general, it should be similar.
add_cross_game_memory <- function(d, tau) {
  old <- grep("^(has_xnn|xnn_(tun|sep))_(swung|ball|cstr)$|^days_since_meeting$", names(d), value = TRUE)
  if (length(old)) d[, (old) := NULL]
  if (!"x_dec" %in% names(d) || !isTRUE(all.equal(attr(d, "x_dec_tau"), tau))) {
    pos <- decision_position(d, tau)
    d[, `:=`(x_dec = pos$x, z_dec = pos$z)]
    setattr(d, "x_dec_tau", tau)
  }
  d[, .out := fcase(is_bunt, "other", is_whiff | is_foul, "swung", is_ball, "ball",
                    is_called_strike, "cstr", default = "other")]
  mt <- unique(d[, .(batter, pitcher, game_year, game_pk, game_date)])
  setorder(mt, batter, pitcher, game_year, game_date, game_pk)
  mt[, `:=`(prev_game = shift(game_pk), prev_date = shift(game_date)), by = .(batter, pitcher, game_year)]
  mt <- mt[!is.na(prev_game)]

  cur <- d[has_physics == TRUE, .(game_pk, batter, pitcher, ab = at_bat_number, pn = pitch_number,
                                  xd = x_dec, zd = z_dec, px = plate_x, pz = plate_z)]
  cur <- cur[mt, on = .(game_pk, batter, pitcher), nomatch = 0L]
  prv <- d[has_physics == TRUE & .out != "other",
           .(prev_game = game_pk, batter, pitcher, pxd = x_dec, pzd = z_dec, ppx = plate_x, ppz = plate_z, out = .out)]
  pr <- prv[cur, on = .(prev_game, batter, pitcher), nomatch = 0L, allow.cartesian = TRUE,
            .(game_pk = i.game_pk, ab = i.ab, pn = i.pn, out,
              tun = 12 * sqrt((i.xd - x.pxd)^2 + (i.zd - x.pzd)^2),
              sep = 12 * sqrt((i.px - x.ppx)^2 + (i.pz - x.ppz)^2))]
  pr[, dist := sqrt(tun^2 + sep^2)]
  nn <- pr[pr[, .I[which.min(dist)], by = .(game_pk, ab, pn, out)]$V1]
  w  <- dcast(nn, game_pk + ab + pn ~ out, value.var = c("tun", "sep"))
  for (o in c("swung", "ball", "cstr")) for (v in c("tun", "sep")) {
    col <- paste0(v, "_", o)
    if (!col %in% names(w)) w[, (col) := NA_real_]
    setnames(w, col, paste0("xnn_", col))
  }
  cols <- grep("^xnn_", names(w), value = TRUE)
  d[w, on = .(game_pk, at_bat_number = ab, pitch_number = pn), (cols) := mget(paste0("i.", cols))]
  for (o in c("swung", "ball", "cstr")) {
    h <- paste0("has_xnn_", o)
    d[, (h) := as.numeric(!is.na(get(paste0("xnn_tun_", o))) & has_physics)]
    for (v in paste0("xnn_", c("tun", "sep"), "_", o)) {
      med <- median(d[get(h) == 1, get(v)])
      d[get(h) == 0 | is.na(get(v)), (v) := med]
    }
  }
  d[mt, on = .(game_pk, batter, pitcher), days_since_meeting := as.numeric(i.game_date - i.prev_date)]
  d[, .out := NULL]
  invisible(d)
}

# Umpire-zone placebo memory: pitches TAKEN (called strike or ball) earlier in
# the same game by OTHER batters of the same batting side. The plate umpire
# called them, but the current batter did not face them, so they carry the
# umpire's zone of the day without this batter-pitcher sequence. For each class
# o in {cstr, ball}, the closest such pitch to pitch t:
#   has_unn_<o>, unn_tun_<o>, unn_sep_<o>   (same definitions as add_nearest_memory)
# Done in chunks of games to keep the pairwise join small.
#   cs_col, ball_col: logical columns marking the umpire's call (in 2026 the
#   original call, before any ABS challenge)
add_umpire_memory <- function(d, tau, chunk = 150, cs_col = "is_called_strike", ball_col = "is_ball") {
  old <- grep("^(has_unn|unn_(tun|sep))_(ball|cstr)$", names(d), value = TRUE)
  if (length(old)) d[, (old) := NULL]
  if (!"x_dec" %in% names(d) || !isTRUE(all.equal(attr(d, "x_dec_tau"), tau))) {
    pos <- decision_position(d, tau)
    d[, `:=`(x_dec = pos$x, z_dec = pos$z)]
    setattr(d, "x_dec_tau", tau)
  }
  cur <- d[has_physics == TRUE, .(game_pk, stand, batter, ab = at_bat_number, pn = pitch_number,
                                  xd = x_dec, zd = z_dec, px = plate_x, pz = plate_z)]
  prv <- d[has_physics == TRUE & (get(cs_col) | get(ball_col)),
           .(game_pk, stand, pbatter = batter, pab = at_bat_number, pxd = x_dec, pzd = z_dec,
             ppx = plate_x, ppz = plate_z, out = fifelse(get(cs_col), "cstr", "ball"))]
  games  <- unique(cur$game_pk)
  chunks <- split(games, ceiling(seq_along(games) / chunk))
  nn <- rbindlist(lapply(chunks, function(g) {
    pr <- prv[game_pk %in% g][cur[game_pk %in% g], on = .(game_pk, stand, pab < ab), nomatch = 0L,
                              allow.cartesian = TRUE,
                              .(game_pk, ab = i.ab, pn = i.pn, out, other = x.pbatter != i.batter,
                                tun = 12 * sqrt((i.xd - x.pxd)^2 + (i.zd - x.pzd)^2),
                                sep = 12 * sqrt((i.px - x.ppx)^2 + (i.pz - x.ppz)^2))]
    pr <- pr[other == TRUE]
    pr[, dist := sqrt(tun^2 + sep^2)]
    pr[pr[, .I[which.min(dist)], by = .(game_pk, ab, pn, out)]$V1, .(game_pk, ab, pn, out, tun, sep)]
  }))
  w <- dcast(nn, game_pk + ab + pn ~ out, value.var = c("tun", "sep"))
  for (o in c("cstr", "ball")) for (v in c("tun", "sep")) {
    col <- paste0(v, "_", o)
    if (!col %in% names(w)) w[, (col) := NA_real_]
    setnames(w, col, paste0("unn_", col))
  }
  cols <- grep("^unn_", names(w), value = TRUE)
  d[w, on = .(game_pk, at_bat_number = ab, pitch_number = pn), (cols) := mget(paste0("i.", cols))]
  for (o in c("cstr", "ball")) {
    h <- paste0("has_unn_", o)
    d[, (h) := as.numeric(!is.na(get(paste0("unn_tun_", o))) & has_physics)]
    for (v in paste0("unn_", c("tun", "sep"), "_", o)) {
      med <- median(d[get(h) == 1, get(v)])
      d[get(h) == 0 | is.na(get(v)), (v) := med]
    }
  }
  invisible(d)
}
