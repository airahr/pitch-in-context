# seencloud.R
# The layer added on top of the r2 champion in stack r3 (2026-12-24), in one place.
# Selected in 16a (cloud of pitches seen), 16b (cloud x current pitch) and 17a
# (parked candidates), each on the 2023 selection half -> 2023 valid.
#
#   swing  cloud deviation surfaces (same PA, whole game vs this pitcher), speed
#          deviation, lag-1 difference vector (16a); cloud centre + ti(current
#          position, deviation) terms, swung / taken centroids, zone-weighted
#          centroid (16b); within-PA champion residual, pitcher-day memory (17a)
#   whiff  "the same pitch again" counts by what happened to it (17a)
#
# Pitch units: inches, x positive toward the batter; d* = position on the
# y = 28.75 ft plane; "game" = same game, pitcher and batter.
# Needs: R/trajectory.R, R/sequence_features.R, R/champion.R.

# Token table (one row per tracked pitch), the definitions of 09a_nn_export.R.
cloud_tokens <- function(d) {
  d <- d[pa_complete == TRUE & has_physics == TRUE]
  setorder(d, game_pk, at_bat_number, pitch_number)
  pos <- decision_position(d, champion_tau(d, "swing"))
  sgn <- fifelse(d$stand == "L", 1, -1)
  tok <- d[, .(game_pk, at_bat_number, pitch_number, batter, pitcher, velo = release_speed,
               px = 12 * plate_x * sgn, pz = 12 * plate_z, pzn = plate_z_norm,
               dx = 12 * pos$x * sgn, dz = 12 * pos$z, balls, strikes,
               out = fcase(is_bunt, 5L, is_ball, 0L, is_called_strike, 1L, is_whiff, 2L,
                           is_foul, 3L, is_inplay, 4L, default = 5L))]
  tok[is.na(pzn), pzn := 0.5]
  tok
}

# Nearest earlier swung pitch of ANOTHER batter, same game / pitcher / batter side (11d).
pitcher_day_memory <- function(d, chunk = 150) {
  d <- d[has_physics == TRUE]
  tau <- champion_tau(d, "swing")
  pos <- decision_position(d, tau)
  d[, `:=`(x_dec = pos$x, z_dec = pos$z)]
  cur <- d[, .(game_pk, pitcher, stand, batter, ab = at_bat_number, pn = pitch_number,
               xd = x_dec, zd = z_dec, px = plate_x, pz = plate_z)]
  prv <- d[is_swing & !is_bunt, .(game_pk, pitcher, stand, pbatter = batter, pab = at_bat_number,
                                  pxd = x_dec, pzd = z_dec, ppx = plate_x, ppz = plate_z)]
  chunks <- split(unique(cur$game_pk), ceiling(seq_along(unique(cur$game_pk)) / chunk))
  nn <- rbindlist(lapply(chunks, function(g) {
    pr <- prv[game_pk %in% g][cur[game_pk %in% g], on = .(game_pk, pitcher, stand, pab < ab), nomatch = 0L,
                              allow.cartesian = TRUE,
                              .(game_pk, ab = i.ab, pn = i.pn, other = x.pbatter != i.batter,
                                tun = 12 * sqrt((i.xd - x.pxd)^2 + (i.zd - x.pzd)^2),
                                sep = 12 * sqrt((i.px - x.ppx)^2 + (i.pz - x.ppz)^2))]
    pr <- pr[other == TRUE]
    pr[, dist := sqrt(tun^2 + sep^2)]
    pr[pr[, .I[which.min(dist)], by = .(game_pk, ab, pn)]$V1, .(game_pk, ab, pn, pdn_tun = tun, pdn_sep = sep)]
  }))
  setnames(nn, c("ab", "pn"), c("at_bat_number", "pitch_number"))
  nn[, has_pdn := 1]
  nn
}

# All layer features for the pitches of `tok`.
#   swing_tab  champion swing table of the same pitches (y, eta_champ): within-PA residual
#   pdn        pitcher_day_memory() output
cloud_features <- function(tok, swing_tab, pdn) {
  KEY <- CHAMPION$key
  p <- copy(tok)
  setorder(p, game_pk, pitcher, batter, at_bat_number, pitch_number)
  G <- c("game_pk", "pitcher", "batter")
  p[, sw := as.numeric(out %in% 2:4)][, tk := as.numeric(out %in% 0:1)][, wh := as.numeric(out == 2)]
  p[, n_all := seq_len(.N) - 1L, by = G][, n_pa := seq_len(.N) - 1L, by = .(game_pk, at_bat_number)]
  p[, `:=`(n_sw = cumsum(sw) - sw, n_tk = cumsum(tk) - tk), by = G]
  for (v in c("px", "pz", "dx", "dz", "velo")) {
    p[, (paste0("cen_", v)) := (cumsum(get(v)) - get(v)) / pmax(n_all, 1L), by = G]
    p[, (paste0("dev_", v, "_all")) := get(v) - get(paste0("cen_", v))]
    p[, (paste0("dev_", v, "_pa")) := get(v) - (cumsum(get(v)) - get(v)) / pmax(n_pa, 1L), by = .(game_pk, at_bat_number)]
    p[, (paste0("lag1_", v)) := get(v) - shift(get(v), 1), by = .(game_pk, at_bat_number)]
  }
  for (v in c("px", "pz")) {
    p[, (paste0("dev_", v, "_sw")) := get(v) - (cumsum(get(v) * sw) - get(v) * sw) / pmax(n_sw, 1), by = G]
    p[, (paste0("dev_", v, "_tk")) := get(v) - (cumsum(get(v) * tk) - get(v) * tk) / pmax(n_tk, 1), by = G]
  }
  p[, wz := exp(-sqrt(pmax(abs(px) - 10, 0)^2 + (pmax(pzn - 1, -pzn, 0) * 24)^2) / 6)]
  for (v in c("px", "pz", "dx", "dz"))
    p[, (paste0("dev_", v, "_wz")) := get(v) - (cumsum(get(v) * wz) - get(v) * wz) / pmax(cumsum(wz) - wz, 1e-9), by = G]
  # the same pitch again: close at the decision plane (< 3 in) and at the plate (< 6 in)
  p[, idx := seq_len(.N), by = G]
  prv <- p[, .(game_pk, pitcher, batter, pidx = idx, ppx = px, ppz = pz, pdx = dx, pdz = dz, psw = sw, pwh = wh, ptk = tk)]
  cur <- p[, .(game_pk, pitcher, batter, idx, px, pz, dx, dz)]
  gs <- unique(cur$game_pk)
  rep_ct <- rbindlist(lapply(split(gs, ceiling(seq_along(gs) / 400)), function(g) {
    j <- prv[game_pk %in% g][cur[game_pk %in% g], on = .(game_pk, pitcher, batter, pidx < idx), nomatch = 0L, allow.cartesian = TRUE,
          .(game_pk, pitcher, batter, idx = i.idx,
            near = sqrt((i.dx - x.pdx)^2 + (i.dz - x.pdz)^2) < 3 & sqrt((i.px - x.ppx)^2 + (i.pz - x.ppz)^2) < 6,
            psw = x.psw, pwh = x.pwh, ptk = x.ptk)]
    j[near == TRUE, .(r_wh = sum(pwh), r_sw = sum(psw), r_tk = sum(ptk)), by = .(game_pk, pitcher, batter, idx)]
  }))
  p <- merge(p, rep_ct, by = c(G, "idx"), all.x = TRUE)
  for (v in c("r_wh", "r_sw", "r_tk")) set(p, which(is.na(p[[v]])), v, 0)
  p[, `:=`(wh1 = as.numeric(r_wh == 1), wh2 = as.numeric(r_wh >= 2), sw1 = as.numeric(r_sw == 1), sw2 = as.numeric(r_sw >= 2),
           tk1 = as.numeric(r_tk == 1), tk2 = as.numeric(r_tk >= 2))]
  p[, `:=`(has_all = as.numeric(n_all > 0), has_pa = as.numeric(n_pa > 0), has_l1 = as.numeric(n_pa >= 1),
           has_sw = as.numeric(n_sw > 0), has_tk = as.numeric(n_tk > 0))]
  fv <- grep("^dev_|^lag1_|^cen_", names(p), value = TRUE)
  for (v in fv) set(p, which(is.na(p[[v]])), v, 0)
  for (v in grep("_all$|^cen_|_wz$", fv, value = TRUE)) set(p, which(p$has_all == 0), v, 0)
  for (v in grep("_pa$", fv, value = TRUE)) set(p, which(p$has_pa == 0), v, 0)
  for (v in grep("_sw$", fv, value = TRUE)) set(p, which(p$has_sw == 0), v, 0)
  for (v in grep("_tk$", fv, value = TRUE)) set(p, which(p$has_tk == 0), v, 0)
  out <- p[, c(KEY, "px", "pz", "dx", "dz", fv, "has_all", "has_pa", "has_l1", "has_sw", "has_tk",
               "wh1", "wh2", "sw1", "sw2", "tk1", "tk2"), with = FALSE]
  # within-PA champion swing residual (15a)
  r <- swing_tab[, .(game_pk, at_bat_number, pitch_number, batter, r_sw = y - plogis(eta_champ))]
  setorder(r, game_pk, batter, at_bat_number, pitch_number)
  r[, `:=`(pa_sum = cumsum(r_sw) - r_sw, pa_n = seq_len(.N) - 1L), by = .(game_pk, batter, at_bat_number)]
  r[, `:=`(pa_res = pa_sum / (pa_n + 3), has_pr = as.numeric(pa_n > 0))]
  out <- merge(out, r[, c(KEY, "pa_res", "has_pr"), with = FALSE], by = KEY, all.x = TRUE)
  out <- merge(out, pdn[, c(KEY, "has_pdn", "pdn_tun", "pdn_sep"), with = FALSE], by = KEY, all.x = TRUE)
  for (v in c("pa_res", "has_pr", "has_pdn")) set(out, which(is.na(out[[v]])), v, 0)
  for (v in c("pdn_tun", "pdn_sep")) set(out, which(out$has_pdn == 0), v, 0)
  out
}

# Continuous layer inputs that are clamped to the 2023 training range.
cloud_clamp_vars <- function(feat) c(grep("^dev_|^lag1_|^cen_", names(feat), value = TRUE),
                                      "px", "pz", "dx", "dz", "pa_res", "pdn_tun", "pdn_sep")

# Clamp to stored bounds (bounds = NULL: estimate on split != "test" and return them).
cloud_clamp <- function(t, bounds = NULL) {
  vars <- cloud_clamp_vars(t)
  if (is.null(bounds)) {
    bounds <- lapply(setNames(vars, vars), function(v) {
      x <- t[[v]][t$split != "test"]
      h <- if (v %in% c("pdn_tun", "pdn_sep")) t$has_pdn[t$split != "test"] == 1 else rep(TRUE, length(x))
      unname(quantile(x[h], c(.005, .995)))
    })
  }
  for (v in vars) set(t, j = v, value = pmin(pmax(t[[v]], bounds[[v]][1]), bounds[[v]][2]))
  setattr(t, "cloud_bounds", bounds)
  t
}

cloud_terms <- function(stage) {
  te2 <- function(a, b, by, k = 6) sprintf("te(%s, %s, by = %s, k = c(%d, %d))", a, b, by, k, k)
  ti2 <- function(a, b, by) sprintf("ti(%s, %s, by = %s, k = c(5, 5))", a, b, by)
  if (stage == "whiff") return("wh1 + wh2 + sw1 + sw2 + tk1 + tk2")
  c(te2("dev_px_pa", "dev_pz_pa", "has_pa"), te2("dev_dx_pa", "dev_dz_pa", "has_pa"),
    te2("dev_px_all", "dev_pz_all", "has_all"), te2("dev_dx_all", "dev_dz_all", "has_all"),
    "s(dev_velo_pa, by = has_pa, k = 8)", "s(dev_velo_all, by = has_all, k = 8)",
    te2("lag1_px", "lag1_pz", "has_l1"), te2("lag1_dx", "lag1_dz", "has_l1"),
    te2("cen_px", "cen_pz", "has_all"), ti2("px", "dev_px_all", "has_all"), ti2("pz", "dev_pz_all", "has_all"),
    ti2("px", "dev_pz_all", "has_all"), ti2("pz", "dev_px_all", "has_all"),
    ti2("dx", "dev_dx_all", "has_all"), ti2("dz", "dev_dz_all", "has_all"),
    te2("dev_px_sw", "dev_pz_sw", "has_sw"), te2("dev_px_tk", "dev_pz_tk", "has_tk"),
    te2("dev_px_wz", "dev_pz_wz", "has_all"), te2("dev_dx_wz", "dev_dz_wz", "has_all"),
    "s(pa_res, by = has_pr, k = 8)", te2("pdn_tun", "pdn_sep", "has_pdn"))
}
