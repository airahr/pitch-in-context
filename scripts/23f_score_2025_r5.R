# 23f_score_2025_r5.R
# What: one scoring of the leak-free swing stack r5 on 2025 (user-approved sixth read
#   of 2025, 2026-12-31). Nothing is fitted or re-estimated on 2025.
# Why: the r2-r4 swing numbers on 2025 contain the zone-bound leak (per-pitch sz_top /
#   sz_bot depend on the swing decision); r5 uses batter-season median bounds.
# Chain, all frozen at 2023 (models from 23a-23e):
#   F (models/distbase_z) -> repair 1, 2, 3 (models/repair_z) -> batter layer bpt3
#   -> champion without layer (fit_swing_r5base, for the running PA residual)
#   -> joint champion + layer (fit_swing_r5).
# 2025 table = the r4 2025 table with three things replaced, exactly as 23e did for
#   2023-24: baseline offset, remembered-pitch height (median bounds), pa_res.
# Before 2025 is touched, the same functions are run on 2024 rows and must reproduce
#   the stored scores (baseline chain < 1e-6; table part: log loss within 1e-5).
# Output: output/tables/fresh2025_r5.csv, models/champion/final_tab25_swing_r5.rds,
#   eta25_swing_r5.rds, r5_bounds_swing.rds, r5_layer_bounds_swing.rds. Runtime ~40 min.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/season_pipeline.R")

CORES <- 4
KEY   <- c("game_pk", "at_bat_number", "pitch_number")
D_FT  <- 28.75
CLAMP <- c("plate_x", "plate_z_norm", "plate_x_arm", "pfx_x_arm", "pfx_z",
           "release_speed", "proj_x", "proj_z_norm", "proj_x_arm",
           "late_x_arm", "late_z", "plate_z_abs")
LOC   <- c("swungz", "swungc")
llv <- function(y, e) log1p(exp(e)) - y * e
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
add_repair_cols <- function(m) {
  m[, pitch_grp := factor(fifelse(pitch_type %in% c("FF", "SI", "FC"), "FB",
                          fifelse(pitch_type %in% c("SL", "CU", "ST", "KC", "SV"), "BR", "OS")))]
  m[, `:=`(strikes_f = factor(strikes), count_pt = factor(paste(count_state, pitch_type)),
           outs_f = factor(outs_when_up), on1 = as.integer(!is.na(on_1b)), on2 = as.integer(!is.na(on_2b)),
           on3 = as.integer(!is.na(on_3b)), score_diff = pmin(pmax(bat_score - fld_score, -6), 6),
           inn = pmin(inning, 10), bottom = as.integer(inning_topbot == "Bot"))]
  m[, `:=`(batter_f = factor(batter), batter_pt = factor(paste(batter, pitch_type, sep = "_")))]
  invisible(m)
}
pred_F <- function(m23, nd) {
  res <- parallel::mclapply(sort(unique(nd$hand_group)), function(g) {
    fit <- readRDS(paste0("models/distbase_z/swing_F_", g, ".rds"))
    idx <- which(nd$hand_group == g)
    list(idx = idx, eta = as.numeric(predict_with_unseen(fit, droplevels(m23[hand_group == g]), nd[idx], RE3, type = "link")))
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error"); if (any(bad)) stop(res[[which(bad)[1]]])
  eta <- rep(NA_real_, nrow(nd)); for (r in res) eta[r$idx] <- r$eta
  stopifnot(!anyNA(eta)); eta
}
pred_layer <- function(m23, nd, prefix) {
  res <- parallel::mclapply(sort(unique(nd$hand_group)), function(g) {
    fit <- readRDS(paste0(prefix, "_", g, ".rds"))
    tr  <- droplevels(m23[hand_group == g])
    idx <- which(nd$hand_group == g)
    re  <- intersect("count_pt", all.vars(formula(fit)))
    eta <- if (length(re)) predict_with_unseen(fit, tr, nd[idx], re_vars = re, type = "link") else {
      x <- copy(nd[idx])
      for (v in intersect(all.vars(formula(fit)), names(x))) if (is.factor(tr[[v]])) {
        lv <- levels(tr[[v]]); z <- as.character(x[[v]])
        z[!z %in% lv] <- names(which.max(table(tr[[v]])))
        set(x, j = v, value = factor(z, levels = lv))
      }
      as.numeric(predict(fit, x, type = "link"))
    }
    list(idx = idx, eta = as.numeric(eta))
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error"); if (any(bad)) stop(res[[which(bad)[1]]])
  eta <- rep(NA_real_, nrow(nd)); for (r in res) eta[r$idx] <- r$eta
  stopifnot(!anyNA(eta)); eta
}
# repair 1 -> 2 -> 3 -> batter layer; nd needs eta_F
chain <- function(m, nd) {
  m23 <- m[game_year == 2023]; x <- copy(nd)
  x[, eta_B := eta_F]; r1 <- pred_layer(m23, x, "models/repair_z/swing_repair")
  x[, eta_B := r1];    r2 <- pred_layer(m23, x, "models/repair_z/swing_repair2")
  x[, eta_B := r2];    r3 <- pred_layer(m23, x, "models/repair_z/swing_repair3")
  x[, eta_R := r3]
  g <- predict_with_unseen(readRDS("models/repair_z/swing_bpt3.rds"), droplevels(m[split != "test"]), x,
                           re_vars = c("batter_f", "batter_pt"), type = "link")
  list(r1 = r1, r2 = r2, r3 = r3, g = as.numeric(g))
}

## ---- 2023-24 features exactly as in 23a-23d ----
d <- readRDS("data/processed/pitches_zfix.rds")
m0 <- prepare_swing_features(d, stage = "swing"); rm(d)
m0 <- m0[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
set_projection(m0, pmax(m0$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m0$vy0, m0$ay), 0))
bF <- readRDS("data/processed/swing_baseline_dist_z_eta.rds")
m0 <- merge(m0, bF[, .(game_pk, at_bat_number, pitch_number, eta_F = eta_B)], by = KEY)
stopifnot(nrow(m0) == nrow(bF)); rm(bF)

set.seed(7)
g_chk <- sample(unique(m0[split == "test", game_pk]), 400)
chk <- m0[game_pk %in% g_chk]
dF <- max(abs(pred_F(m0[game_year == 2023], chk) - chk$eta_F))
cat(sprintf("F check on %d rows of 2024: max |diff| %.2e\n", nrow(chk), dF))
if (dF > 1e-6) stop("F prediction does not reproduce the stored 2024 scores")

m <- copy(m0)
m[, count_state := factor(count_state)]
m <- m[count_state %in% m[split == "train", .N, by = count_state][N >= 50, count_state]]
m[, count_state := droplevels(count_state)]
add_repair_cols(m)
m[, plate_z_abs := plate_z]; clamp_cols(m, "plate_z_abs")
for (f in c("repair_z", "repair2_z", "repair3_z")) {
  b <- readRDS(sprintf("data/processed/swing_baseline_%s_eta.rds", f))
  nm <- paste0("s_", f)
  m <- merge(m, setnames(b[, c(KEY, "eta_R", "eta_G"), with = FALSE], c("eta_R", "eta_G"), c(nm, paste0("g_", f))), by = KEY)
  stopifnot(nrow(m) == nrow(b)); rm(b)
}
chk <- m[game_pk %in% g_chk]
ch  <- chain(m, chk)
dmax <- c(max(abs(ch$r1 - chk$s_repair_z)), max(abs(ch$r2 - chk$s_repair2_z)),
          max(abs(ch$r3 - chk$s_repair3_z)), max(abs(ch$g - chk$g_repair3_z)))
cat(sprintf("chain check on %d rows of 2024: max |diff| r1 %.2e, r2 %.2e, r3 %.2e, eta_G %.2e\n",
            nrow(chk), dmax[1], dmax[2], dmax[3], dmax[4]))
if (any(dmax > 1e-6)) stop("prediction chain does not reproduce the stored 2024 scores")
rm(chk, ch); invisible(gc())

## ---- 2025 features: median zone bounds, training clamp bounds only ----
d25 <- load_season(2025)
d25[, `:=`(top_raw = sz_top, bot_raw = sz_bot)]
d25[, c("sz_top", "sz_bot") := .(median(sz_top, na.rm = TRUE), median(sz_bot, na.rm = TRUE)), by = batter]
d25[is.na(top_raw) | is.na(bot_raw), c("sz_top", "sz_bot") := NA_real_]
d25[, plate_z_norm := (plate_z - sz_bot) / (sz_top - sz_bot)]
z25 <- d25[, c(KEY, "sz_top", "sz_bot"), with = FALSE]; setnames(z25, c("sz_top", "sz_bot"), c("top_z", "bot_z"))
m25 <- prepare_swing_data(d25, stage = "swing", ref_year = 2025); rm(d25)
m25[, plate_x_raw := plate_x]
m25[, plate_x_arm := arm(plate_x, p_throws)]
m25[, pitcher_pt  := factor(paste(pitcher, pitch_type, sep = "_"))]
m25[, hand_group  := paste0(stand, "_", p_throws)]
m25 <- m25[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
add_projected_location(m25, pmax(m25$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m25$vy0, m25$ay), 0))
m25[, late_x := plate_x_raw - proj_x]
m25[, `:=`(late_x_arm = arm(late_x, p_throws), proj_x_arm = arm(proj_x, p_throws))]
m25[, plate_z_abs := plate_z]
m23a <- m0[game_year == 2023]; m23a[, plate_z_abs := m[game_year == 2023][m23a, on = KEY, plate_z_abs]]
for (v in CLAMP) {
  b <- range((if (v == "plate_z_abs") m[game_year == 2023] else m23a)[[v]], na.rm = TRUE)
  set(m25, j = v, value = pmin(pmax(m25[[v]], b[1]), b[2]))
}
m25[, eta_F := pred_F(m23a, m25)]
rm(m0, m23a); invisible(gc())
m25[, count_state := factor(count_state)]
add_repair_cols(m25)
cat(sprintf("2025 rows %d | counts unseen in training %.3f%%\n", nrow(m25),
            100 * mean(!as.character(m25$count_state) %in% levels(m$count_state))))
c25 <- chain(m, m25)
m25[, `:=`(eta_R1 = c25$r1, eta_R2 = c25$r2, eta_R3 = c25$r3, eta_G_z = c25$g)]
saveRDS(m25[, c(KEY, "y", "batter", "pitcher", "eta_F", "eta_R1", "eta_R2", "eta_R3", "eta_G_z"), with = FALSE],
        "models/champion/eta25_swing_r5.rds")
e25 <- m25[, c(KEY, "y", "eta_G_z"), with = FALSE]; setnames(e25, "y", "y_e")
rm(m, m25, c25); invisible(gc())

## ---- table part: r4 table -> r5 table (same steps as 23e) ----
source("R/champion.R"); source("R/seencloud.R")
T5 <- readRDS("models/champion/final_tab_swing_r5.rds")
trn <- T5$split != "test"
bnd <- lapply(setNames(LOC, paste0("nn_mzn_", LOC)), function(o) range(T5[[paste0("nn_mzn_", o)]][trn & T5[[paste0("has_nn_", o)]] == 1]))
bnd$pa_res <- range(T5$pa_res[trn])
b_ch <- readRDS("models/champion/final_bounds_swing.rds"); for (o in LOC) b_ch[[paste0("nn_mzn_", o)]] <- bnd[[paste0("nn_mzn_", o)]]
saveRDS(b_ch, "models/champion/r5_bounds_swing.rds")
b_ly <- readRDS("models/champion/r3_bounds_swing.rds"); b_ly$pa_res <- bnd$pa_res
saveRDS(b_ly, "models/champion/r5_layer_bounds_swing.rds")
ref24 <- T5[split == "test", c(KEY, "eta_champ", "eta_c0", "eta_G"), with = FALSE]
setnames(ref24, c("eta_champ", "eta_c0", "eta_G"), c("ref_champ", "ref_c0", "ref_G"))
rm(T5); invisible(gc())
fit0 <- readRDS("models/champion/fit_swing_r5base.rds")
fit1 <- readRDS("models/champion/fit_swing_r5.rds")

# t: an r4 table with top_z, bot_z and the new offset eta_G_z; returns it as an r5 table
to_r5 <- function(t) {
  setnames(t, c("eta_G", "eta_champ"), c("eta_G_r4", "eta_champ_r4"))
  t[, `:=`(eta = eta_G_z, eta_G = eta_G_z)]
  for (o in LOC) {
    h <- paste0("has_nn_", o); mz <- paste0("nn_mzn_", o); q <- bnd[[mz]]
    v <- fifelse(t[[h]] == 1, (t$plate_z - t[[paste0("nn_dzp_", o)]] / 12 - t$bot_z) / (t$top_z - t$bot_z), 0)
    set(t, j = mz, value = fifelse(t[[h]] == 1, pmin(pmax(v, q[1]), q[2]), 0))
  }
  t[, eta_c0 := as.numeric(predict(fit0, t, type = "link"))]
  setorder(t, game_pk, batter, at_bat_number, pitch_number)
  t[, r_sw := y - plogis(eta_c0)]
  t[, `:=`(pa_sum = cumsum(r_sw) - r_sw, pa_n = seq_len(.N) - 1L), by = .(game_pk, batter, at_bat_number)]
  t[, `:=`(pa_res = pmin(pmax(pa_sum / (pa_n + 3), bnd$pa_res[1]), bnd$pa_res[2]), has_pr = as.numeric(pa_n > 0))]
  t[, c("r_sw", "pa_sum", "pa_n") := NULL]
  t[, eta_champ := as.numeric(predict(fit1, t, type = "link"))]
  t
}

## check on 2024: r4 table rows -> r5 must match the stored r5 table
t24 <- readRDS("models/champion/final_tab_swing_r4.rds")[split == "test"]
z <- readRDS("data/processed/pitches_zfix.rds")[, c(KEY, "sz_top", "sz_bot"), with = FALSE]
setnames(z, c("sz_top", "sz_bot"), c("top_z", "bot_z"))
t24 <- merge(t24, z, by = KEY); rm(z)
t24 <- merge(t24, ref24, by = KEY); t24[, eta_G_z := ref_G]
t24 <- to_r5(t24)
l_new <- mean(llv(t24$y, t24$eta_champ)); l_ref <- mean(llv(t24$y, t24$ref_champ))
cat(sprintf("table check on %d rows of 2024: max |diff| eta_champ %.2e, mean |diff| %.2e | log loss %.6f vs stored %.6f\n",
            nrow(t24), max(abs(t24$eta_champ - t24$ref_champ)), mean(abs(t24$eta_champ - t24$ref_champ)), l_new, l_ref))
if (abs(l_new - l_ref) > 1e-5) stop("table conversion does not reproduce the stored 2024 r5 scores")
rm(t24, ref24); invisible(gc())

## ---- 2025 ----
t <- readRDS("models/champion/final_tab25_swing_r4.rds"); n0 <- nrow(t)
t <- merge(t, e25, by = KEY); t <- merge(t, z25, by = KEY)
cat(sprintf("2025 table rows %d of %d\n", nrow(t), n0))
stopifnot(nrow(t) == n0, all(t$y == t$y_e), !anyNA(t$top_z))
t <- to_r5(t)
saveRDS(t, "models/champion/final_tab25_swing_r5.rds")

RES <- list()
cmp <- function(a, b, what) {
  dv <- llv(t$y, t[[a]]) - llv(t$y, t[[b]])
  bg <- bootstrap_ll_diff(t$y, plogis(t[[a]]), plogis(t[[b]]), t$game_pk)
  tw <- pigeon_ci(dv, t$batter, t$pitcher)
  cat(sprintf("[swing] 2025 %-34s %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n", what, mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  RES[[length(RES) + 1]] <<- data.table(what = what, n = nrow(t), diff = mean(dv), game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
}
cmp("eta_champ", "eta_G", "r5 sequence effect (leak-free)")
cmp("eta_c0", "eta_G", "r5 champion only, no layer")
cmp("eta_champ", "eta_c0", "r5 layer on top of champion")
cmp("eta_champ_r4", "eta_G_r4", "r4 sequence effect (leaky base)")
cmp("eta_G", "eta_G_r4", "baseline r5 vs r4")
cmp("eta_champ", "eta_champ_r4", "stack r5 vs r4")
cat(sprintf("[swing] 2025 log loss: baseline r4 %.6f | baseline r5 %.6f | stack r4 %.6f | stack r5 %.6f\n",
            mean(llv(t$y, t$eta_G_r4)), mean(llv(t$y, t$eta_G)), mean(llv(t$y, t$eta_champ_r4)), mean(llv(t$y, t$eta_champ))))
fwrite(rbindlist(RES), "output/tables/fresh2025_r5.csv")
cat("Done.\n")
