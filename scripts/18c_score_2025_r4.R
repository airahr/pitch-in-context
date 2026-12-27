# 18c_score_2025_r4.R
# One scoring of the swing stack r4 candidate on 2025 (user-approved fifth read
# of 2025, 2026-12-27). Nothing is fitted or re-estimated on 2025.
# Chain, all frozen at 2023: round-2 score on 2025 (eta25_swing_r2.rds, from 14a)
#   -> repair layer 3 (13f, models/repair/swing_repair3_<group>) -> batter layer
#   (13f, swing_bpt3) -> fit_swing_r4 on the r3 2025 table with the new offset.
# Before 2025 is touched, the same prediction functions are run on 2024 rows and
# must reproduce the stored 13f scores (max |diff| < 1e-6).
# Reported: r4 vs r3 full stack, baseline r4 vs r3, sequence effect of each
# (game + two-way CI), log losses. Contact is unchanged (13f kept no block).
# Output: output/tables/fresh2025_r4.csv, models/champion/final_tab25_swing_r4.rds,
# models/champion/eta25_swing_r4.rds. Runtime: ~30 min.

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
BASE_CLAMP <- c("plate_x", "plate_z_norm", "plate_x_arm", "pfx_x_arm", "pfx_z",
                "release_speed", "proj_x", "proj_z_norm", "proj_x_arm",
                "late_x_arm", "late_z", "plate_z_abs")
llv <- function(y, e) log1p(exp(e)) - y * e
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}

# link prediction of repair layer 3 for the rows of nd (offset column eta_B = round-2 score)
pred_layer3 <- function(m23, nd) {
  res <- parallel::mclapply(sort(unique(nd$hand_group)), function(g) {
    fit <- readRDS(paste0("models/repair/swing_repair3_", g, ".rds"))
    tr  <- droplevels(m23[hand_group == g])
    idx <- which(nd$hand_group == g)
    x <- copy(nd[idx])
    for (v in intersect(all.vars(formula(fit)), names(x))) if (is.factor(tr[[v]])) {
      lv <- levels(tr[[v]]); z <- as.character(x[[v]])
      z[!z %in% lv] <- names(which.max(table(tr[[v]])))
      set(x, j = v, value = factor(z, levels = lv))
    }
    list(idx = idx, eta = as.numeric(predict(fit, x, type = "link")))
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error")
  if (any(bad)) stop(res[[which(bad)[1]]])
  eta <- rep(NA_real_, nrow(nd))
  for (r in res) eta[r$idx] <- r$eta
  stopifnot(!anyNA(eta)); eta
}
chain3 <- function(m, nd) {
  x <- copy(nd)
  r3 <- pred_layer3(m[game_year == 2023], x)
  x[, eta_R := r3]
  fit <- readRDS("models/repair/swing_bpt3.rds")
  tr  <- droplevels(m[split != "test"])
  g   <- predict_with_unseen(fit, tr, x, re_vars = c("batter_f", "batter_pt"), type = "link")
  list(r3 = r3, g = as.numeric(g))
}

## 2023-24 features exactly as in 13f
d2324 <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d2324, stage = "swing"); rm(d2324)
m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
set_projection(m, pmax(m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m$vy0, m$ay), 0))
b3 <- readRDS("data/processed/swing_baseline_repair3_eta.rds")
m <- merge(m, b3[, .(game_pk, at_bat_number, pitch_number, eta_B, s_r3 = eta_R, s_g3 = eta_G)], by = KEY)
stopifnot(nrow(m) == nrow(b3)); rm(b3)
m[, plate_z_abs := plate_z]; clamp_cols(m, "plate_z_abs")
m[, count_state := factor(count_state)]
m[, `:=`(batter_f = factor(batter), batter_pt = factor(paste(batter, pitch_type, sep = "_")))]

set.seed(7)
chk <- m[split == "test"][game_pk %in% sample(unique(game_pk), 400)]
ch  <- chain3(m, chk)
dmax <- c(max(abs(ch$r3 - chk$s_r3)), max(abs(ch$g - chk$s_g3)))
cat(sprintf("chain check on %d rows of 2024: max |diff| r3 score %.2e, eta_G %.2e\n", nrow(chk), dmax[1], dmax[2]))
if (any(dmax > 1e-6)) stop("prediction chain does not reproduce the stored 2024 scores")
rm(chk, ch); invisible(gc())

## 2025 features (14a's prep), training bounds only
m25 <- prepare_swing_data(load_season(2025), stage = "swing", ref_year = 2025)
m25[, plate_x_raw := plate_x]
m25[, plate_x_arm := arm(plate_x, p_throws)]
m25[, hand_group  := paste0(stand, "_", p_throws)]
m25 <- m25[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
add_projected_location(m25, pmax(m25$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m25$vy0, m25$ay), 0))
m25[, late_x := plate_x_raw - proj_x]
m25[, `:=`(late_x_arm = arm(late_x, p_throws), proj_x_arm = arm(proj_x, p_throws))]
m25[, plate_z_abs := plate_z]
for (v in BASE_CLAMP) {
  b <- range(m[game_year == 2023][[v]], na.rm = TRUE)
  set(m25, j = v, value = pmin(pmax(m25[[v]], b[1]), b[2]))
}
m25[, count_state := factor(count_state)]
m25[, `:=`(batter_f = factor(batter), batter_pt = factor(paste(batter, pitch_type, sep = "_")))]
e25 <- readRDS("models/champion/eta25_swing_r2.rds")
n0 <- nrow(m25)
m25 <- merge(m25, e25[, .(game_pk, at_bat_number, pitch_number, eta_B = eta_R2, eta_G_r3 = eta_G, y_e = y)], by = KEY)
stopifnot(nrow(m25) == nrow(e25), nrow(m25) == n0, all(m25$y == m25$y_e)); rm(e25)
c25 <- chain3(m, m25)
m25[, `:=`(eta_R3 = c25$r3, eta_G_r4 = c25$g)]
saveRDS(m25[, c(KEY, "y", "batter", "pitcher", "eta_B", "eta_R3", "eta_G_r4", "eta_G_r3"), with = FALSE],
        "models/champion/eta25_swing_r4.rds")
rm(m); invisible(gc())

## r4 fit on the r3 2025 table with the new offset
t <- readRDS("models/champion/final_tab25_swing_r3.rds")
n0 <- nrow(t)
t <- merge(t, m25[, c(KEY, "eta_G_r3", "eta_G_r4"), with = FALSE], by = KEY)
cat(sprintf("2025 table rows %d of %d | max |stored eta_G - r3 eta_G| %.2e\n", nrow(t), n0, max(abs(t$eta_G - t$eta_G_r3))))
stopifnot(nrow(t) == n0, max(abs(t$eta_G - t$eta_G_r3)) < 1e-9)
rm(m25); invisible(gc())
setnames(t, "eta_champ", "eta_champ_r3")
t[, `:=`(eta = eta_G_r4, eta_G = eta_G_r4)]
t[, eta_champ := as.numeric(predict(readRDS("models/champion/fit_swing_r4.rds"), t, type = "link"))]
saveRDS(t, "models/champion/final_tab25_swing_r4.rds")

RES <- list()
cmp <- function(a, b, what) {
  dv <- llv(t$y, t[[a]]) - llv(t$y, t[[b]])
  bg <- bootstrap_ll_diff(t$y, plogis(t[[a]]), plogis(t[[b]]), t$game_pk)
  tw <- pigeon_ci(dv, t$batter, t$pitcher)
  cat(sprintf("[swing] 2025 %-26s %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n", what, mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  RES[[length(RES) + 1]] <<- data.table(what = what, n = nrow(t), diff = mean(dv), game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
}
cmp("eta_champ", "eta_champ_r3", "r4 vs r3 (full stack)")
cmp("eta_G", "eta_G_r3", "baseline r4 vs r3")
cmp("eta_champ_r3", "eta_G_r3", "r3 sequence effect")
cmp("eta_champ", "eta_G", "r4 sequence effect")
cat(sprintf("[swing] 2025 log loss: baseline r3 %.6f | baseline r4 %.6f | stack r3 %.6f | stack r4 %.6f\n",
            mean(llv(t$y, t$eta_G_r3)), mean(llv(t$y, t$eta_G)), mean(llv(t$y, t$eta_champ_r3)), mean(llv(t$y, t$eta_champ))))
fwrite(rbindlist(RES), "output/tables/fresh2025_r4.csv")
cat("Done.\n")
