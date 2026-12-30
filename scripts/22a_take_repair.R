# 22a_take_repair.R
# Baseline repair for the take stage (called strike vs ball on pitches not
# swung at). Swing and contact baselines were repaired in 13a/13c/13f; the take
# baseline is still T3 from 05a: a plate-location surface by three count
# groups, catcher random effect, additive velocity / movement / pitch type.
# The swing repairs found the absolute height missing (only zone-normalised
# height was used) and count / pitch-type x location structure missing. This
# script asks the same of the umpire's call, as offset layers on the T3 score:
#   abs_height  absolute height next to zone-normalised height
#   count_loc   plate-location surface by number of strikes and by number of balls
#   grp_loc     plate-location surface by pitch group (FB / BR / OS)
#   loc_move    location x movement (how the ball crosses the plate)
#   loc_velo    location x velocity
#   situation   outs, runners, score difference, inning, home
# Protocol as 13c: forward selection on 2023 (fit on the selection half, judge
# on valid, keep a block when the game-bootstrap CI excludes 0), final fit on
# all 2023, one 2024 score. No 2025 read. The kept blocks are then refit on top
# of the umpire-memory score (eta_best of 05d) to see what survives there.
# Output: data/processed/take_baseline_repair_eta.rds
#   eta_B = T3, eta_R = repaired T3, eta_U = T3 + umpire memory, eta_UR = repaired on top of eta_U
# Runtime: ~1 h. SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
CORES <- 4
KEY   <- c("game_pk", "at_bat_number", "pitch_number")
dir.create("models/repair", showWarnings = FALSE, recursive = TRUE)
OUT <- sprintf("data/processed/take_baseline_repair_eta%s.rds", sfx)

BLOCKS <- list(
  abs_height = "te(plate_z_abs, plate_z_norm, k = c(6, 6))",
  count_loc  = "te(plate_x, plate_z_norm, by = strikes_f, k = c(7, 7)) + te(plate_x, plate_z_norm, by = balls_f, k = c(6, 6))",
  grp_loc    = "te(plate_x, plate_z_norm, by = pitch_grp, k = c(6, 6))",
  loc_move   = "ti(plate_z_norm, pfx_z, k = c(6, 5)) + ti(plate_x_arm, pfx_x_arm, k = c(6, 5)) + ti(plate_x, pfx_z, k = c(6, 5)) + ti(plate_z_norm, pfx_x_arm, k = c(6, 5))",
  loc_velo   = "ti(plate_z_norm, release_speed, k = c(6, 5)) + ti(plate_x, release_speed, k = c(6, 5))",
  situation  = "outs_f + on1 + on2 + on3 + s(score_diff, k = 6) + s(inn, k = 6) + bottom")
repair_formula <- function(blocks, off)
  as.formula(paste0("y ~ count_state + pitch_type + offset(", off, ")",
                    if (length(blocks)) paste(" +", paste(unlist(BLOCKS[blocks]), collapse = " + ")) else ""))

fit_repair <- function(m, blocks, train_rows, off = "eta_B", save = NULL) {
  f <- repair_formula(blocks, off)
  res <- parallel::mclapply(sort(unique(m$hand_group)), function(g) {
    tr  <- droplevels(m[train_rows & hand_group == g])
    fit <- bam(f, family = binomial, data = tr, discrete = TRUE)
    if (!is.null(save)) saveRDS(fit, paste0(save, "_", g, ".rds"))
    idx <- which(m$hand_group == g)
    nd <- copy(m[idx])
    for (v in intersect(all.vars(f), names(nd))) if (is.factor(tr[[v]])) {
      lv <- levels(tr[[v]]); x <- as.character(nd[[v]])
      x[!x %in% lv] <- names(which.max(table(tr[[v]])))
      set(nd, j = v, value = factor(x, levels = lv))
    }
    list(idx = idx, eta = as.numeric(predict(fit, nd, type = "link")))
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error")
  if (any(bad)) stop(res[[which(bad)[1]]])
  eta <- rep(NA_real_, nrow(m))
  for (r in res) eta[r$idx] <- r$eta
  stopifnot(!anyNA(eta)); eta
}
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
llv <- function(y, e) log1p(exp(e)) - y * e

if (file.exists(OUT)) { cat("cached\n"); quit(save = "no") }
d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d, stage = "take"); rm(d); invisible(gc())
n0 <- nrow(m)
b1 <- readRDS("data/processed/take_baseline_eta.rds")[, c(KEY, "eta_T3"), with = FALSE]
b2 <- readRDS("data/processed/take_baseline_ump_eta.rds")[, c(KEY, "eta_best"), with = FALSE]
m <- merge(m, b1, by = KEY); m <- merge(m, b2, by = KEY)
setnames(m, c("eta_T3", "eta_best"), c("eta_B", "eta_U"))
cat("rows: prepared", n0, "| with T3 score", nrow(m), "\n")
stopifnot(all(c("split", "in_sel", "hand_group", "plate_x_arm", "pfx_x_arm") %in% names(m)))
m[, plate_z_abs := plate_z]; clamp_cols(m, "plate_z_abs")
m[, pitch_grp := factor(fifelse(pitch_type %in% c("FF", "SI", "FC"), "FB",
                        fifelse(pitch_type %in% c("SL", "CU", "ST", "KC", "SV"), "BR", "OS")))]
if (SMOKE) { set.seed(1); m <- m[game_pk %in% sample(unique(game_pk), 300)] }
m[, count_state := factor(count_state)]
m <- m[count_state %in% m[split == "train", .N, by = count_state][N >= 50, count_state]]
m[, count_state := droplevels(count_state)]
m[, `:=`(strikes_f = factor(strikes), balls_f = factor(balls),
         outs_f = factor(outs_when_up), on1 = as.integer(!is.na(on_1b)), on2 = as.integer(!is.na(on_2b)),
         on3 = as.integer(!is.na(on_3b)), score_diff = pmin(pmax(bat_score - fld_score, -6), 6),
         inn = pmin(inning, 10), bottom = as.integer(inning_topbot == "Bot"))]
cat("rows", nrow(m), "| counts", nlevels(m$count_state), "| pitch types", nlevels(m$pitch_type), "\n")
print(m[, .N, by = split])

## 1. forward selection on 2023 valid
va <- m$split == "valid"; kept <- character(0); SEL <- list()
eta_prev <- fit_repair(m, kept, m$in_sel)
b0 <- bootstrap_ll_diff(m$y[va], plogis(eta_prev[va]), plogis(m$eta_B[va]), m$game_pk[va])
cat(sprintf("[take] recalibration only vs T3 (valid): %.6f [%.6f, %.6f]\n", b0[[1]], b0[[2]], b0[[3]]))
for (bl in names(BLOCKS)) {
  t0 <- Sys.time()
  eta_new <- fit_repair(m, c(kept, bl), m$in_sel)
  b <- bootstrap_ll_diff(m$y[va], plogis(eta_new[va]), plogis(eta_prev[va]), m$game_pk[va])
  keep <- b[[3]] < 0
  cat(sprintf("[take] + %-10s (valid, vs previous): %.6f [%.6f, %.6f] -> %s  (%.1f min)\n", bl,
              b[[1]], b[[2]], b[[3]], if (keep) "keep" else "drop", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  SEL[[bl]] <- data.table(block = bl, diff_valid = b[[1]], ci_low = b[[2]], ci_high = b[[3]], kept = keep)
  if (keep) { kept <- c(kept, bl); eta_prev <- eta_new }
}
fwrite(rbindlist(SEL), paste0("output/tables/take_repair_selection", sfx, ".csv"))

## 2. final layer on all 2023, scored once on 2024; same blocks on top of umpire memory
cat("[take] final repair blocks:", paste(kept, collapse = ", "), "\n")
tr23 <- m$game_year == 2023
m[, eta_R  := fit_repair(m, kept, tr23, "eta_B", paste0("models/repair/take_repair", sfx))]
m[, eta_UR := fit_repair(m, kept, tr23, "eta_U", paste0("models/repair/take_repair_ump", sfx))]
te <- m[split == "test"]; FIN <- list()
for (p in list(c("eta_R", "eta_B", "repaired vs T3"), c("eta_UR", "eta_U", "repaired vs T3 + umpire memory"),
               c("eta_U", "eta_B", "umpire memory vs T3"), c("eta_UR", "eta_R", "umpire memory after repair (approx)"))) {
  dv <- llv(te$y, te[[p[1]]]) - llv(te$y, te[[p[2]]])
  bg <- bootstrap_ll_diff(te$y, plogis(te[[p[1]]]), plogis(te[[p[2]]]), te$game_pk)
  tw <- pigeon_ci(dv, te$batter, te$pitcher, if (SMOKE) 200 else 2000)
  cat(sprintf("[take] 2024 %s: %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n", p[3], mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  FIN[[p[3]]] <- data.table(comparison = p[3], n_2024 = nrow(te), diff = mean(dv), game_lo = bg[[2]], game_hi = bg[[3]],
                            twoway_lo = tw[1], twoway_hi = tw[2])
}
cat(sprintf("[take] 2024 log loss: T3 %.6f | repaired %.6f | T3 + umpire %.6f | repaired + umpire %.6f\n",
            mean(llv(te$y, te$eta_B)), mean(llv(te$y, te$eta_R)), mean(llv(te$y, te$eta_U)), mean(llv(te$y, te$eta_UR))))
fwrite(rbindlist(FIN), paste0("output/tables/take_repair_final", sfx, ".csv"))
cat("calibration by count, 2024 (predicted - observed, pp): before | after\n")
print(te[, .(n = .N, before = round(100 * (mean(plogis(eta_B)) - mean(y)), 2),
             after = round(100 * (mean(plogis(eta_R)) - mean(y)), 2)), by = count_state][order(count_state)])
cat("borderline pitches (T3 P(strike) 0.2-0.8) vs the rest, 2024 repaired vs T3:\n")
te[, border := plogis(eta_B) > 0.2 & plogis(eta_B) < 0.8]
print(te[, .(n = .N, diff = mean(llv(y, eta_R) - llv(y, eta_B))), by = border])
saveRDS(m[, c(KEY, "split", "in_sel", "hand_group", "y", "eta_B", "eta_R", "eta_U", "eta_UR"), with = FALSE], OUT)
cat("Done.\n")
