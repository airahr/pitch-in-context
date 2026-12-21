# 09a_nn_export.R
# Export for the neural residual probe (09b_nn_probe.py).
#
# Question of 09: the frozen champion summarises the earlier pitches by hand
# (previous pitch, nearest remembered pitch per class, their vectors). Does a
# sequence network that sees the RAW earlier pitches find anything on top of
# it? This script only writes the inputs:
#   data/processed/nn_probe/pitches.csv   every tracked 2023-24 pitch (the tokens)
#   data/processed/nn_probe/target_<stage>.csv   modelled pitches: y, split,
#       baseline eta_G, frozen-champion logit, batter, pitcher
# No fitting (one predict per stage). ~5 min.

library(data.table)
library(mgcv)
source("R/trajectory.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/champion.R")

dir.create("data/processed/nn_probe", showWarnings = FALSE, recursive = TRUE)
KEY <- CHAMPION$key

d <- readRDS("data/processed/pitches.rds")
d <- d[pa_complete == TRUE & has_physics == TRUE]
setorder(d, game_pk, at_bat_number, pitch_number)
pos <- decision_position(d, champion_tau(d, "swing"))    # y = 28.75 ft plane
sgn <- fifelse(d$stand == "L", 1, -1)                    # x positive = toward the batter
tok <- d[, .(game_pk, at_bat_number, pitch_number, game_year, batter, pitcher,
             same_hand = as.integer(stand == p_throws), pitch_type,
             velo = release_speed, pfx_x = 12 * pfx_x * sgn, pfx_z = 12 * pfx_z,
             px = 12 * plate_x * sgn, pz = 12 * plate_z, pzn = plate_z_norm,
             dx = 12 * pos$x * sgn, dz = 12 * pos$z, balls, strikes,
             # game situation (not in any model yet; probe input only)
             outs = outs_when_up, on1 = as.integer(!is.na(on_1b)), on2 = as.integer(!is.na(on_2b)),
             on3 = as.integer(!is.na(on_3b)), score_diff = bat_score - fld_score, inning,
             bottom = as.integer(inning_topbot == "Bot"),
             out = fcase(is_bunt, 5L, is_ball, 0L, is_called_strike, 1L, is_whiff, 2L,
                         is_foul, 3L, is_inplay, 4L, default = 5L))]
stopifnot(!anyNA(tok[, .(velo, pfx_x, pfx_z, px, pz, dx, dz, outs, score_diff, inning, bottom)]))
tok[is.na(pzn), pzn := 0.5]
fwrite(tok, "data/processed/nn_probe/pitches.csv")
cat("tokens:", nrow(tok), "\n")
ids <- unique(d[, c(KEY, "batter", "pitcher"), with = FALSE])
rm(d, tok); invisible(gc())

for (stage in c("swing", "whiff")) {
  t <- readRDS(sprintf("models/champion/final_tab_%s.rds", stage))
  t[, eta_champ := as.numeric(predict(champion_fit(stage, "v0"), t, type = "link"))]
  out <- merge(t[, c(KEY, "split", "y", "eta_G", "eta_champ"), with = FALSE], ids, by = KEY)
  stopifnot(nrow(out) == nrow(t))
  te <- out[split == "test"]
  ll <- function(y, e) -mean(y * plogis(e, log.p = TRUE) + (1 - y) * plogis(-e, log.p = TRUE))
  cat(sprintf("%s: %d rows | 2024 ll eta_G %.6f, champion %.6f\n", stage, nrow(out),
              ll(te$y, te$eta_G), ll(te$y, te$eta_champ)))
  fwrite(out, sprintf("data/processed/nn_probe/target_%s.csv", stage))
  rm(t, out); invisible(gc())
}
cat("Done.\n")
