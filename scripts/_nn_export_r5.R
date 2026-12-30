# _nn_export_r5.R
# Probe inputs for the leak-free swing stack r5 (standard since 2026-12-31).
# Same layout as 09a, two differences:
#   tokens: normalized height (pzn) uses batter-season median zone bounds
#           (pitches_zfix.rds), so the network cannot read the per-pitch zone
#           value that depends on whether the batter swung;
#   swing target: eta_G / eta_champ from final_tab_swing_r5.rds.
# The contact target is the r3 stack, copied from nn_probe_r4 (unchanged).
# No fitting. ~3 min.
library(data.table)
source("R/trajectory.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/champion.R")

OUT <- "data/processed/nn_probe_r5"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
KEY <- CHAMPION$key

d <- readRDS("data/processed/pitches_zfix.rds")
d <- d[pa_complete == TRUE & has_physics == TRUE]
setorder(d, game_pk, at_bat_number, pitch_number)
pos <- decision_position(d, champion_tau(d, "swing"))
sgn <- fifelse(d$stand == "L", 1, -1)
tok <- d[, .(game_pk, at_bat_number, pitch_number, game_year, batter, pitcher,
             same_hand = as.integer(stand == p_throws), pitch_type,
             velo = release_speed, pfx_x = 12 * pfx_x * sgn, pfx_z = 12 * pfx_z,
             px = 12 * plate_x * sgn, pz = 12 * plate_z, pzn = plate_z_norm,
             dx = 12 * pos$x * sgn, dz = 12 * pos$z, balls, strikes,
             outs = outs_when_up, on1 = as.integer(!is.na(on_1b)), on2 = as.integer(!is.na(on_2b)),
             on3 = as.integer(!is.na(on_3b)), score_diff = bat_score - fld_score, inning,
             bottom = as.integer(inning_topbot == "Bot"),
             out = fcase(is_bunt, 5L, is_ball, 0L, is_called_strike, 1L, is_whiff, 2L,
                         is_foul, 3L, is_inplay, 4L, default = 5L))]
stopifnot(!anyNA(tok[, .(velo, pfx_x, pfx_z, px, pz, dx, dz, outs, score_diff, inning, bottom)]))
tok[is.na(pzn), pzn := 0.5]
old <- fread("data/processed/nn_probe_r4/pitches.csv", select = c(KEY, "pzn", "px"))
chk <- merge(tok[, c(KEY, "pzn", "px"), with = FALSE], old, by = KEY, suffixes = c("", "_old"))
stopifnot(nrow(chk) == nrow(tok), nrow(old) == nrow(tok), max(abs(chk$px - chk$px_old)) < 1e-6)
cat(sprintf("tokens: %d | pzn vs old: cor %.4f, mean |diff| %.4f\n", nrow(tok),
            cor(chk$pzn, chk$pzn_old), mean(abs(chk$pzn - chk$pzn_old))))
if (!file.exists(file.path(OUT, "pitches.csv"))) fwrite(tok, file.path(OUT, "pitches.csv"))
ids <- unique(d[, c(KEY, "batter", "pitcher"), with = FALSE])
rm(d, tok, old, chk); invisible(gc())

t <- readRDS("models/champion/final_tab_swing_r5.rds")
t <- t[, c(KEY, "split", "y", "eta_G", "eta_champ"), with = FALSE]
out <- merge(t, ids, by = KEY)
stopifnot(nrow(out) == nrow(t))
te <- out[split == "test"]
ll <- function(y, e) -mean(y * plogis(e, log.p = TRUE) + (1 - y) * plogis(-e, log.p = TRUE))
cat(sprintf("swing: %d rows | 2024 ll eta_G %.6f, champion %.6f\n", nrow(out),
            ll(te$y, te$eta_G), ll(te$y, te$eta_champ)))
stopifnot(abs(ll(te$y, te$eta_champ) - 0.429546) < 5e-6)
fwrite(out, file.path(OUT, "target_swing.csv"))
file.copy("data/processed/nn_probe_r4/target_whiff.csv", file.path(OUT, "target_whiff.csv"), overwrite = TRUE)
cat("Done.\n")
