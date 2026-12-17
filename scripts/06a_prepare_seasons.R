# 06a_prepare_seasons.R
# Prepares 2025 (human umpires) and 2026 (ABS challenge system) the same way as
# 2023-2024, and attaches the 2026 ABS challenges. Checks:
#   1. plate_x / plate_z moved to the front of the plate for 2026 (01 does it;
#      the release-point check below should look like 2023-2024's)
#   2. ABS challenges = reviewType "MJ" ("pitch result"): which calls they
#      sit on, how play-level ones map to the last pitch of the PA, duplicates
#   3. which zone rule matches the overturns (ball centre vs ball edge in the
#      ABS zone), and whether Savant's description holds the original call or
#      the call after the challenge
#   4. challenges per game, overturn rate, who challenged
# Writes data/processed/pitches_2025_2026.rds (does not touch pitches.rds).

library(data.table)
RAW_FILES <- c("data/raw/stats_2025.csv", "data/raw/stats_2026.csv")
OUT_FILE  <- "data/processed/pitches_2025_2026.rds"
source("scripts/01_prepare_data.R")      # builds and saves d for 2025-2026
rm(RAW_FILES, OUT_FILE)

cat("\n==== Release-point check by season (inches; front plane after the move) ====\n")
for (yr in sort(unique(d$game_year))) {
  x <- d[game_year == yr & has_physics == TRUE]
  e <- 12 * sqrt((x$x_release_calc - x$release_pos_x)^2 + (x$z_release_calc - x$release_pos_z)^2)
  cat(sprintf("  %d: median %.2f, p99 %.2f\n", yr, median(e, na.rm = TRUE), quantile(e, .99, na.rm = TRUE)))
}

# ---- ABS challenges ------------------------------------------------------------
ch <- fread("data/raw/abs_challenges_2026.csv", colClasses = list(character = c("review.isOverturned")))
setnames(ch, gsub("^review\\.", "", names(ch)))
cat("\nAll reviews by type (top 10):\n"); print(ch[, .N, by = .(level, reviewType)][order(-N)][1:10])
mj <- ch[reviewType == "MJ", .(game_pk, at_bat_number, pitch_number, level, call_code, event_description,
                               overturned = isOverturned == "TRUE", challenger_id = as.integer(player.id))]
cat("\nMJ reviews by level and the call in the feed:\n"); print(mj[, .N, by = .(level, call_code)][order(level, -N)])

last_pitch <- d[game_year == 2026, .(last_pn = max(pitch_number)), by = .(game_pk, at_bat_number)]
mj[last_pitch, on = .(game_pk, at_bat_number), last_pn := i.last_pn]
mj[level == "play", pitch_number := last_pn]
cat("Play-level MJ that found their PA:", mj[level == "play", sum(!is.na(pitch_number))], "of", mj[level == "play", .N], "\n")
dup <- mj[!is.na(pitch_number), .N, by = .(game_pk, at_bat_number, pitch_number)][N > 1]
cat("Pitches with more than one MJ record (pitch- and play-level twice):", nrow(dup), "\n")
mj <- unique(mj[!is.na(pitch_number)][order(level != "pitch")], by = c("game_pk", "at_bat_number", "pitch_number"))

d[, `:=`(challenged = FALSE, overturned = NA, challenger = NA_character_)]
d[mj, on = .(game_pk, at_bat_number, pitch_number),
  `:=`(challenged = TRUE, overturned = i.overturned,
       challenger = fcase(i.challenger_id == batter, "batter", i.challenger_id == pitcher, "pitcher",
                          i.challenger_id == fielder_2, "catcher", default = "other"))]
cat("\nMJ records matched to a Savant pitch:", d[challenged == TRUE, .N], "of", nrow(mj), "\n")
cat("Savant description of challenged pitches:\n")
print(d[challenged == TRUE, .N, by = .(description, overturned)][order(-N)])

# ---- Which zone rule, and original or final call? ---------------------------
# ABS zone: 17 in wide centred on the plate, sz_bot to sz_top (Savant's 2026
# sz_* are the ABS zone), measured at the middle of the plate (plate_*_abs).
R_BALL <- 2.9 / 2 / 12                     # ball radius, ft
h <- 17 / 2 / 12
d[game_year == 2026, `:=`(
  abs_in_centre = abs(plate_x_abs) <= h & plate_z_abs >= sz_bot & plate_z_abs <= sz_top,
  abs_in_edge   = abs(plate_x_abs) <= h + R_BALL & plate_z_abs >= sz_bot - R_BALL & plate_z_abs <= sz_top + R_BALL)]
ct <- d[challenged == TRUE & description %in% c("called_strike", "ball", "blocked_ball")]
ct[, savant_call := fifelse(description == "called_strike", "strike", "ball")]
cat("\nChallenged takes: Savant call x overturned x ABS zone (edge rule)\n")
print(dcast(ct, savant_call + overturned ~ abs_in_edge, fun.aggregate = length, value.var = "game_pk"))
# If Savant keeps the FINAL call, the Savant call agrees with the ABS zone on
# overturned pitches; if it keeps the ORIGINAL call, it disagrees.
for (rule in c("abs_in_centre", "abs_in_edge")) {
  ag <- ct[, .(agree = mean((savant_call == "strike") == get(rule))), by = overturned]
  cat(sprintf("%-14s agreement of Savant call with the ABS zone: overturned %.3f, confirmed %.3f\n",
              rule, ag[overturned == TRUE, agree], ag[overturned == FALSE, agree]))
}
tk <- d[game_year == 2026 & challenged == FALSE & description %in% c("called_strike", "ball", "blocked_ball")]
for (rule in c("abs_in_centre", "abs_in_edge"))
  cat(sprintf("Unchallenged takes, agreement of the umpire's call with %s: %.3f\n", rule,
              tk[, mean((description == "called_strike") == get(rule), na.rm = TRUE)]))

# ---- Volume ----------------------------------------------------------------------
cat("\nChallenges per game:", round(d[challenged == TRUE, .N] / uniqueN(d[game_year == 2026, game_pk]), 2),
    "| overturn rate:", round(d[challenged == TRUE, mean(overturned, na.rm = TRUE)], 3), "\n")
print(d[challenged == TRUE, .(challenges = .N, overturn_rate = round(mean(overturned, na.rm = TRUE), 3)), by = challenger])
cat("Share of 2026 takes challenged:", round(d[game_year == 2026 & (is_called_strike | is_ball), mean(challenged)], 4), "\n")

cat("\n==== Season comparison (regular season, complete PAs) ====\n")
print(d[pa_complete == TRUE, .(pitches = .N, swing_rate = round(mean(is_swing), 4),
                               called_strike_per_take = round(sum(is_called_strike) / sum(is_called_strike | is_ball), 4)),
        by = game_year])

saveRDS(d, OUT_FILE <- "data/processed/pitches_2025_2026.rds")
cat("Saved", nrow(d), "rows to", OUT_FILE, "\n")
cat("Done.\n")
