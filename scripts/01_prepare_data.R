# 01_prepare_data.R
# Reads the raw Baseball Savant CSVs, keeps the needed columns, checks that
# every plate appearance has an unbroken pitch sequence, adds outcome-stage
# labels and trajectory features, and saves one table.
#
# Run from the project root (opening pitch_sequence.Rproj does this).

library(data.table)
source("R/trajectory.R")

# Defaults: the two analysis seasons. 06a sets RAW_FILES / OUT_FILE before
# sourcing this script to process other seasons the same way.
raw_files <- if (exists("RAW_FILES")) RAW_FILES else c("data/raw/stats_2023.csv", "data/raw/stats_2024.csv")
out_file  <- if (exists("OUT_FILE"))  OUT_FILE  else "data/processed/pitches.rds"
dir.create("data/processed", showWarnings = FALSE, recursive = TRUE)

keep_cols <- c(
  # sequence keys
  "game_pk", "game_date", "game_year", "game_type", "at_bat_number", "pitch_number",
  # players
  "pitcher", "batter", "fielder_2", "p_throws", "stand",
  # pitch type and physics
  "pitch_type", "pitch_name", "release_speed", "effective_speed",
  "release_spin_rate", "spin_axis", "release_extension",
  "release_pos_x", "release_pos_y", "release_pos_z",
  "vx0", "vy0", "vz0", "ax", "ay", "az", "pfx_x", "pfx_z",
  "plate_x", "plate_z", "sz_top", "sz_bot", "zone",
  # game state
  "balls", "strikes", "outs_when_up", "inning", "inning_topbot",
  "on_1b", "on_2b", "on_3b", "bat_score", "fld_score",
  # outcome
  "description", "events", "type", "bb_type",
  "launch_speed", "launch_angle", "hc_x", "hc_y",
  "delta_run_exp"
)

read_one <- function(f) {
  header  <- names(fread(f, nrows = 0))
  missing <- setdiff(keep_cols, header)
  if (length(missing)) message(f, ": missing columns -> ", paste(missing, collapse = ", "))
  # Read game_date as text so files saved with different date formats can be combined.
  fread(f, select = intersect(keep_cols, header), na.strings = c("", "NA", "null"),
        colClasses = list(character = "game_date"))
}

d <- rbindlist(lapply(raw_files, read_one), use.names = TRUE, fill = TRUE)

# Dates may come as "2024-10-28" or "2024.10.28" depending on how the file was saved.
d[, game_date := as.IDate(gsub("[./]", "-", game_date), format = "%Y-%m-%d")]
stopifnot("Some game dates could not be parsed" = !anyNA(d$game_date))
if (!"game_year" %in% names(d)) d[, game_year := year(game_date)]
cat("Rows read:", nrow(d), "\n")

# From 2026 Savant measures plate_x / plate_z at the middle of home plate (ABS)
# instead of the front. Move them to the front so every season uses the same
# plane; keep the ABS-plane values as plate_x_abs / plate_z_abs.
# (Checked with plate_plane_check(): 2023-2025 front, 2026 middle.)
d[, plate_plane := fifelse(game_year >= 2026, "middle", "front")]
if (any(d$plate_plane == "middle")) {
  d[, `:=`(plate_x_abs = plate_x, plate_z_abs = plate_z)]
  d[plate_plane == "middle", `:=`(.tm = time_to_y(PLATE_PLANES[["middle"]], vy0, ay),
                                  .tf = time_to_y(PLATE_PLANES[["front"]],  vy0, ay))]
  d[plate_plane == "middle" & !is.na(.tm) & !is.na(.tf) & !is.na(vx0) & !is.na(ax) & !is.na(vz0) & !is.na(az),
    `:=`(plate_x = plate_x + vx0 * (.tf - .tm) + 0.5 * ax * (.tf^2 - .tm^2),
         plate_z = plate_z + vz0 * (.tf - .tm) + 0.5 * az * (.tf^2 - .tm^2))]
  d[, c(".tm", ".tf") := NULL]
  cat("Moved plate_x / plate_z to the front of the plate for", d[plate_plane == "middle", .N], "pitches\n")
}
print(d[, .N, by = .(game_year, game_type)][order(game_year, game_type)])

# Keep regular season only. Spring training (S) has many pitches without
# tracking data (about 41% missing in 2024), and postseason (F, D, L, W)
# can be added later as a separate check.
d <- d[game_type == "R"]
cat("Regular season rows:", nrow(d), "\n")

# ---- 1. Sequence order and integrity --------------------------------------
# Savant exports newest pitch first, so sort explicitly.
setorder(d, game_pk, at_bat_number, pitch_number)
d[, pa_id := .GRP, by = .(game_pk, at_bat_number)]

d[, `:=`(
  pa_n_pitches   = .N,
  pa_seq_ok      = identical(pitch_number, seq_len(.N)),  # 1, 2, ..., n with no gaps
  pa_first_count = balls[1] == 0 & strikes[1] == 0
), by = pa_id]
d[, pa_complete := pa_seq_ok & pa_first_count]

cat("Plate appearances:", uniqueN(d$pa_id), "\n")
cat("PAs with a gap or wrong start:", d[pa_complete == FALSE, uniqueN(pa_id)], "\n")

# Order of the PA within the game for this batter-pitcher pair (times faced today).
d[, pa_in_game_pair := frank(at_bat_number, ties.method = "dense"),
  by = .(game_pk, pitcher, batter)]

# ---- 2. Outcome stages -----------------------------------------------------
bunt_desc  <- c("foul_bunt", "missed_bunt", "bunt_foul_tip")
swing_desc <- c("swinging_strike", "swinging_strike_blocked", "foul", "foul_tip",
                "hit_into_play", bunt_desc)
whiff_desc <- c("swinging_strike", "swinging_strike_blocked", "missed_bunt", "foul_tip")
foul_desc  <- c("foul", "foul_bunt", "bunt_foul_tip")

d[, `:=`(
  is_bunt   = description %in% bunt_desc,
  is_swing  = description %in% swing_desc,
  is_whiff  = description %in% whiff_desc,
  is_foul   = description %in% foul_desc,
  is_inplay = description == "hit_into_play",
  is_called_strike = description == "called_strike",
  is_ball   = description %in% c("ball", "blocked_ball", "pitchout"),
  is_hbp    = description == "hit_by_pitch"
)]
# Bunts in play are not labelled in description, so use the batted ball fields:
# Statcast has no direct bunt flag for balls in play, so we mark them by events.
d[is_inplay == TRUE & events %in% c("sac_bunt", "bunt_groundout", "bunt_popout",
                                     "sac_bunt_double_play"), is_bunt := TRUE]

unknown_desc <- d[!(is_swing | is_called_strike | is_ball | is_hbp), unique(description)]
if (length(unknown_desc)) message("Unclassified descriptions: ", paste(unknown_desc, collapse = ", "))

# ---- 3. Missing physics: flag, do not drop (keeps sequences intact) --------
phys_cols <- c("vx0", "vy0", "vz0", "ax", "ay", "az", "plate_x", "plate_z",
               "release_extension", "release_speed", "pfx_x", "pfx_z")
d[, has_physics := complete.cases(.SD), .SDcols = phys_cols]
cat("Pitches missing physics:", d[has_physics == FALSE, .N], "\n")

# ---- 4. Trajectory features ------------------------------------------------
phys <- d[has_physics == TRUE, .(game_pk, at_bat_number, pitch_number,
                                 vx0, vy0, vz0, ax, ay, az, plate_x, plate_z,
                                 release_extension, release_pos_x, release_pos_z)]
add_trajectory_features(phys, tau_decision = 0.175)
check_release_fit(phys)
traj_cols <- setdiff(names(phys), names(d))
d[phys, on = .(game_pk, at_bat_number, pitch_number),
  (traj_cols) := mget(paste0("i.", traj_cols))]

# Strike zone height normalised to the batter: 0 = bottom, 1 = top.
d[, plate_z_norm := (plate_z - sz_bot) / (sz_top - sz_bot)]

# ---- 5. Simple history features (more come later) -------------------------
d[, `:=`(
  prev_pitch_type = shift(pitch_type, 1L),
  prev_plate_x    = shift(plate_x, 1L),
  prev_plate_z    = shift(plate_z, 1L)
), by = pa_id]

d[, count_state := factor(paste0(balls, "-", strikes))]

saveRDS(d, out_file)
cat("Saved", nrow(d), "rows to", out_file, "\n")
