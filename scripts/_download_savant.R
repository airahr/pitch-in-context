# _download_savant.R
# Downloads one regular season of pitch-level Statcast data from Baseball
# Savant's search CSV (the same data as the "Download CSV" button), one day per
# request, and writes data/raw/stats_<year>.csv in the format 01 reads.
#
#   Rscript scripts/_download_savant.R 2026
#   Rscript scripts/_download_savant.R 2025
#
# - Not run by run_all.sh (name starts with "_").
# - Resumable: each day is cached in data/raw/savant_<year>/; rerun to continue.
# - Savant returns at most about 25,000 rows per request; one day is far below.
# - Polite: one request at a time, a short pause between requests.
# At the end it checks every data/raw/stats_*.csv: where plate_x / plate_z are
# measured (Savant moved this to the middle of the plate for 2026) and whether
# sz_top / sz_bot vary within a batter (they are fixed per batter under ABS).

library(data.table)
source("R/trajectory.R")

args <- commandArgs(trailingOnly = TRUE)
year <- as.integer(args[1])
stopifnot("Usage: Rscript scripts/_download_savant.R <year>" = !is.na(year))

cache <- sprintf("data/raw/savant_%d", year)
dir.create(cache, showWarnings = FALSE, recursive = TRUE)

savant_url <- function(day) {
  paste0("https://baseballsavant.mlb.com/statcast_search/csv?all=true&type=details",
         "&player_type=pitcher&hfGT=R%7C&hfSea=", year, "%7C",
         "&game_date_gt=", day, "&game_date_lt=", day,
         "&min_pitches=0&min_results=0&group_by=name&sort_col=pitches&sort_order=desc")
}

get_day <- function(day, tries = 4) {
  f <- file.path(cache, paste0(day, ".csv"))
  if (file.exists(f)) return(invisible("cached"))
  for (k in seq_len(tries)) {
    tmp <- tempfile(fileext = ".csv")
    ok <- tryCatch({
      download.file(savant_url(day), tmp, quiet = TRUE, mode = "wb",
                    headers = c("User-Agent" = "Mozilla/5.0 (research script)"))
      TRUE
    }, error = function(e) FALSE)
    if (ok) {
      first <- readLines(tmp, n = 1, warn = FALSE)
      if (length(first) == 0 || !grepl("pitch_type", first)) {
        # an empty answer on days without games comes back without the header
        if (file.size(tmp) < 500) { file.copy(tmp, f); return(invisible("empty")) }
        ok <- FALSE
      } else {
        n <- nrow(fread(tmp, select = 1L, showProgress = FALSE))
        if (n >= 24000) warning(day, ": ", n, " rows, close to Savant's limit; check this day")
        file.copy(tmp, f)
        return(invisible(n))
      }
    }
    Sys.sleep(5 * k)
  }
  warning(day, ": failed after ", tries, " tries")
  invisible("failed")
}

# March 1 to November 15 covers every regular season, including early openers
# abroad. Days without regular-season games come back empty.
days <- as.character(seq(as.IDate(sprintf("%d-03-01", year)), as.IDate(sprintf("%d-11-15", year)), by = 1))
days <- days[as.IDate(days) <= Sys.Date() - 1]
cat("Downloading", length(days), "days for", year, "\n")
status <- character(length(days))
for (i in seq_along(days)) {
  s <- get_day(days[i])
  status[i] <- as.character(s)
  if (!identical(s, "cached")) Sys.sleep(1.5)
  if (i %% 20 == 0) {
    have <- list.files(cache, pattern = "\\.csv$", full.names = TRUE)
    cat(" ", days[i], "|", sum(file.size(have) >= 500), "days with data so far\n")
  }
}
if (any(status == "failed")) stop("Some days failed: ", paste(days[status == "failed"], collapse = ", "),
                                  "\nRerun the script to retry them.")

# ---- Combine -----------------------------------------------------------------
files <- list.files(cache, pattern = "\\.csv$", full.names = TRUE)
files <- files[file.size(files) >= 500]
d <- rbindlist(lapply(files, fread, na.strings = c("", "NA", "null"),
                      colClasses = list(character = "game_date"), showProgress = FALSE),
               use.names = TRUE, fill = TRUE)
d <- unique(d, by = c("game_pk", "at_bat_number", "pitch_number"))
out <- sprintf("data/raw/stats_%d.csv", year)
fwrite(d, out)
cat("\nSaved", out, ":", nrow(d), "pitches,", uniqueN(d$game_pk), "games,",
    as.character(min(d$game_date)), "to", as.character(max(d$game_date)), "\n")
print(d[, .N, by = game_type])

needed <- c("game_pk", "game_date", "game_year", "game_type", "at_bat_number", "pitch_number",
            "pitcher", "batter", "fielder_2", "p_throws", "stand", "pitch_type", "release_speed",
            "release_extension", "release_pos_x", "release_pos_z", "vx0", "vy0", "vz0", "ax", "ay", "az",
            "pfx_x", "pfx_z", "plate_x", "plate_z", "sz_top", "sz_bot", "balls", "strikes", "outs_when_up",
            "on_1b", "on_2b", "on_3b", "bat_score", "description", "events", "launch_speed", "launch_angle",
            "delta_run_exp")
miss <- setdiff(needed, names(d))
cat("Columns needed by the pipeline that are missing:", if (length(miss)) paste(miss, collapse = ", ") else "none", "\n")
new_cols <- setdiff(names(d), names(fread("data/raw/stats_2024.csv", nrows = 0)))
if (length(new_cols)) cat("Columns not in the 2024 file:", paste(new_cols, collapse = ", "), "\n")

# ---- Checks on every season file ------------------------------------------------
cat("\nWhere plate_x / plate_z are measured (release-point error, inches; smaller = right plane)\n")
cat("and whether the zone varies within a batter (0 = fixed per batter, as under ABS):\n")
for (f in sort(list.files("data/raw", pattern = "^stats_\\d{4}\\.csv$", full.names = TRUE))) {
  x <- fread(f, select = c("game_type", "batter", "vx0", "vy0", "vz0", "ax", "ay", "az", "plate_x", "plate_z",
                           "release_extension", "release_pos_x", "release_pos_z", "sz_top", "sz_bot"),
             showProgress = FALSE)[game_type == "R"]
  x <- x[complete.cases(x)]
  chk <- plate_plane_check(x[sample(.N, min(.N, 50000))])
  zsd <- x[, .(sd_top = sd(sz_top)), by = batter][, median(sd_top, na.rm = TRUE)]
  cat(sprintf("  %s | front: median %.2f, p99 %.2f | middle: median %.2f, p99 %.2f | median within-batter SD of sz_top: %.3f ft\n",
              basename(f), chk$median_abs_err_in[1], chk$p99_abs_err_in[1],
              chk$median_abs_err_in[2], chk$p99_abs_err_in[2], zsd))
}
cat("Done.\n")
