# _download_abs_challenges.R
# ABS challenges are not in the Savant CSV. This pulls them from the public MLB
# Stats API live feed (statsapi.mlb.com/api/v1.1/game/<game_pk>/feed/live), one
# game at a time, for every regular-season game in data/raw/stats_<year>.csv.
#
#   Rscript scripts/_download_abs_challenges.R 2026
#
# Needs jsonlite (install.packages("jsonlite") once). Not run by run_all.sh.
# Resumable: one small file per game in data/raw/abs_<year>/.
#
# The feed's exact fields for ABS were not checked in advance, so this keeps
# every review it finds (on a pitch or on a play), flattened, plus the raw JSON.
# After the run, look at the printed summary and the columns before using it.

library(data.table)
if (!requireNamespace("jsonlite", quietly = TRUE)) stop("Run install.packages(\"jsonlite\") first.")

year  <- as.integer(commandArgs(trailingOnly = TRUE)[1])
stopifnot("Usage: Rscript scripts/_download_abs_challenges.R <year>" = !is.na(year))
games <- unique(fread(sprintf("data/raw/stats_%d.csv", year), select = c("game_pk", "game_type"))[game_type == "R", game_pk])
cache <- sprintf("data/raw/abs_%d", year)
dir.create(cache, showWarnings = FALSE, recursive = TRUE)
cat(length(games), "games\n")

flat <- function(x) {                     # named list -> one-row data.table of scalars
  u <- unlist(x)
  if (is.null(u)) return(data.table())
  as.data.table(as.list(u))
}

one_game <- function(pk) {
  f <- file.path(cache, paste0(pk, ".rds"))
  if (file.exists(f)) return(readRDS(f))
  url <- sprintf("https://statsapi.mlb.com/api/v1.1/game/%d/feed/live", pk)
  js <- NULL
  for (k in 1:4) {
    js <- tryCatch(jsonlite::fromJSON(url, simplifyVector = FALSE), error = function(e) NULL)
    if (!is.null(js)) break
    Sys.sleep(5 * k)
  }
  if (is.null(js)) return(NULL)
  rows <- list()
  for (pl in js$liveData$plays$allPlays) {
    ab <- pl$about$atBatIndex
    if (!is.null(pl$reviewDetails))
      rows[[length(rows) + 1]] <- cbind(data.table(game_pk = pk, at_bat_number = ab + 1L, pitch_number = NA_integer_,
                                                   level = "play", raw = as.character(jsonlite::toJSON(pl$reviewDetails, auto_unbox = TRUE))),
                                        flat(list(review = pl$reviewDetails)))
    for (ev in pl$playEvents) {
      if (is.null(ev$reviewDetails)) next
      rows[[length(rows) + 1]] <- cbind(
        data.table(game_pk = pk, at_bat_number = ab + 1L,
                   pitch_number = if (is.null(ev$pitchNumber)) NA_integer_ else as.integer(ev$pitchNumber),
                   level = "pitch", raw = as.character(jsonlite::toJSON(ev$reviewDetails, auto_unbox = TRUE)),
                   event_description = if (is.null(ev$details$description)) NA_character_ else ev$details$description,
                   call_code = if (is.null(ev$details$call$code)) NA_character_ else ev$details$call$code),
        flat(list(review = ev$reviewDetails)))
    }
  }
  out <- rbindlist(rows, fill = TRUE)
  saveRDS(out, f)
  out
}

res <- vector("list", length(games))
n_cached <- sum(file.exists(file.path(cache, paste0(games, ".rds"))))
cat("Already cached:", n_cached, "games (read from disk, not downloaded again)\n")
for (i in seq_along(games)) {
  cached <- file.exists(file.path(cache, paste0(games[i], ".rds")))
  res[[i]] <- one_game(games[i])
  if (i %% 100 == 0) cat(" ", i, "/", length(games), "\n")
  if (!cached) Sys.sleep(0.5)
}
failed <- games[vapply(res, is.null, logical(1))]
if (length(failed)) warning(length(failed), " games failed; rerun to retry: ", paste(head(failed, 20), collapse = ", "))

abs <- rbindlist(res, fill = TRUE)
out <- sprintf("data/raw/abs_challenges_%d.csv", year)
fwrite(abs, out)
cat("\nSaved", out, ":", nrow(abs), "reviews in", uniqueN(abs$game_pk), "games\n")
cat("Columns:", paste(names(abs), collapse = ", "), "\n")
for (v in grep("^review\\.(reviewType|isOverturned|inProgress)$", names(abs), value = TRUE)) {
  cat("\n", v, ":\n"); print(abs[, .N, by = c("level", v)])
}
cat("\nFirst rows:\n"); print(head(abs[, !"raw"], 5))
cat("Done.\n")
