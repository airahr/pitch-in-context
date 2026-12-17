# Synthetic Savant-like CSVs for 4 seasons, to run 01 -> 06a-style -> 06b end to end.
# Run from the project root: Rscript tests/make_fake.R  (writes fake/data/raw/stats_<yr>.csv)
suppressMessages(library(data.table))
source("R/trajectory.R")
set.seed(7)
make_season <- function(yr, n_games = 70) {
  rows <- list(); gpk0 <- yr * 1000
  types <- c("FF", "SL", "CH", "CU", "SI")
  for (g in seq_len(n_games)) {
    pitchers <- sample(1:40, 2); catchers <- sample(500:520, 2)
    for (ab in 1:66) {
      top <- ab %% 2 == 1; pit <- pitchers[1 + top]; bat <- 100 + sample(1:30, 1) + 50 * top
      b <- 0; s <- 0; pn <- 0
      repeat {
        pn <- pn + 1
        desc <- sample(c("ball", "called_strike", "swinging_strike", "foul", "hit_into_play", "blocked_ball"),
                       1, prob = c(.33, .17, .11, .17, .17, .05))
        if (yr >= 2025 && runif(1) < 0.004) desc <- sample(c("automatic_ball", "automatic_strike"), 1)
        rows[[length(rows) + 1]] <- list(game_pk = gpk0 + g, at_bat_number = ab, pitch_number = pn, balls = b, strikes = s,
                                         pitcher = pit, batter = bat, fielder_2 = catchers[1 + top], description = desc,
                                         p_throws = if (pit %% 2) "R" else "L", stand = if (bat %% 3) "R" else "L",
                                         pitch_type = sample(types, 1), inning_topbot = if (top) "Top" else "Bot")
        if (desc %in% c("ball", "blocked_ball", "automatic_ball")) b <- b + 1
        if (desc %in% c("called_strike", "swinging_strike", "automatic_strike")) s <- s + 1
        if (desc == "foul" && s < 2) s <- s + 1
        if (desc == "hit_into_play" || b == 4 || s == 3) break
      }
    }
  }
  d <- rbindlist(rows)
  n <- nrow(d)
  d[, `:=`(game_date = as.character(as.IDate(sprintf("%d-04-01", yr)) + (game_pk - gpk0)), game_year = yr, game_type = "R",
           release_speed = rnorm(n, 91, 4), release_extension = rnorm(n, 6.3, .3), vx0 = rnorm(n, 4, 3), vy0 = rnorm(n, -132, 6),
           vz0 = rnorm(n, -5, 2), ax = rnorm(n, -8, 6), ay = rnorm(n, 28, 2), az = rnorm(n, -22, 7),
           sz_top = rnorm(n, 3.4, .08), sz_bot = rnorm(n, 1.6, .06), outs_when_up = 0L, on_1b = NA, on_2b = NA, on_3b = NA,
           bat_score = 0L, pfx_x = rnorm(n, 0, .8), pfx_z = rnorm(n, .8, .5), events = NA_character_)]
  x50 <- rnorm(n, 0, .5); z50 <- rnorm(n, 5.6, .35)
  plane <- if (yr >= 2026) PLATE_PLANES[["middle"]] else PLATE_PLANES[["front"]]
  tp <- time_to_y(plane, d$vy0, d$ay); tr <- time_to_y(60.5 - d$release_extension, d$vy0, d$ay)
  d[, `:=`(plate_x = x50 + vx0 * tp + .5 * ax * tp^2, plate_z = z50 + vz0 * tp + .5 * az * tp^2,
           release_pos_x = x50 + vx0 * tr + .5 * ax * tr^2, release_pos_z = z50 + vz0 * tr + .5 * az * tr^2)]
  # make takes depend on location so the take baseline has signal
  inz <- abs(d$plate_x) < .83 & d$plate_z > 1.6 & d$plate_z < 3.4
  tk <- d$description %in% c("ball", "called_strike")
  d[tk, description := fifelse(runif(sum(tk)) < fifelse(inz[tk], .85, .1), "called_strike", "ball")]
  auto <- d$description %in% c("automatic_ball", "automatic_strike")
  d[auto, c("vx0", "vy0", "plate_x", "plate_z", "release_speed") := NA]
  d
}
dir.create("fake/data/raw", recursive = TRUE, showWarnings = FALSE)
for (yr in 2023:2026) fwrite(make_season(yr), sprintf("fake/data/raw/stats_%d.csv", yr))
cat("ok\n")
