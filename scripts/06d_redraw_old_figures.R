# 06d_redraw_old_figures.R
# Redraws the swing-stage figures of 03c, 03d, 03f, 03g and 03i with the fixed
# surface code: cells need >= 200 pitches (100 for the smaller placebo
# sample, which was 30 before), and pitches beyond the grid are no longer
# piled into the corner cell. Saved fits are reused (03c M4, 03f L123,
# 03g L1NN / L1NN2); the 2024-only M4 (03d) and the placebo model (03i) were
# not saved and are refitted. Same figure files as before, so the write-up
# figures can be swapped one for one. Panels of a figure share axes cropped to
# the cells with data; every grid is also saved to output/tables/redraw_<name>.csv.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
save_grids <- function(gs, titles, name) {
  fwrite(rbindlist(lapply(seq_along(gs), function(i) data.table(panel = titles[i], gs[[i]][, .(tunnel_in, platesep_in, dp, n)]))),
         sprintf("output/tables/redraw_%s.csv", name))
}

tau  <- readRDS("models/swing_v3_spec.rds")$best_tau
key  <- c("game_pk", "at_bat_number", "pitch_number")
OUT3 <- c("swung", "ball", "cstr")
lab  <- c(swung = "swung", ball = "taken, ball", cstr = "taken, called strike")

m <- build_sequence_table(tau)
d <- readRDS("data/processed/pitches.rds")
d <- setalloccol(d)
for (l in 2:3) add_lag_relation(d, tau, l)
add_nearest_memory(d, tau)
add_prev_pa_memory(d, tau)
add_cross_game_memory(d, tau)
mem <- function(pre) c(paste0("has_", pre, "_", OUT3), paste0(pre, "_tun_", OUT3), paste0(pre, "_sep_", OUT3))
lag_cols <- unlist(lapply(2:3, function(l) c(paste0(c("has", "tun", "sep"), "_l", l), paste0(OUT3, "_l", l))))
new_cols <- c(lag_cols, mem("nn"), mem("pnn"), mem("xnn"), "times_faced")
m[d, on = key, (new_cols) := mget(paste0("i.", new_cols))]
rm(d); invisible(gc())
m[, `:=`(has_nn_swung_lt2 = has_nn_swung * (strikes < 2), has_nn_swung_two = has_nn_swung * (strikes == 2))]
train <- m[split != "test"]; test <- m[split == "test"]
p0 <- mean(train$y)
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)

# ---- 03c: previous-outcome surfaces --------------------------------------------
M4 <- readRDS("models/swing_sequence_prevoutcome_fits.rds")$M4
g23 <- tunnel_surface_grid(M4, train, p0, template = train[1])
gs <- lapply(PREV_OUTS, function(o) g23[prev == o]); tt <- paste("Previous pitch:", PREV_OUTS)
plot_grid_list(gs, tt, "output/figures/swing_tunnel_by_prev_outcome.png", ncol = 2, width = 800, height = 650)
save_grids(gs, tt, "prev_outcome")
cat("03c redrawn\n")

# ---- 03d: 2024 replication (M4 refitted on 2024) --------------------------------
M4_24 <- bam(formula(M4), family = binomial, data = test, discrete = TRUE, nthreads = 2)
g24 <- tunnel_surface_grid(M4_24, test, p0, template = test[1])
gs <- c(lapply(PREV_OUTS, function(o) g23[prev == o]), lapply(PREV_OUTS, function(o) g24[prev == o]))
tt <- c(paste("2023 fit | previous:", PREV_OUTS), paste("2024 fit | previous:", PREV_OUTS))
plot_grid_list(gs, tt, "output/figures/swing_tunnel_replication.png", ncol = 4)
save_grids(gs, tt, "replication")
both <- merge(g23, g24, by = c("prev", "tunnel_in", "platesep_in"), suffixes = c("_23", "_24"))
cat("03d redrawn. Correlation 2023 vs 2024 (cells >= 200 in both):\n")
print(both[!is.na(dp_23) & !is.na(dp_24), .(cells = .N, correlation = round(cor(dp_23, dp_24), 3)), by = prev])
rm(M4_24); invisible(gc())

# ---- 03f: lag 2 and lag 3 ---------------------------------------------------------
L123 <- readRDS("models/swing_sequence_lags_fits.rds")$L123
gs <- list(); tt <- c()
for (l in 2:3) for (o in OUT3) {
  gs[[length(gs) + 1]] <- lag_surface_grid(L123, train, p0, paste0("tun_l", l), paste0("sep_l", l),
                                           paste0(o, "_l", l), paste0(OUT3, "_l", l))
  tt <- c(tt, paste0("Pitch ", l, " back: ", lab[o]))
}
plot_grid_list(gs, tt, "output/figures/swing_tunnel_lags.png", ncol = 3)
save_grids(gs, tt, "lags")
rm(L123); cat("03f redrawn\n")

# ---- 03g: closest earlier pitch in the PA --------------------------------------
fg <- readRDS("models/swing_sequence_memory_fits.rds")
gs <- lapply(OUT3, function(o) lag_surface_grid(fg$L1NN, train, p0, paste0("nn_tun_", o), paste0("nn_sep_", o),
                                                paste0("has_nn_", o), paste0("has_nn_", OUT3)))
gs <- c(gs, lapply(c("lt2", "two"), function(s2) lag_surface_grid(fg$L1NN2, train, p0, "nn_tun_swung", "nn_sep_swung",
                                                                 paste0("has_nn_swung_", s2), paste0("has_nn_swung_", c("lt2", "two")))))
tt <- c(paste0("Closest earlier pitch: ", lab[OUT3]), "Closest swung pitch, fewer than 2 strikes", "Closest swung pitch, two strikes")
plot_grid_list(gs, tt, "output/figures/swing_tunnel_memory.png", ncol = 3)
save_grids(gs, tt, "memory")
rm(fg); invisible(gc()); cat("03g redrawn\n")

# ---- 03i: same game vs previous meeting (refit) ----------------------------------
m[, has_same  := pmax(has_pnn_swung, has_pnn_ball, has_pnn_cstr)]
m[, has_other := pmax(has_xnn_swung, has_xnn_ball, has_xnn_cstr)]
s <- m[has_same == 1 & has_other == 1]
s[, times_faced := factor(as.character(times_faced), levels = c("2", "3+"))]
str_ <- s[split != "test"]
core <- "s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8) + times_faced"
lag1 <- paste0("te(tunnel_in, platesep_in, by = prev_", PREV_OUTS, ", k = c(5, 5))", collapse = " + ")
nn   <- function(pre) paste0("te(", pre, "_tun_", OUT3, ", ", pre, "_sep_", OUT3, ", by = has_", pre, "_", OUT3,
                             ", k = c(5, 5))", collapse = " + ")
fb <- bam(as.formula(paste("y ~ 1 + offset(eta) +", paste(c(core, lag1, nn("nn"), nn("pnn"), nn("xnn")), collapse = " + "))),
          family = binomial, data = str_, discrete = TRUE, nthreads = 2)
gs <- list(); tt <- c()
for (pre in c("pnn", "xnn")) for (o in OUT3) {
  gs[[length(gs) + 1]] <- lag_surface_grid(fb, str_, mean(str_$y), paste0(pre, "_tun_", o), paste0(pre, "_sep_", o),
                                           paste0("has_", pre, "_", o), paste0("has_", pre, "_", OUT3), min_n = 100)
  tt <- c(tt, paste0(ifelse(pre == "pnn", "Same game", "Previous meeting"), ": ", lab[o]))
}
plot_grid_list(gs, tt, "output/figures/swing_tunnel_placebo.png", ncol = 3)
save_grids(gs, tt, "placebo")
cat("03i redrawn (cells >= 100 pitches)\nDone.\n")
