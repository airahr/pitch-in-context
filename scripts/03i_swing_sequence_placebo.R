# 03i_swing_sequence_placebo.R
# Is the earlier-PA memory effect (03h) in-game learning, or just how this
# pitcher pitches this batter in general (matchup tendency)?
#
# Sample: pitches that have BOTH an earlier PA against this pitcher in the same
# game AND a previous meeting with this pitcher in another game this season.
# On that sample, compare two memories of the same kind:
#   same game:  closest pitch from earlier PAs today        (pnn_)
#   other game: closest pitch from their previous meeting   (xnn_, placebo)
# Offset on baseline F, 2023 fit, 2024 evaluation.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")

spec <- readRDS("models/swing_v3_spec.rds")
tau  <- spec$best_tau
key  <- c("game_pk", "at_bat_number", "pitch_number")
OUT3 <- c("swung", "ball", "cstr")

m <- build_sequence_table(tau)
d <- readRDS("data/processed/pitches.rds")
d <- setalloccol(d)
add_nearest_memory(d, tau)
add_prev_pa_memory(d, tau)
add_cross_game_memory(d, tau)
mem <- function(pre) c(paste0("has_", pre, "_", OUT3), paste0(pre, "_tun_", OUT3), paste0(pre, "_sep_", OUT3))
new_cols <- c(mem("nn"), mem("pnn"), mem("xnn"), "times_faced", "days_since_meeting")
m[d, on = key, (new_cols) := mget(paste0("i.", new_cols))]
rm(d); invisible(gc())

m[, has_same  := pmax(has_pnn_swung, has_pnn_ball, has_pnn_cstr)]
m[, has_other := pmax(has_xnn_swung, has_xnn_ball, has_xnn_cstr)]
cat("Share of modelled pitches: same-game earlier PA", round(mean(m$has_same), 3),
    "| previous meeting", round(mean(m$has_other), 3),
    "| both", round(mean(m$has_same * m$has_other), 3), "\n")

s <- m[has_same == 1 & has_other == 1]
# Every pitch here is at least the 2nd time faced, so drop the empty level.
s[, times_faced := factor(as.character(times_faced), levels = c("2", "3+"))]
stopifnot(!anyNA(s[, setdiff(new_cols, "days_since_meeting"), with = FALSE]))
cat("Placebo sample:", nrow(s), "pitches. Days since previous meeting:\n")
print(summary(s$days_since_meeting))

train <- s[split != "test"]
test  <- s[split == "test"]
cat("Train", nrow(train), " Test", nrow(test), "\n")

core <- "s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8) + times_faced"
lag1 <- paste0("te(tunnel_in, platesep_in, by = prev_", PREV_OUTS, ", k = c(5, 5))", collapse = " + ")
nn   <- function(pre) paste0("te(", pre, "_tun_", OUT3, ", ", pre, "_sep_", OUT3, ", by = has_", pre, "_", OUT3,
                             ", k = c(5, 5))", collapse = " + ")
f <- function(...) as.formula(paste("y ~ 1 + offset(eta) +", paste(c(core, lag1, nn("nn"), ...), collapse = " + ")))
forms <- list(S0 = f(), same = f(nn("pnn")), other = f(nn("xnn")), both = f(nn("pnn"), nn("xnn")))

fits <- list(); p <- list()
for (nm in names(forms)) {
  fits[[nm]] <- bam(forms[[nm]], family = binomial, data = train, discrete = TRUE, nthreads = 2)
  p[[nm]]    <- as.numeric(predict(fits[[nm]], newdata = test, type = "response"))
  cat(nm, "fitted\n")
}
cat("\nMemory terms in the model with both:\n")
st <- summary(fits$both)$s.table; print(st[grepl("pnn_|xnn_", rownames(st)), c("edf", "Chi.sq", "p-value")])

cmp <- function(a, b) {
  r <- bootstrap_ll_diff(test$y, p[[a]], p[[b]], test$game_pk)
  data.table(comparison = paste(a, "vs", b), diff = r[1], ci_low = r[2], ci_high = r[3])
}
res <- rbindlist(list(cmp("same", "S0"), cmp("other", "S0"), cmp("both", "other"), cmp("both", "same")))
cat("\nLog-loss change on 2024 placebo sample (negative = better), game-level bootstrap 95% CI:\n")
print(res)

p0 <- mean(train$y)
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/swing_tunnel_placebo.png", width = 1800, height = 1200, res = 150)
par(mfrow = c(2, 3), mar = c(4.5, 4.5, 3, 1))
lab <- c(swung = "swung", ball = "taken, ball", cstr = "taken, called strike")
for (pre in c("pnn", "xnn")) for (o in OUT3) {
  g <- lag_surface_grid(fits$both, train, p0, paste0(pre, "_tun_", o), paste0(pre, "_sep_", o),
                        paste0("has_", pre, "_", o), paste0("has_", pre, "_", OUT3), min_n = 30)
  plot_surface(g, paste0(ifelse(pre == "pnn", "Same game", "Previous meeting"), ": ", lab[o]))
}
dev.off()

fwrite(res, "output/tables/swing_sequence_placebo_ci.csv")
cat("Done.\n")
