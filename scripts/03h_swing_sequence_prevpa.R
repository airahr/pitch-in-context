# 03h_swing_sequence_prevpa.R
# Does the batter's memory carry over from earlier plate appearances against
# the same pitcher in the same game? (Batter learning; times through the order.)
# Offset on baseline F, 2023 fit, 2024 evaluation. Starts from the best
# within-PA model of 03g (previous pitch + PA memory).
#
# Models
#   W      within-PA model (03g L1NN)
#   WT     W + times faced (1, 2, 3+) as a level shift
#   WTP    WT + memory of earlier PAs: for each outcome class, the closest pitch
#          this batter saw from this pitcher earlier in the game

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
new_cols <- c(paste0("has_nn_", OUT3), paste0("nn_tun_", OUT3), paste0("nn_sep_", OUT3),
              paste0("has_pnn_", OUT3), paste0("pnn_tun_", OUT3), paste0("pnn_sep_", OUT3), "times_faced")
m[d, on = key, (new_cols) := mget(paste0("i.", new_cols))]
rm(d); invisible(gc())
stopifnot(!anyNA(m[, ..new_cols]))

cat("Times faced (share of modelled pitches):\n"); print(round(prop.table(table(m$times_faced)), 3))
cat("Share with an earlier-PA pitch of each class:\n")
print(round(colMeans(m[, paste0("has_pnn_", OUT3), with = FALSE]), 3))

train <- m[split != "test"]
test  <- m[split == "test"]

core <- "s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8)"
lag1 <- paste0("te(tunnel_in, platesep_in, by = prev_", PREV_OUTS, ", k = c(6, 6))", collapse = " + ")
nn   <- paste0("te(nn_tun_", OUT3, ", nn_sep_", OUT3, ", by = has_nn_", OUT3, ", k = c(6, 6))", collapse = " + ")
pnn  <- paste0("te(pnn_tun_", OUT3, ", pnn_sep_", OUT3, ", by = has_pnn_", OUT3, ", k = c(6, 6))", collapse = " + ")
f <- function(...) as.formula(paste("y ~ 1 + offset(eta) +", paste(c(core, ...), collapse = " + ")))
forms <- list(W = f(lag1, nn), WT = f(lag1, nn, "times_faced"), WTP = f(lag1, nn, "times_faced", pnn))

fits <- list(); p <- list()
for (nm in names(forms)) {
  t0 <- Sys.time()
  fits[[nm]] <- bam(forms[[nm]], family = binomial, data = train, discrete = TRUE, nthreads = 2)
  p[[nm]]    <- as.numeric(predict(fits[[nm]], newdata = test, type = "response"))
  cat(nm, "fit in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
}
cat("\nTimes-faced level shifts (logit, vs first time faced; count and baseline held fixed):\n")
pt <- summary(fits$WTP)$p.table; print(pt[grepl("times_faced", rownames(pt)), ])
cat("\nEarlier-PA memory terms:\n")
st <- summary(fits$WTP)$s.table; print(st[grepl("pnn_", rownames(st)), ])

cmp <- function(a, b, rows, label) {
  r <- bootstrap_ll_diff(test$y[rows], p[[a]][rows], p[[b]][rows], test$game_pk[rows])
  data.table(comparison = paste(a, "vs", b), rows = label, n = sum(rows),
             diff = r[1], ci_low = r[2], ci_high = r[3])
}
all   <- rep(TRUE, nrow(test))
again <- test$times_faced != "1"
res <- rbindlist(list(
  cmp("WT",  "W",  all,   "all"),
  cmp("WTP", "WT", all,   "all"),
  cmp("WTP", "WT", again, "faced before")
))
cat("\nLog-loss change on 2024 (negative = better), game-level bootstrap 95% CI:\n"); print(res)

p0 <- mean(train$y)
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/swing_tunnel_prevpa.png", width = 1800, height = 600, res = 150)
par(mfrow = c(1, 3), mar = c(4.5, 4.5, 3, 1))
lab <- c(swung = "swung", ball = "taken, ball", cstr = "taken, called strike")
for (o in OUT3) {
  g <- lag_surface_grid(fits$WTP, train, p0, paste0("pnn_tun_", o), paste0("pnn_sep_", o),
                        paste0("has_pnn_", o), paste0("has_pnn_", OUT3))
  plot_surface(g, paste0("Earlier PA, closest pitch: ", lab[o]))
}
dev.off()

fwrite(res, "output/tables/swing_sequence_prevpa_ci.csv")
saveRDS(fits, "models/swing_sequence_prevpa_fits.rds")
cat("Done.\n")
