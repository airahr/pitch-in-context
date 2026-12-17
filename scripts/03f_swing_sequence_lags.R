# 03f_swing_sequence_lags.R
# How far back does the batter's reference reach? Adds the pitch two and three
# back (lag 2, lag 3) to the lag-1 model M4, each as its own term, and asks
# how much each lag improves 2024 log loss. Offset on baseline F, as in 03c-03e.
#
# Models
#   L1    M4: lag-1 surfaces by the lag-1 outcome (4 outcomes)
#   L12   L1 + lag-2 surfaces by the lag-2 outcome (swung / ball / called strike)
#   L123  L12 + lag-3 surfaces by the lag-3 outcome
# Lag effects only exist for pitches with that many earlier pitches, so the
# comparison is also reported on those pitches alone.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")

spec <- readRDS("models/swing_v3_spec.rds")
tau  <- spec$best_tau
key  <- c("game_pk", "at_bat_number", "pitch_number")
LAGS <- 2:3
OUT3 <- c("swung", "ball", "cstr")

m <- build_sequence_table(tau)

d <- readRDS("data/processed/pitches.rds")
d <- setalloccol(d)
for (l in LAGS) add_lag_relation(d, tau, l)
lag_cols <- unlist(lapply(LAGS, function(l)
  c(paste0(c("has", "tun", "sep"), "_l", l), paste0(OUT3, "_l", l))))
m[d, on = key, (lag_cols) := mget(paste0("i.", lag_cols))]
rm(d); invisible(gc())
stopifnot(!anyNA(m[, ..lag_cols]))

cat("Share of modelled pitches with a usable pitch k back:\n")
print(m[, .(lag1 = mean(has_prev), lag2 = mean(has_l2), lag3 = mean(has_l3))])
for (l in LAGS) {
  cat("Lag", l, "outcome shares (among pitches that have it):\n")
  print(round(colMeans(m[get(paste0("has_l", l)) == 1, paste0(OUT3, "_l", l), with = FALSE]), 3))
}

train <- m[split != "test"]
test  <- m[split == "test"]

lag1 <- paste0("s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8) + ",
  paste0("te(tunnel_in, platesep_in, by = prev_", PREV_OUTS, ", k = c(6, 6))", collapse = " + "))
lag_terms <- function(l) paste0("te(tun_l", l, ", sep_l", l, ", by = ", OUT3, "_l", l,
                                ", k = c(5, 5))", collapse = " + ")
forms <- list(
  L1   = as.formula(paste("y ~ 1 + offset(eta) +", lag1)),
  L12  = as.formula(paste("y ~ 1 + offset(eta) +", lag1, "+", lag_terms(2))),
  L123 = as.formula(paste("y ~ 1 + offset(eta) +", lag1, "+", lag_terms(2), "+", lag_terms(3)))
)

fits <- list(); p <- list()
for (nm in names(forms)) {
  t0 <- Sys.time()
  fits[[nm]] <- bam(forms[[nm]], family = binomial, data = train, discrete = TRUE, nthreads = 2)
  p[[nm]]    <- as.numeric(predict(fits[[nm]], newdata = test, type = "response"))
  cat(nm, "fit in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
}
p$M0 <- plogis(test$eta)
cat("\nL123 lag-2 and lag-3 terms:\n")
st <- summary(fits$L123)$s.table
print(st[grepl("_l[23]", rownames(st)), ])

# ---- 2024 comparisons: all pitches, and pitches that have the lag ----------
cmp <- function(a, b, rows, label) {
  r <- bootstrap_ll_diff(test$y[rows], p[[a]][rows], p[[b]][rows], test$game_pk[rows])
  data.table(comparison = paste(a, "vs", b), rows = label, n = sum(rows),
             diff = r[1], ci_low = r[2], ci_high = r[3])
}
all <- rep(TRUE, nrow(test))
res <- rbindlist(list(
  cmp("L1",   "M0",  all, "all"),
  cmp("L12",  "L1",  all, "all"),
  cmp("L123", "L12", all, "all"),
  cmp("L12",  "L1",  test$has_l2 == 1, "has lag 2"),
  cmp("L123", "L12", test$has_l3 == 1, "has lag 3")
))
cat("\nLog-loss change on 2024 (negative = better), game-level bootstrap 95% CI:\n")
print(res)

# ---- Lag-2 and lag-3 surfaces ----------------------------------------------
p0 <- mean(train$y)
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/swing_tunnel_lags.png", width = 1800, height = 1200, res = 150)
par(mfrow = c(2, 3), mar = c(4.5, 4.5, 3, 1))
labels <- c(swung = "swung", ball = "taken, ball", cstr = "taken, called strike")
for (l in LAGS) {
  inds <- paste0(OUT3, "_l", l)
  for (o in OUT3) {
    g <- lag_surface_grid(fits$L123, train, p0, paste0("tun_l", l), paste0("sep_l", l),
                          paste0(o, "_l", l), inds)
    plot_surface(g, paste0("Pitch ", l, " back: ", labels[o]))
  }
}
dev.off()

fwrite(res, "output/tables/swing_sequence_lags_ci.csv")
saveRDS(fits, "models/swing_sequence_lags_fits.rds")
cat("Done.\n")
