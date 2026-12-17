# 03g_swing_sequence_memory.R
# Which earlier pitch does the batter compare against?
#   lag view:    the pitch 1, 2, 3 back (03f)
#   memory view: for each outcome class (swung / taken ball / taken called
#                strike), the earlier pitch of that class closest to the
#                current pitch, anywhere in the plate appearance
# Offset on baseline F, 2023 fit, 2024 evaluation.
#
# Models
#   L1      lag-1 surfaces by previous outcome (M4)
#   L123    L1 + lag-2 and lag-3 surfaces (03f)
#   NN      memory surfaces only (no lag terms)
#   L1NN    L1 + memory surfaces
#   L123NN  L123 + memory surfaces
# Plus a two-strike split of the "closest swung pitch" surface.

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
for (l in 2:3) add_lag_relation(d, tau, l)
add_nearest_memory(d, tau)
lag_cols <- unlist(lapply(2:3, function(l) c(paste0(c("has", "tun", "sep"), "_l", l), paste0(OUT3, "_l", l))))
nn_cols  <- c(paste0("has_nn_", OUT3), paste0("nn_tun_", OUT3), paste0("nn_sep_", OUT3), paste0("nn_back_", OUT3))
new_cols <- c(lag_cols, nn_cols)
m[d, on = key, (new_cols) := mget(paste0("i.", new_cols))]
rm(d); invisible(gc())
stopifnot(!anyNA(m[, ..new_cols]))

cat("Share of modelled pitches with an earlier pitch of each class:\n")
print(round(colMeans(m[, paste0("has_nn_", OUT3), with = FALSE]), 3))
cat("How many pitches back the closest earlier pitch of each class was:\n")
for (o in OUT3) {
  b <- m[get(paste0("has_nn_", o)) == 1, get(paste0("nn_back_", o))]
  cat(" ", o, ":", paste0(names(table(pmin(b, 5))), "=", round(prop.table(table(pmin(b, 5))), 3), collapse = "  "), "(5 = 5+)\n")
}

m[, `:=`(has_nn_swung_lt2 = has_nn_swung * (strikes < 2), has_nn_swung_two = has_nn_swung * (strikes == 2))]
train <- m[split != "test"]
test  <- m[split == "test"]

core  <- "s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8)"
lag1  <- paste0("te(tunnel_in, platesep_in, by = prev_", PREV_OUTS, ", k = c(6, 6))", collapse = " + ")
lagk  <- function(l) paste0("te(tun_l", l, ", sep_l", l, ", by = ", OUT3, "_l", l, ", k = c(5, 5))", collapse = " + ")
nn    <- paste0("te(nn_tun_", OUT3, ", nn_sep_", OUT3, ", by = has_nn_", OUT3, ", k = c(6, 6))", collapse = " + ")
nn2   <- paste0("te(nn_tun_swung, nn_sep_swung, by = has_nn_swung_", c("lt2", "two"), ", k = c(6, 6))", collapse = " + ")
nn2   <- paste(nn2, "+", paste0("te(nn_tun_", OUT3[-1], ", nn_sep_", OUT3[-1], ", by = has_nn_", OUT3[-1],
                                ", k = c(6, 6))", collapse = " + "))
f <- function(...) as.formula(paste("y ~ 1 + offset(eta) +", paste(c(core, ...), collapse = " + ")))
forms <- list(
  L1     = f(lag1),
  L123   = f(lag1, lagk(2), lagk(3)),
  NN     = f(nn),
  L1NN   = f(lag1, nn),
  L123NN = f(lag1, lagk(2), lagk(3), nn),
  L1NN2  = f(lag1, nn2)
)

fits <- list(); p <- list()
for (nm in names(forms)) {
  t0 <- Sys.time()
  fits[[nm]] <- bam(forms[[nm]], family = binomial, data = train, discrete = TRUE, nthreads = 2)
  p[[nm]]    <- as.numeric(predict(fits[[nm]], newdata = test, type = "response"))
  cat(nm, "fit in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
}
p$M0 <- plogis(test$eta)
scores <- score_table(test$y, p)
print(scores[order(log_loss)])

cmp <- function(a, b) {
  r <- bootstrap_ll_diff(test$y, p[[a]], p[[b]], test$game_pk)
  data.table(comparison = paste(a, "vs", b), diff = r[1], ci_low = r[2], ci_high = r[3])
}
res <- rbindlist(list(
  cmp("NN", "L1"),        # memory alone vs previous pitch alone
  cmp("NN", "L123"),      # memory alone vs three lags
  cmp("L1NN", "L1"),      # memory beyond the previous pitch
  cmp("L1NN", "L123"),    # previous pitch + memory vs three lags
  cmp("L123NN", "L123"),  # memory beyond three lags
  cmp("L123NN", "L1NN")   # lags 2-3 beyond previous pitch + memory
))
cat("\nLog-loss change on 2024 (negative = better), game-level bootstrap 95% CI:\n"); print(res)

cat("\nMemory terms in L1NN:\n")
st <- summary(fits$L1NN)$s.table; print(st[grepl("nn_", rownames(st)), ])

# ---- Surfaces ---------------------------------------------------------------
p0 <- mean(train$y)
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/swing_tunnel_memory.png", width = 1800, height = 1200, res = 150)
par(mfrow = c(2, 3), mar = c(4.5, 4.5, 3, 1))
lab <- c(swung = "swung", ball = "taken, ball", cstr = "taken, called strike")
for (o in OUT3) {
  g <- lag_surface_grid(fits$L1NN, train, p0, paste0("nn_tun_", o), paste0("nn_sep_", o),
                        paste0("has_nn_", o), paste0("has_nn_", OUT3))
  plot_surface(g, paste0("Closest earlier pitch: ", lab[o]))
}
for (s in c("lt2", "two")) {
  g <- lag_surface_grid(fits$L1NN2, train, p0, "nn_tun_swung", "nn_sep_swung",
                        paste0("has_nn_swung_", s), paste0("has_nn_swung_", c("lt2", "two")))
  plot_surface(g, paste0("Closest swung pitch, ", ifelse(s == "two", "two strikes", "fewer than 2 strikes")))
}
dev.off()

fwrite(scores, "output/tables/swing_sequence_memory_scores.csv")
fwrite(res,    "output/tables/swing_sequence_memory_ci.csv")
saveRDS(fits, "models/swing_sequence_memory_fits.rds")
cat("Done.\n")
