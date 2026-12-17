# 04b_whiff_sequence.R
# Sequence effects at the whiff stage: P(miss | swing).
# Offset on the whiff baseline F (04a); 2023 fit, 2024 evaluation.
# Sequence features are exactly those of the swing stage (tunnel distances at
# the swing-stage decision time), so the two stages can be compared.
#
# Models, each adding to the previous one
#   W1  surprisal + same pitch type + velocity change
#   W2  + lag-1 tunnel surfaces by the previous pitch's outcome
#   W3  + within-PA memory (closest earlier pitch per outcome class)
#   W4  + times faced + memory of earlier PAs in the same game
#
# Tunneling predicts MORE misses for pitches that look like an earlier pitch at
# the decision point but end up far from it at the plate.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")

tau  <- readRDS("models/swing_v3_spec.rds")$best_tau   # decision time used for tunnel distances
key  <- c("game_pk", "at_bat_number", "pitch_number")
OUT3 <- c("swung", "ball", "cstr")

m <- build_sequence_table(tau, eta_col = "eta_F", base_file = "data/processed/whiff_baseline_eta.rds")
d <- readRDS("data/processed/pitches.rds")
d <- setalloccol(d)
add_nearest_memory(d, tau)
add_prev_pa_memory(d, tau)
mem <- function(pre) c(paste0("has_", pre, "_", OUT3), paste0(pre, "_tun_", OUT3), paste0(pre, "_sep_", OUT3))
new_cols <- c(mem("nn"), mem("pnn"), "times_faced")
m[d, on = key, (new_cols) := mget(paste0("i.", new_cols))]
rm(d); invisible(gc())
stopifnot(!anyNA(m[, ..new_cols]))
cat("Swings:", nrow(m), "| whiff rate", round(mean(m$y), 4), "\n")

train <- m[split != "test"]
test  <- m[split == "test"]

core <- "s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8)"
lag1 <- paste0("te(tunnel_in, platesep_in, by = prev_", PREV_OUTS, ", k = c(6, 6))", collapse = " + ")
nn   <- function(pre) paste0("te(", pre, "_tun_", OUT3, ", ", pre, "_sep_", OUT3, ", by = has_", pre, "_", OUT3,
                             ", k = c(6, 6))", collapse = " + ")
f <- function(...) as.formula(paste("y ~ 1 + offset(eta) +", paste(c(...), collapse = " + ")))
forms <- list(W1 = f(core), W2 = f(core, lag1), W3 = f(core, lag1, nn("nn")),
              W4 = f(core, lag1, nn("nn"), "times_faced", nn("pnn")))

fits <- list(); p <- list(W0 = plogis(test$eta))
for (nm in names(forms)) {
  t0 <- Sys.time()
  fits[[nm]] <- bam(forms[[nm]], family = binomial, data = train, discrete = TRUE, nthreads = 2)
  p[[nm]]    <- as.numeric(predict(fits[[nm]], newdata = test, type = "response"))
  cat(nm, "fit in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
}
cat("\nW4 smooth terms:\n"); print(summary(fits$W4)$s.table[, c("edf", "Chi.sq", "p-value")])
cat("\nW4 parametric terms:\n"); print(summary(fits$W4)$p.table)

scores <- score_table(test$y, p); print(scores)
cmp <- function(a, b) {
  r <- bootstrap_ll_diff(test$y, p[[a]], p[[b]], test$game_pk)
  data.table(comparison = paste(a, "vs", b), diff = r[1], ci_low = r[2], ci_high = r[3])
}
res <- rbindlist(list(cmp("W1", "W0"), cmp("W2", "W1"), cmp("W3", "W2"), cmp("W4", "W3"), cmp("W4", "W0")))
cat("\nLog-loss change on 2024 (negative = better), game-level bootstrap 95% CI:\n"); print(res)

# ---- Surfaces (red = more misses) -------------------------------------------
p0  <- mean(train$y)
tpl <- train[1]
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/whiff_sequence_surfaces.png", width = 2400, height = 1200, res = 150)
par(mfrow = c(2, 4), mar = c(4.5, 4.5, 3, 1))
g1 <- tunnel_surface_grid(fits$W4, train, p0, template = tpl)
for (o in PREV_OUTS) plot_surface(g1[prev == o], paste("Whiff | previous pitch:", o))
lab <- c(swung = "swung", ball = "taken, ball", cstr = "taken, called strike")
for (o in OUT3) {
  g <- lag_surface_grid(fits$W4, train, p0, paste0("nn_tun_", o), paste0("nn_sep_", o),
                        paste0("has_nn_", o), paste0("has_nn_", OUT3))
  plot_surface(g, paste0("Whiff | closest earlier: ", lab[o]))
}
g <- lag_surface_grid(fits$W4, train, p0, "pnn_tun_swung", "pnn_sep_swung", "has_pnn_swung",
                      paste0("has_pnn_", OUT3))
plot_surface(g, "Whiff | earlier PA: swung")
dev.off()

fwrite(scores, "output/tables/whiff_sequence_scores.csv")
fwrite(res,    "output/tables/whiff_sequence_ci.csv")
saveRDS(fits, "models/whiff_sequence_fits.rds")
cat("Done.\n")
