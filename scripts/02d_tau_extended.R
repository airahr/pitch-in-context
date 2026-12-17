# 02d_tau_extended.R
# Checks the decision time tau beyond the 02c grid, whose best value (0.25 s)
# sat at the edge. Validation on held-out 2023 games only; no 2024 use.
#
# Two model versions:
#   F  the 02c physical baseline (with projected x late-break interactions).
#      Its tau curve was flat, because the interactions can absorb a wrong tau.
#   C  same but WITHOUT those interactions. Less flexible, so the validation
#      curve should show more clearly when batters decide.
#
# Run from Terminal (parallel). About 8 selection fits.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")

CORES <- 4
d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d)
rm(d); invisible(gc())

form_F <- swing_formulas()$F
# Keep every term of F except the ti() interactions.
f_terms <- attr(terms(form_F), "term.labels")
form_C  <- reformulate(f_terms[!startsWith(f_terms, "ti(")], response = "y")
print(form_C)

sel   <- m$in_sel
valid <- m$split == "valid"
res   <- list()

run <- function(label, form, tau) {
  cat(label, "tau =", tau, "\n")
  set_projection(m, tau)
  eta <- fit_by_group(m, form, sel, valid, CORES)
  data.table(model = label, tau = tau, valid_log_loss = log_loss(m$y[valid], plogis(eta)))
}

for (tau in c(0.275, 0.30, 0.35)) res[[length(res) + 1]] <- run("F", form_F, tau)
for (tau in c(0.15, 0.20, 0.25, 0.30, 0.35)) res[[length(res) + 1]] <- run("C", form_C, tau)

out <- rbindlist(res)
prev <- fread("output/tables/swing_baseline_v3_validation.csv")
prev <- prev[grepl("^F_tau", model), .(model = "F", tau = as.numeric(sub("F_tau", "", model)),
                                       valid_log_loss)]
out <- rbind(prev, out)[order(model, tau)]
print(out)
fwrite(out, "output/tables/swing_tau_extended.csv")

png("output/figures/swing_tau_curve.png", width = 1200, height = 700, res = 150)
par(mfrow = c(1, 2))
for (mod in c("C", "F")) {
  o <- out[model == mod]
  plot(o$tau, o$valid_log_loss, type = "b", pch = 19, xlab = "tau (s before plate)",
       ylab = "Validation log loss", main = paste("Model", mod))
}
dev.off()
cat("Done.\n")
