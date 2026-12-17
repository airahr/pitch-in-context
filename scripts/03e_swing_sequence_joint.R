# 03e_swing_sequence_joint.R
# Final checks of the swing-stage sequence result (model M4).
#
# A. Selection check (fast, offset on baseline F).
#    Could "after a whiff, the batter lays off a different pitch" just be
#    pitchers deliberately throwing waste pitches after a whiff? Split pitches
#    by where they looked headed at the decision point:
#      looks_strike: projected location inside the zone
#      looks_ball:   projected location outside the zone
#    If the same surfaces appear among pitches that looked like strikes, the
#    pattern is the batter's reaction, not only the pitcher's choice of a
#    clear ball.
#
# B. Joint fit (slow, ~15-20 min, parallel by hand group).
#    Baseline F and the M4 sequence terms are estimated together, so the
#    baseline can adjust. Gives the final effect size on 2024, without the
#    in-sample-offset approximation of 03b-03d.
#
# Run from Terminal (part B uses forked processes).

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/trajectory.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")

CORES <- 4
spec  <- readRDS("models/swing_v3_spec.rds")
tau   <- spec$best_tau
key   <- c("game_pk", "at_bat_number", "pitch_number")
ind   <- paste0("prev_", PREV_OUTS)
seq_terms <- paste0("s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8) + ",
  paste0("te(tunnel_in, platesep_in, by = ", ind, ", k = c(6, 6))", collapse = " + "))

# ============================ A. Selection check ============================
s <- build_sequence_table(tau)

d <- readRDS("data/processed/pitches.rds")
# A data.table read with readRDS has no spare column slots; without this,
# columns added inside a function would be lost.
d <- setalloccol(d)
add_projected_location(d, tau)
d[, looks_strike := abs(proj_x) <= 0.83 & proj_z_norm >= 0 & proj_z_norm <= 1]
s[d, on = key, looks_strike := i.looks_strike]
rm(d); invisible(gc())
stopifnot(!anyNA(s$looks_strike))

train <- s[split != "test"]
p0    <- mean(train$y)
form_off <- as.formula(paste("y ~ 1 + offset(eta) +", seq_terms))
fitb  <- function(f, data) bam(f, family = binomial, data = data, discrete = TRUE, nthreads = 2)

cat("A. Share of pitches that looked like strikes at the decision point:",
    round(mean(train$looks_strike), 3), "\n")
fit_all <- fitb(form_off, train)
g_all   <- tunnel_surface_grid(fit_all, train, p0)

sub <- list()
for (lab in c("looks_strike", "looks_ball")) {
  dat <- train[looks_strike == (lab == "looks_strike")]
  cat("  fitting", lab, "n =", nrow(dat), "\n")
  sub[[lab]] <- tunnel_surface_grid(fitb(form_off, dat), dat, p0)
}

agree <- rbindlist(lapply(names(sub), function(lab) {
  b <- merge(g_all, sub[[lab]], by = c("prev", "tunnel_in", "platesep_in"), suffixes = c("_all", "_sub"))
  b[!is.na(dp_all) & !is.na(dp_sub),
    .(subset = lab, cells = .N, correlation = round(cor(dp_all, dp_sub), 3),
      range_sub_pp = paste(round(range(dp_sub), 1), collapse = " to ")), by = prev]
}))
cat("\nA. Surface agreement, subset vs all pitches (2023):\n"); print(agree)

dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
png("output/figures/swing_tunnel_by_look.png", width = 2400, height = 1200, res = 150)
par(mfrow = c(2, 4), mar = c(4.5, 4.5, 3, 1))
for (lab in names(sub)) for (o in PREV_OUTS)
  plot_surface(sub[[lab]][prev == o], paste0(lab, " | previous: ", o))
dev.off()
fwrite(agree, "output/tables/swing_sequence_selection_check.csv")

# ============================== B. Joint fit ================================
cat("\nB. Joint fit of baseline F + sequence terms\n")
d <- readRDS("data/processed/pitches.rds")
m <- prepare_swing_features(d)
rm(d); invisible(gc())
set_projection(m, tau)
seq_cols <- c("surprisal", "same_type", "dvelo", "tunnel_in", "platesep_in", ind)
m[s, on = key, (seq_cols) := mget(paste0("i.", seq_cols))]
stopifnot(!anyNA(m[, ..seq_cols]))

f_terms    <- attr(terms(spec$formulas$F), "term.labels")
form_joint <- as.formula(paste("y ~", paste(f_terms, collapse = " + "), "+", seq_terms))

train23 <- m$game_year == 2023
test24  <- m$split == "test"
eta_joint <- fit_by_group(m, form_joint, train23, test24, CORES, "models/swing_joint")

te <- m[test24, c(key, "y", "game_pk"), with = FALSE]
te[, p_joint := plogis(eta_joint)]
te[s, on = key, p_F := plogis(i.eta)]
p_off <- as.numeric(predict(fit_all, newdata = s[split == "test"], type = "response"))
te[s[split == "test", ..key][, p_off := p_off], on = key, p_offset := i.p_off]
stopifnot(!anyNA(te[, .(p_joint, p_F, p_offset)]))

scores <- score_table(te$y, list(baseline_F = te$p_F, offset_M4 = te$p_offset, joint_M4 = te$p_joint))
ci <- rbindlist(list(
  data.table(comparison = "offset_M4_vs_F", t(bootstrap_ll_diff(te$y, te$p_offset, te$p_F, te$game_pk))),
  data.table(comparison = "joint_M4_vs_F",  t(bootstrap_ll_diff(te$y, te$p_joint,  te$p_F, te$game_pk)))
))
setnames(ci, c("comparison", "diff", "ci_low", "ci_high"))
cat("\nB. 2024 scores:\n"); print(scores)
cat("\nB. Log-loss change vs baseline F (negative = better), game-level bootstrap 95% CI:\n"); print(ci)

# Joint surfaces: one fit per hand group; average them, weighted by pitch counts.
groups <- sort(unique(m$hand_group))
gj <- rbindlist(lapply(groups, function(g) {
  fit <- readRDS(paste0("models/swing_joint_", g, ".rds"))
  tr  <- m[train23 & hand_group == g]
  tunnel_surface_grid(fit, tr, p0, min_n = 0, template = tr[1])
}))
gj[is.na(n), n := 0]
gj <- gj[!is.na(dp), .(dp = if (sum(n) > 0) sum(dp * n) / sum(n) else NA_real_, n = sum(n)),
         by = .(prev, tunnel_in, platesep_in)]
gj[n < 50, dp := NA]
b <- merge(g_all, gj, by = c("prev", "tunnel_in", "platesep_in"), suffixes = c("_offset", "_joint"))
joint_agree <- b[!is.na(dp_offset) & !is.na(dp_joint),
                 .(cells = .N, correlation = round(cor(dp_offset, dp_joint), 3),
                   mean_abs_diff_pp = round(mean(abs(dp_offset - dp_joint)), 2)), by = prev]
cat("\nB. Surface agreement, joint vs offset fit:\n"); print(joint_agree)

full_grid <- CJ(prev = PREV_OUTS, tunnel_in = seq(0, 25, by = 1), platesep_in = seq(0, 60, by = 2))
gj <- gj[full_grid, on = .(prev, tunnel_in, platesep_in)]
png("output/figures/swing_tunnel_joint.png", width = 2400, height = 600, res = 150)
par(mfrow = c(1, 4), mar = c(4.5, 4.5, 3, 1))
for (o in PREV_OUTS) plot_surface(gj[prev == o], paste("Joint fit | previous:", o))
dev.off()

fwrite(scores,      "output/tables/swing_sequence_joint_scores.csv")
fwrite(ci,          "output/tables/swing_sequence_joint_ci.csv")
fwrite(joint_agree, "output/tables/swing_sequence_joint_agreement.csv")
cat("Done.\n")
