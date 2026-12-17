# 04c_whiff_checks.R
# Checks of the whiff-stage sequence result (04b) and the swing/contact split.
#
# A. Replication: refit the whiff sequence model W4 on 2024 only; compare its
#    surfaces with the 2023 fit.
# C. Fatigue: add the pitcher's pitch count in the game. Does the times-faced
#    effect (2nd: -0.16, 3rd+: -0.21 at the whiff stage) survive?
# D. Decomposition: per pitch, P(whiff) = P(swing) x P(whiff | swing). How much
#    of the sequence effect on per-pitch whiffs comes through the swing
#    decision and how much through contact?
# B. Joint fit: whiff baseline F and the sequence terms fitted together
#    (slow, parallel by hand group). Run last.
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

CORES   <- 4
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau    # decision time for sequence features
wspec   <- readRDS("models/whiff_spec.rds"); tau_w <- wspec$best_tau
key  <- c("game_pk", "at_bat_number", "pitch_number")
OUT3 <- c("swung", "ball", "cstr")
mem  <- function(pre) c(paste0("has_", pre, "_", OUT3), paste0(pre, "_tun_", OUT3), paste0(pre, "_sep_", OUT3))

# ---- Sequence features for every pitch --------------------------------------
d <- readRDS("data/processed/pitches.rds")
d <- setalloccol(d)
add_nearest_memory(d, tau_seq)
add_prev_pa_memory(d, tau_seq)
setorder(d, game_pk, at_bat_number, pitch_number)
d[, pitch_count := seq_len(.N), by = .(game_pk, pitcher)]   # pitcher's pitches so far in the game
extra <- c(mem("nn"), mem("pnn"), "times_faced", "pitch_count")
feat  <- d[, c(key, extra), with = FALSE]

attach_extra <- function(t) { t[feat, on = key, (extra) := mget(paste0("i.", extra))]; t }
sw <- attach_extra(build_sequence_table(tau_seq))                                       # swing stage
wh <- attach_extra(build_sequence_table(tau_seq, base_file = "data/processed/whiff_baseline_eta.rds"))
stopifnot(!anyNA(sw[, ..extra]), !anyNA(wh[, ..extra]))

core <- "s(surprisal, by = two_strikes, k = 8) + same_type + s(dvelo, k = 8)"
lag1 <- paste0("te(tunnel_in, platesep_in, by = prev_", PREV_OUTS, ", k = c(6, 6))", collapse = " + ")
nn   <- function(pre) paste0("te(", pre, "_tun_", OUT3, ", ", pre, "_sep_", OUT3, ", by = has_", pre, "_", OUT3,
                             ", k = c(6, 6))", collapse = " + ")
seq_terms <- paste(core, lag1, nn("nn"), "times_faced", nn("pnn"), sep = " + ")
form_seq  <- as.formula(paste("y ~ 1 + offset(eta) +", seq_terms))
form_seqF <- as.formula(paste("y ~ 1 + offset(eta) +", seq_terms, "+ s(pitch_count, k = 8)"))
fitb <- function(f, data) bam(f, family = binomial, data = data, discrete = TRUE, nthreads = 2)

wtr <- wh[split != "test"]; wte <- wh[split == "test"]
str <- sw[split != "test"]; ste <- sw[split == "test"]

# ============================== A. Replication ===============================
cat("A. Whiff sequence model: 2023 fit and 2024-only fit\n")
fw23 <- fitb(form_seq, wtr)
fw24 <- fitb(form_seq, wte)
p0w  <- mean(wtr$y)

surf <- function(fit, data) {
  tpl <- data[1]
  g1  <- tunnel_surface_grid(fit, data, p0w, template = tpl)
  g1[, surface := paste0("prev_", prev)]
  g2  <- rbindlist(lapply(c(paste0("nn_", OUT3), "pnn_swung"), function(s) {
    pre <- sub("_.*", "", s); o <- sub(".*_", "", s)
    g <- lag_surface_grid(fit, data, p0w, paste0(pre, "_tun_", o), paste0(pre, "_sep_", o),
                          paste0("has_", pre, "_", o), paste0("has_", pre, "_", OUT3))
    g[, surface := s]
  }))
  rbind(g1[, .(surface, tunnel_in, platesep_in, dp)], g2[, .(surface, tunnel_in, platesep_in, dp)])
}
s23 <- surf(fw23, wtr); s24 <- surf(fw24, wte)
both <- merge(s23, s24, by = c("surface", "tunnel_in", "platesep_in"), suffixes = c("_23", "_24"))
rep_stats <- both[!is.na(dp_23) & !is.na(dp_24),
                  .(cells = .N, correlation = round(cor(dp_23, dp_24), 3),
                    mean_abs_diff_pp = round(mean(abs(dp_23 - dp_24)), 2)), by = surface]
cat("Surface agreement, whiff stage, 2023 vs 2024 fit:\n"); print(rep_stats)

dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
show <- c("prev_whiff", "prev_foul", "nn_swung", "nn_cstr", "pnn_swung")
png("output/figures/whiff_replication.png", width = 3000, height = 1200, res = 150)
par(mfrow = c(2, 5), mar = c(4.5, 4.5, 3, 1))
for (yr in c("2023", "2024")) for (s in show) {
  g <- if (yr == "2023") s23[surface == s] else s24[surface == s]
  plot_surface(copy(g), paste(yr, "fit | whiff |", s))
}
dev.off()

# =============================== C. Fatigue ==================================
cat("\nC. Times-faced level shifts with and without the pitcher's pitch count (logit)\n")
tf <- function(fit) summary(fit)$p.table[grepl("times_faced", rownames(summary(fit)$p.table)), 1:2]
fwF <- fitb(form_seqF, wtr)
fs  <- fitb(form_seq, str)
fsF <- fitb(form_seqF, str)
cat("Whiff stage, without pitch count:\n"); print(tf(fw23))
cat("Whiff stage, with pitch count:\n");    print(tf(fwF))
cat("Swing stage, without pitch count:\n"); print(tf(fs))
cat("Swing stage, with pitch count:\n");    print(tf(fsF))

# ============================ D. Decomposition ===============================
cat("\nD. Swing / contact decomposition of the sequence effect on per-pitch whiffs (2024)\n")
# Whiff baseline score for EVERY 2024 pitch (also those not swung at), from
# the 04a group fits, with inputs clamped to the whiff sample's bounds.
mw   <- prepare_swing_features(d, stage = "whiff"); set_projection(mw, tau_w)
mall <- prepare_swing_features(d, stage = "swing"); set_projection(mall, tau_w)
ccols <- c("plate_x", "plate_z_norm", "plate_x_arm", "pfx_x_arm", "pfx_z", "release_speed",
           "proj_x", "proj_z_norm", "proj_x_arm", "late_x_arm", "late_z")
for (v in ccols) {
  b <- quantile(mw[split == "train", get(v)], c(.005, .995), na.rm = TRUE)
  set(mall, j = v, value = pmin(pmax(mall[[v]], b[1]), b[2]))
}
groups <- sort(unique(mall$hand_group))
mall[, eta_w0 := NA_real_]
for (g in groups) {
  fit <- readRDS(paste0("models/whiff_F_", g, ".rds"))
  tr  <- droplevels(mw[game_year == 2023 & hand_group == g])
  idx <- which(mall$split == "test" & mall$hand_group == g)
  set(mall, i = idx, j = "eta_w0", value = predict_with_unseen(fit, tr, mall[idx], RE3, type = "link"))
}
dec <- copy(ste)
dec[mall, on = key, eta_w0 := i.eta_w0]
stopifnot(!anyNA(dec$eta_w0))
rm(mall); invisible(gc())

s0 <- plogis(dec$eta)
s1 <- as.numeric(predict(fs, newdata = dec, type = "response"))
w0 <- plogis(dec$eta_w0)
dw <- copy(dec)[, eta := eta_w0]
w1 <- as.numeric(predict(fw23, newdata = dw, type = "response"))

a <- log(s1) - log(s0)          # swing channel
b <- log(w1) - log(w0)          # contact channel
tot <- a + b
dec_tab <- data.table(
  quantity = c("mean |change| in log P(whiff), total", "  through the swing decision", "  through contact",
               "share of variance: swing", "share of variance: contact", "share of variance: 2 x covariance",
               "correlation of the two channels",
               "mean |change| in P(whiff per pitch), pp: total", "  swing channel", "  contact channel"),
  value = c(mean(abs(tot)), mean(abs(a)), mean(abs(b)),
            var(a) / var(tot), var(b) / var(tot), 2 * cov(a, b) / var(tot), cor(a, b),
            100 * mean(abs(s1 * w1 - s0 * w0)), 100 * mean(abs((s1 - s0) * w0)), 100 * mean(abs(s0 * (w1 - w0)))))
dec_tab[, value := signif(value, 3)]
print(dec_tab)

# ============================== B. Joint fit =================================
cat("\nB. Joint fit of whiff baseline F + sequence terms\n")
seq_cols <- c("surprisal", "same_type", "dvelo", "tunnel_in", "platesep_in", paste0("prev_", PREV_OUTS),
              mem("nn"), mem("pnn"), "times_faced")
mw[wh, on = key, (seq_cols) := mget(paste0("i.", seq_cols))]
stopifnot(!anyNA(mw[, ..seq_cols]))
rm(d, sw, feat); invisible(gc())

f_terms    <- attr(terms(wspec$formulas$F), "term.labels")
form_joint <- as.formula(paste("y ~", paste(f_terms, collapse = " + "), "+", seq_terms))
eta_joint  <- fit_by_group(mw, form_joint, mw$game_year == 2023, mw$split == "test", CORES, "models/whiff_joint")

te <- mw[split == "test", c(key, "y"), with = FALSE][, p_joint := plogis(eta_joint)]
te[wte, on = key, p_base := plogis(i.eta)]
p_off <- data.table(wte[, ..key], p_off = as.numeric(predict(fw23, newdata = wte, type = "response")))
te[p_off, on = key, p_offset := i.p_off]
stopifnot(!anyNA(te[, .(p_joint, p_base, p_offset)]))

scores <- score_table(te$y, list(baseline_F = te$p_base, offset_W4 = te$p_offset, joint_W4 = te$p_joint))
ci <- rbindlist(list(
  data.table(comparison = "offset_W4_vs_F", t(bootstrap_ll_diff(te$y, te$p_offset, te$p_base, te$game_pk))),
  data.table(comparison = "joint_W4_vs_F",  t(bootstrap_ll_diff(te$y, te$p_joint,  te$p_base, te$game_pk)))
))
setnames(ci, c("comparison", "diff", "ci_low", "ci_high"))
print(scores); print(ci)

fwrite(rep_stats, "output/tables/whiff_replication.csv")
fwrite(dec_tab,   "output/tables/whiff_decomposition.csv")
fwrite(ci,        "output/tables/whiff_joint_ci.csv")
cat("Done.\n")
