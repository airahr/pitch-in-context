# 11e_audit_se_amplitude.R
# Audit follow-ups E2, E7, E12 (2026-12-20). Cheap: glms, one small bam, correlations.
#
#  E2  cluster-robust SEs for the parametric claims. Every level-shift claim was
#      a glm with the baseline score as offset and naive SEs; pitches within a
#      game are not independent. Same glms, SEs by game (sandwich::vcovCL).
#      take:  level shift after each previous outcome (gambler's fallacy), on
#             T3 (all / borderline) and on T3 + umpire memory (borderline)
#      take, swing: times_faced with a pitch-count spline
#      swing: level shift after each previous outcome
#  E7  "30x per pitch on borderline pitches" (06e) compared log-loss gains, and
#      a log-loss gain scales with p(1-p): the same logit effect is worth many
#      times more on a 50:50 pitch than on an obvious one. Refit umpire memory
#      with separate surfaces for borderline and obvious current pitches and
#      compare the LOGIT amplitude (sd of the fitted contribution).
#  E12 batter commit distance vs bat tracking, controlling for chase rate
#      (partial correlations; 08s reported raw ones).
#
# Time-stack features (tau_seq) as in the original claims. Runtime ~30-40 min.
# Output: output/tables/audit_cluster_se.csv, audit_border_amplitude.csv,
#         audit_tracking_pcor.csv.  SMOKE=1: 300 games per year.

library(data.table)
library(mgcv)
library(sandwich)
library(splines)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
KEY <- c("game_pk", "at_bat_number", "pitch_number")

p <- readRDS("data/processed/pitches.rds")
p <- setalloccol(p)
if (SMOKE) {
  set.seed(1)
  keep <- p[, .(g = unique(game_pk)), by = game_year][, .(g = sample(g, min(300, .N))), by = game_year]$g
  p <- p[game_pk %in% keep]
}
setorder(p, game_pk, at_bat_number, pitch_number)
add_prev_outcome(p)
p[, pitch_count := seq_len(.N), by = .(game_pk, pitcher)]
p[, tf_raw := frank(at_bat_number, ties.method = "dense"), by = .(game_pk, pitcher, batter)]
p[, times_faced := factor(pmin(tf_raw, 3L))]
p[, prev_f := relevel(factor(fifelse(is.na(prev_out), "none", as.character(prev_out))), ref = "none")]

# glm with a fixed offset; naive and game-clustered SEs of the chosen coefficients
robust <- function(data, rhs, off, pick, label) {
  data <- data[is.finite(get(off))]
  f <- glm(as.formula(paste("y ~", rhs, "+ offset(", off, ")")), family = binomial, data = data)
  V <- vcovCL(f, cluster = data$game_pk)
  i <- grep(pick, names(coef(f)))
  data.table(claim = label, term = names(coef(f))[i], n = nrow(data), est = coef(f)[i],
             se_naive = sqrt(diag(vcov(f)))[i], se_game = sqrt(diag(V))[i])
}

# ---- E2: take stage ------------------------------------------------------------------
cat("==== E2: cluster-robust SEs ====\n")
tk <- readRDS("data/processed/take_baseline_ump_eta.rds")
tk <- merge(tk, p[, c(KEY, "prev_f", "times_faced", "pitch_count", "game_year"), with = FALSE], by = KEY)
tk[, border := plogis(eta_T3) > 0.2 & plogis(eta_T3) < 0.8]
se <- list(
  robust(tk, "prev_f", "eta_T3", "prev_f", "take: level shift | T3, all pitches"),
  robust(tk[border == TRUE], "prev_f", "eta_T3", "prev_f", "take: level shift | T3, borderline"),
  robust(tk[border == TRUE], "prev_f", "eta_best", "prev_f", "take: level shift | T3 + umpire memory, borderline"),
  robust(tk, "times_faced", "eta_best", "times_faced", "take: times faced, no pitch count"),
  robust(tk, "times_faced + ns(pitch_count, 5)", "eta_best", "times_faced", "take: times faced + pitch count"))

# ---- E2: swing stage -----------------------------------------------------------------
sw <- readRDS("models/memfull/tab_swing.rds")[, c(KEY, "y", "eta_G"), with = FALSE]
sw <- merge(sw, p[, c(KEY, "prev_f", "times_faced", "pitch_count"), with = FALSE], by = KEY)
se <- c(se, list(
  robust(sw, "prev_f", "eta_G", "prev_f", "swing: level shift | eta_G"),
  robust(sw, "times_faced", "eta_G", "times_faced", "swing: times faced, no pitch count"),
  robust(sw, "times_faced + ns(pitch_count, 5)", "eta_G", "times_faced", "swing: times faced + pitch count")))
se <- rbindlist(se)
se[, `:=`(inflation = se_game / se_naive, z_naive = est / se_naive, z_game = est / se_game)]
num <- c("est", "se_naive", "se_game", "inflation", "z_naive", "z_game")
print(copy(se)[, (num) := lapply(.SD, round, 3), .SDcols = num], nrows = 100)
rm(sw); invisible(gc())

# ---- E7: logit amplitude of umpire memory, borderline vs obvious ---------------------
cat("\n==== E7: umpire memory, logit amplitude by current-pitch type ====\n")
add_umpire_memory(p, tau_seq)
um <- c("has_unn_cstr", "has_unn_ball", "unn_tun_cstr", "unn_sep_cstr", "unn_tun_ball", "unn_sep_ball")
tk <- merge(tk, p[, c(KEY, um), with = FALSE], by = KEY)
tr <- tk[split %in% c("train", "valid")]
for (v in um[3:6]) { hi <- quantile(tr[[v]], 0.995); tk[get(v) > hi, (v) := hi] }
for (o in c("cstr", "ball")) {
  tk[, paste0("hb_", o) := get(paste0("has_unn_", o)) * border]
  tk[, paste0("ho_", o) := get(paste0("has_unn_", o)) * (1 - border)]
}
tr <- tk[split %in% c("train", "valid")]; te <- tk[split == "test"]
surf <- function(h, o) sprintf("%s_%s + te(unn_tun_%s, unn_sep_%s, by = %s_%s, k = c(6, 6))", h, o, o, o, h, o)
f7 <- as.formula(paste("y ~ offset(eta_T3) +", paste(c(surf("hb", "cstr"), surf("hb", "ball"),
                                                       surf("ho", "cstr"), surf("ho", "ball")), collapse = " + ")))
fit7 <- bam(f7, family = binomial, data = tr, discrete = TRUE, nthreads = 2)
te[, eta_u := as.numeric(predict(fit7, newdata = te, type = "link", discrete = TRUE))]
te[, delta := eta_u - eta_T3]
ll_row <- function(y, e) { q <- plogis(e); -(y * log(q) + (1 - y) * log(1 - q)) }
te[, gain := ll_row(y, eta_u) - ll_row(y, eta_T3)]
amp <- te[, .(n = .N, ll_gain = mean(gain), logit_sd = sd(delta), logit_mean_abs = mean(abs(delta)),
              p_var = mean(plogis(eta_T3) * (1 - plogis(eta_T3))),
              expected_gain = -0.5 * mean(delta^2 * plogis(eta_T3) * (1 - plogis(eta_T3)))), by = border]
amp[, type := fifelse(border, "borderline", "obvious")]
print(amp)
b <- amp[border == TRUE]; o <- amp[border == FALSE]
cat(sprintf("\nlog-loss gain per pitch, borderline / obvious: %.1fx\n", b$ll_gain / o$ll_gain))
cat(sprintf("  of which p(1-p) arithmetic: %.1fx  (%.3f vs %.3f)\n", b$p_var / o$p_var, b$p_var, o$p_var))
cat(sprintf("  logit amplitude (sd of the memory contribution): %.2fx  (%.3f vs %.3f)\n",
            b$logit_sd / o$logit_sd, b$logit_sd, o$logit_sd))
cat(sprintf("  squared-amplitude ratio: %.1fx\n", (b$logit_sd / o$logit_sd)^2))
print(summary(fit7)$s.table)

# ---- E12: commit distance vs tracking, controlling for chase -------------------------
cat("\n==== E12: partial correlations given chase rate ====\n")
p[, zn := (plate_z - sz_bot) / (sz_top - sz_bot)]
ch <- p[!is.na(plate_x) & !is.na(zn) & (abs(plate_x) > 0.83 | zn < 0 | zn > 1),
        .(chase = mean(is_swing), n_out = .N), by = batter]
bd <- merge(fread("output/tables/batter_D_pooled.csv"), ch, by = "batter")
vars <- intersect(c("bat_speed", "swing_length", "attack_angle", "swing_path_tilt", "intercept_y", "iy_sd"), names(bd))
pc <- rbindlist(lapply(vars, function(v) {
  x <- bd[!is.na(get(v)) & !is.na(D_bar) & !is.na(chase)]
  if (nrow(x) < 30) return(NULL)
  r  <- cor.test(x$D_bar, x[[v]])
  rp <- cor.test(resid(lm(D_bar ~ chase, x)), resid(lm(reformulate("chase", v), x)))
  data.table(variable = v, n = nrow(x), r = r$estimate, p = r$p.value, r_given_chase = rp$estimate,
             p_given_chase = rp$p.value, r_chase_D = cor(x$D_bar, x$chase), r_chase_var = cor(x[[v]], x$chase))
}))
print(pc, digits = 3)

if (!SMOKE) {
  fwrite(se,  "output/tables/audit_cluster_se.csv")
  fwrite(amp, "output/tables/audit_border_amplitude.csv")
  fwrite(pc,  "output/tables/audit_tracking_pcor.csv")
}
cat("Done.\n")
