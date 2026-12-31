# 24b_cen_move_placebo.R
# What: placebo for the one block kept in 24a (cen_move = mean movement x mean location of
#   the pitches this batter has seen from this pitcher today).
# Why: the block does not involve the current pitch, so it may only describe the pitcher
#   (his mix that day) or the matchup, not what the batter experienced. Earlier placebos
#   (11d, 09b PHASE=placebo) separated these with pitches thrown to OTHER batters.
# Model: same terms, three versions, offset on the r5 champion, 2023 selection half -> valid:
#   own      centroid of the pitches this batter saw (24a)
#   other    centroid of this pitcher's earlier pitches in this game to OTHER batters of the
#            same side (before this PA)
#   both     own + other; "own | other" = both vs other is the batter's own experience
# No 2024 scoring beyond what 24a did, no 2025. Runtime: minutes.
library(data.table); library(mgcv)
source("R/evaluation.R"); source("R/champion.R")
KEY <- CHAMPION$key
t <- readRDS("models/champion/final_tab_swing_r5.rds")[, c(KEY, "split", "y", "eta_champ"), with = FALSE]
t <- merge(t, readRDS("data/processed/swing_baseline_repair3_z_eta.rds")[, c(KEY, "in_sel"), with = FALSE], by = KEY)
p <- fread("data/processed/nn_probe_r5/pitches.csv", select = c(KEY, "batter", "pitcher", "same_hand", "px", "pz", "pfx_x", "pfx_z"))
setnames(p, c("pfx_x", "pfx_z"), c("mx", "mz"))
setorder(p, game_pk, pitcher, at_bat_number, pitch_number)
V <- c("px", "pz", "mx", "mz")
# own: this batter's earlier pitches from this pitcher today
p[, n_own := seq_len(.N) - 1L, by = .(game_pk, pitcher, batter)]
for (v in V) p[, (paste0("own_", v)) := (cumsum(get(v)) - get(v)) / pmax(n_own, 1L), by = .(game_pk, pitcher, batter)]
# other: PA-level sums, cumulated over the pitcher's PAs vs this side, minus this batter's own PAs
pa <- p[, c(list(n = .N), lapply(.SD, sum)), by = .(game_pk, pitcher, same_hand, batter, at_bat_number), .SDcols = V]
setorder(pa, game_pk, pitcher, same_hand, at_bat_number)
for (v in c("n", V)) {
  pa[, (paste0("g_", v)) := cumsum(get(v)) - get(v), by = .(game_pk, pitcher, same_hand)]
  pa[, (paste0("b_", v)) := cumsum(get(v)) - get(v), by = .(game_pk, pitcher, same_hand, batter)]
}
pa[, n_oth := g_n - b_n]
for (v in V) pa[, (paste0("oth_", v)) := (get(paste0("g_", v)) - get(paste0("b_", v))) / pmax(n_oth, 1L)]
p <- merge(p, pa[, c("game_pk", "pitcher", "batter", "at_bat_number", "n_oth", paste0("oth_", V)), with = FALSE],
           by = c("game_pk", "pitcher", "batter", "at_bat_number"))
p[, `:=`(has_own = as.numeric(n_own > 0), has_oth = as.numeric(n_oth > 0))]
t <- merge(t, p[, c(KEY, "has_own", "has_oth", "n_own", "n_oth", paste0("own_", V), paste0("oth_", V)), with = FALSE], by = KEY)
cat(sprintf("rows %d | has_own %.3f (median n %d) | has_oth %.3f (median n %d)\n", nrow(t), mean(t$has_own),
            median(t$n_own[t$has_own == 1]), mean(t$has_oth), median(t$n_oth[t$has_oth == 1])))
for (v in c(paste0("own_", V), paste0("oth_", V))) {
  h <- t[[if (startsWith(v, "own")) "has_own" else "has_oth"]] == 1
  q <- quantile(t[[v]][t$split != "test" & h], c(.005, .995)); set(t, j = v, value = fifelse(h, pmin(pmax(t[[v]], q[1]), q[2]), 0))
}
tm <- function(a) sprintf(c("te(%1$s_mx, %1$s_px, by = has_%1$s, k = c(6, 6))", "te(%1$s_mz, %1$s_pz, by = has_%1$s, k = c(6, 6))",
                            "te(%1$s_mx, %1$s_mz, by = has_%1$s, k = c(6, 6))"), a)
TERMS <- list(own = tm("own"), other = tm("oth"), both = c(tm("own"), tm("oth")))
va <- t$split == "valid"
eta <- lapply(TERMS, function(tt) {
  f <- bam(as.formula(paste("y ~ offset(eta_champ) +", paste(tt, collapse = " + "))), family = binomial, data = t[in_sel == TRUE], discrete = FALSE)   # discrete = TRUE mis-fits "both" (worse than the offset in-sample)
  print(round(summary(f)$s.table, 2)); as.numeric(predict(f, t, type = "link")) })
eta$r5 <- t$eta_champ
ll <- function(y, e) mean(log1p(exp(e)) - y * e)
for (nm in c("sel", "valid")) { s <- if (nm == "sel") t$in_sel else va
  cat(sprintf("[%s] log loss: r5 %.6f own %.6f other %.6f both %.6f\n", nm, ll(t$y[s], eta$r5[s]), ll(t$y[s], eta$own[s]), ll(t$y[s], eta$other[s]), ll(t$y[s], eta$both[s]))) }
stopifnot(ll(t$y[t$in_sel], eta$both[t$in_sel]) <= ll(t$y[t$in_sel], eta$own[t$in_sel]) + 1e-6)   # nested model cannot fit worse in-sample
R <- rbindlist(lapply(list(c("own", "r5"), c("other", "r5"), c("both", "r5"), c("both", "other"), c("both", "own")), function(k) {
  b <- bootstrap_ll_diff(t$y[va], plogis(eta[[k[1]]][va]), plogis(eta[[k[2]]][va]), t$game_pk[va])
  cat(sprintf("[valid] %-5s vs %-5s: %.6f [%.6f, %.6f]\n", k[1], k[2], b[[1]], b[[2]], b[[3]]))
  data.table(model = k[1], versus = k[2], diff_valid = b[[1]], ci_low = b[[2]], ci_high = b[[3]]) }))
fwrite(R, "output/tables/layer2_cen_move_placebo.csv")
cat("Done.\n")
