# 15a_batter_day.R
# The batter's state on the day, as a layer of its own on the r2 champion.
# Why: the neural probe still finds -0.003 to -0.004 of log loss in the earlier
# pitches (09b on r2), and the gain is there on the first pitch of a later
# plate appearance too, so part of it is not about pitch-to-pitch memory at
# all: it is how this batter is swinging and making contact today. That is
# useful and has to be modelled, but it is not a sequencing effect, so it gets
# its own layer between the champion and anything added to the sequence block.
# Features, from EARLIER PLATE APPEARANCES of this batter in this game (any
# pitcher), using champion residuals r = y - p:
#   bd_sw  shrunken mean swing residual   sum(r_swing) / (n_pitches + 5)
#   bd_wh  shrunken mean whiff residual   sum(r_whiff) / (n_swings + 5)
# Blocks (forward selection, 2023 selection half -> 2023 valid, as 13a/13e):
#   day_swing  s(bd_sw, by = has_bd)      day_whiff  s(bd_wh, by = has_bdw)
# Then, on top of the day layer and reported separately (this one IS about the
# plate appearance, so it belongs to the sequence side):
#   pa_resid   s(pa_sw, by = has_pa)  cumulative swing residual inside the PA
# Final: day layer fitted on all 2023, scored once on 2024 (game + two-way CI).
# Caveat: the champion was fitted on 2023 train + valid, so 2023 residuals are
# in-sample and 2024 residuals are not; the valid judgement is conservative.
# Output: output/tables/batter_day_{selection,final}.csv, models/batterday/,
#         data/processed/nn_probe_r2day/target_<stage>.csv (probe offset).
# Runtime ~10 min (one bam per block, single process). SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/champion.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
KEY   <- CHAMPION$key
dir.create("models/batterday", showWarnings = FALSE, recursive = TRUE)
dir.create("data/processed/nn_probe_r2day", showWarnings = FALSE, recursive = TRUE)
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
llv <- function(y, e) log1p(exp(e)) - y * e

cols <- c(KEY, "split", "y", "batter", "pitcher", "eta_G", "eta_champ")
T <- lapply(c(swing = "swing", whiff = "whiff"), function(s) readRDS(CHAMPION_R2$tab[[s]])[, ..cols])
if (SMOKE) { set.seed(1); g <- sample(unique(T$swing$game_pk), 300); T <- lapply(T, function(x) x[game_pk %in% g]) }

# residuals of every modelled pitch, then sums over earlier PAs / earlier pitches of the PA
r <- merge(T$swing[, c(KEY, "batter", "y", "eta_champ"), with = FALSE][, .(game_pk, at_bat_number, pitch_number, batter, r_sw = y - plogis(eta_champ))],
           T$whiff[, .(game_pk, at_bat_number, pitch_number, r_wh = y - plogis(eta_champ))], by = KEY, all.x = TRUE)
setorder(r, game_pk, batter, at_bat_number, pitch_number)
r[, `:=`(pa_sum = cumsum(r_sw) - r_sw, pa_n = seq_len(.N) - 1L), by = .(game_pk, batter, at_bat_number)]
pa <- r[, .(s_sw = sum(r_sw), n_sw = .N, s_wh = sum(r_wh, na.rm = TRUE), n_wh = sum(!is.na(r_wh))), by = .(game_pk, batter, at_bat_number)]
pa[, `:=`(S_sw = cumsum(s_sw) - s_sw, N_sw = cumsum(n_sw) - n_sw, S_wh = cumsum(s_wh) - s_wh, N_wh = cumsum(n_wh) - n_wh), by = .(game_pk, batter)]
r <- merge(r, pa[, .(game_pk, batter, at_bat_number, S_sw, N_sw, S_wh, N_wh)], by = c("game_pk", "batter", "at_bat_number"))
r[, `:=`(bd_sw = S_sw / (N_sw + 5), has_bd = as.numeric(N_sw > 0), bd_wh = S_wh / (N_wh + 5), has_bdw = as.numeric(N_wh > 0),
         pa_sw = pa_sum / (pa_n + 3), has_pa = as.numeric(pa_n > 0))]
feat <- r[, c(KEY, "bd_sw", "has_bd", "bd_wh", "has_bdw", "pa_sw", "has_pa", "N_sw", "N_wh"), with = FALSE]
cat(sprintf("pitches %d | with earlier PA %.1f%% | with earlier swings %.1f%% | sd bd_sw %.3f, bd_wh %.3f\n",
            nrow(feat), 100 * mean(feat$has_bd), 100 * mean(feat$has_bdw), sd(feat$bd_sw[feat$has_bd == 1]), sd(feat$bd_wh[feat$has_bdw == 1])))

BLOCKS <- c(day_swing = "s(bd_sw, by = has_bd, k = 8)", day_whiff = "s(bd_wh, by = has_bdw, k = 8)", pa_resid = "s(pa_sw, by = has_pa, k = 8)")
SEL <- list(); FIN <- list()
for (stage in c("whiff", "swing")) {
  cat("\n====", stage, "====\n")
  sel <- readRDS(sprintf("data/processed/%s_baseline_repair_eta.rds", stage))[, c(KEY, "in_sel"), with = FALSE]
  t <- merge(merge(T[[stage]], feat, by = KEY), sel, by = KEY)
  stopifnot(nrow(t) == nrow(T[[stage]]))
  for (v in c("bd_sw", "bd_wh", "pa_sw")) {          # clamp to the 2023 0.5-99.5% range
    q <- quantile(t[[v]][t$split != "test"], c(.005, .995)); set(t, j = v, value = pmin(pmax(t[[v]], q[1]), q[2]))
  }
  va <- t$split == "valid"
  fit_pred <- function(blocks, rows, off, save = NULL) {
    fit <- bam(as.formula(paste("y ~ offset(off) +", paste(BLOCKS[blocks], collapse = " + "))), family = binomial,
               data = cbind(t, off = off)[rows], discrete = TRUE)
    if (!is.null(save)) saveRDS(fit, save)
    as.numeric(predict(fit, cbind(t, off = off), type = "link"))
  }
  judge <- function(new, old, label) {
    b <- bootstrap_ll_diff(t$y[va], plogis(new[va]), plogis(old[va]), t$game_pk[va])
    keep <- b[[3]] < 0 || nzchar(Sys.getenv("FORCE"))
    cat(sprintf("[%s] + %-9s (valid): %.6f [%.6f, %.6f] -> %s\n", stage, label, b[[1]], b[[2]], b[[3]], if (keep) "keep" else "drop"))
    SEL[[paste(stage, label)]] <<- data.table(stage = stage, block = label, diff_valid = b[[1]], ci_low = b[[2]], ci_high = b[[3]], kept = keep)
    keep
  }
  kept <- character(0); eta_prev <- t$eta_champ
  for (bl in c("day_swing", "day_whiff")) {
    eta_new <- fit_pred(c(kept, bl), t$in_sel, t$eta_champ)
    if (judge(eta_new, eta_prev, bl)) { kept <- c(kept, bl); eta_prev <- eta_new }
  }
  judge(fit_pred("pa_resid", t$in_sel, eta_prev), eta_prev, "pa_resid")
  fwrite(rbindlist(SEL), paste0("output/tables/batter_day_selection", sfx, ".csv"))
  t[, eta_day := eta_champ]
  if (length(kept)) {
    save <- sprintf("models/batterday/fit_%s%s.rds", stage, sfx)
    t[, eta_day := fit_pred(kept, t$split != "test", t$eta_champ, save)]
    te <- t[split == "test"]
    dv <- llv(te$y, te$eta_day) - llv(te$y, te$eta_champ)
    bg <- bootstrap_ll_diff(te$y, plogis(te$eta_day), plogis(te$eta_champ), te$game_pk)
    tw <- pigeon_ci(dv, te$batter, te$pitcher, if (SMOKE) 200 else 2000)
    cat(sprintf("[%s] 2024 day layer (%s) vs champion: %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n",
                stage, paste(kept, collapse = "+"), mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
    for (h in list(c("first pitch of a later PA", "has_bd == 1 & has_pa == 0"), c("later in the PA", "has_pa == 1"), c("no earlier PA", "has_bd == 0")))
      cat(sprintf("    %-26s n %6d  diff %.6f\n", h[1], te[eval(parse(text = h[2])), .N], mean(dv[te[, eval(parse(text = h[2]))]])))
    fit <- readRDS(save); print(round(summary(fit)$s.table, 3))
    g <- data.table(bd_sw = seq(min(t$bd_sw), max(t$bd_sw), length.out = 9), has_bd = 1, bd_wh = 0, has_bdw = 0, off = 0)
    g2 <- data.table(bd_sw = 0, has_bd = 0, bd_wh = seq(min(t$bd_wh), max(t$bd_wh), length.out = 9), has_bdw = 1, off = 0)
    if ("day_swing" %in% kept) { cat("logit shift along bd_sw:\n"); print(round(rbind(bd_sw = g$bd_sw, logit = predict(fit, g, type = "link")), 3)) }
    if ("day_whiff" %in% kept) { cat("logit shift along bd_wh:\n"); print(round(rbind(bd_wh = g2$bd_wh, logit = predict(fit, g2, type = "link")), 3)) }
    FIN[[stage]] <- data.table(stage = stage, blocks = paste(kept, collapse = "+"), n_2024 = nrow(te), diff = mean(dv),
                               game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
    fwrite(rbindlist(FIN), paste0("output/tables/batter_day_final", sfx, ".csv"))
  }
  if (!SMOKE) fwrite(t[, .(game_pk, at_bat_number, pitch_number, split, y, eta_G = eta_champ, eta_champ = eta_day, batter, pitcher)],
                     sprintf("data/processed/nn_probe_r2day/target_%s.csv", stage))
}
cat("Done.\n")
