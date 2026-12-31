# 24a_layer2.R
# What: a second sequence layer on top of swing stack r5, from the r5 surrogate diagnosis.
# Why: the probe still finds about -0.003 of sequence information on pitches with a
#   history (2024). Boosted trees (diagnostic only, scripts/_residual_surrogate2.py)
#   reproduce 37% of it from the inputs the r5 layer already has, 55% once the MOVEMENT of
#   the pitches seen is added, 48% with lags 2-3, and 58% from history inputs alone with
#   no interaction with the count or the current pitch. So the missing pieces are inputs,
#   not count interactions: the cloud of movement seen, the pitches two and three back,
#   and interactions among history summaries.
# Model: GAM terms only, as an offset layer on the r5 champion logit (eta_champ).
#   move_pa    te(movement - mean movement seen in this PA)
#   move_all   same, whole game vs this pitcher
#   lag1_move  te(movement - movement of the previous pitch)
#   lag2       pitch two back: plate vector, decision-plane vector, speed difference
#   lag3       pitch three back: same
#   lag2_move  movement vs the pitch two back
#   loc_move   ti(location deviation, movement deviation), ti(speed deviation, vertical movement deviation)
#   lag12      ti(lag-1 vector, lag-2 vector), x and z
#   cur_move   ti(current movement, movement deviation)
#   cen_move   te(mean movement seen, mean location seen): what this batter has been shown
#   dev_pa_all ti(deviation from the game cloud, deviation from this PA's cloud)
#   cen_dev    ti(cloud centre, deviation from it)
# Protocol (as 16a/16b/17a): forward selection, fit on the 2023 selection half, judge on
#   2023 valid (keep iff the game-bootstrap CI excludes 0); final fit on all 2023; one 2024
#   score with game and two-way CIs. 2025 is not read. A kept layer is NOT in the standard
#   stack until a joint refit is approved.
# Output: output/tables/layer2_{selection,final,terms}.csv, models/seencloud/fit_swing_layer2.rds
# Runtime: about 2 h (single process). SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/champion.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
KEY   <- CHAMPION$key
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
llv <- function(y, e) log1p(exp(e)) - y * e

cols <- c(KEY, "split", "y", "batter", "pitcher", "eta_champ", "eta_G", "dev_px_pa", "dev_pz_pa", "dev_velo_pa",
          "lag1_px", "lag1_pz", "dev_dx_all", "dev_dx_pa", "dev_dz_all", "dev_dz_pa", "has_pa", "has_all", "has_l1")
t <- readRDS("models/champion/final_tab_swing_r5.rds")[, ..cols]
sel <- readRDS("data/processed/swing_baseline_repair3_z_eta.rds")[, c(KEY, "in_sel"), with = FALSE]
t <- merge(t, sel, by = KEY); rm(sel)
p <- fread("data/processed/nn_probe_r5/pitches.csv",
           select = c(KEY, "batter", "pitcher", "px", "pz", "dx", "dz", "velo", "pfx_x", "pfx_z"))
setnames(p, c("pfx_x", "pfx_z"), c("mx", "mz"))
if (SMOKE) { set.seed(1); g <- sample(unique(t$game_pk), 300); t <- t[game_pk %in% g]; p <- p[game_pk %in% g] }

setorder(p, game_pk, pitcher, batter, at_bat_number, pitch_number)
G <- c("game_pk", "pitcher", "batter"); PA <- c("game_pk", "at_bat_number")
p[, n_all := seq_len(.N) - 1L, by = G][, n_pa := seq_len(.N) - 1L, by = PA]
for (v in c("mx", "mz")) {
  p[, (paste0("cen_", v)) := (cumsum(get(v)) - get(v)) / pmax(n_all, 1L), by = G]
  p[, (paste0("dev_", v, "_all")) := get(v) - get(paste0("cen_", v))]
  p[, (paste0("dev_", v, "_pa"))  := get(v) - (cumsum(get(v)) - get(v)) / pmax(n_pa, 1L), by = PA]
  p[, (paste0("lag1_", v)) := get(v) - shift(get(v), 1), by = PA]
  p[, (paste0("lag2_", v)) := get(v) - shift(get(v), 2), by = PA]
}
for (v in c("px", "pz", "dx", "dz", "velo")) for (k in 2:3)
  p[, (paste0("lag", k, "_", v)) := get(v) - shift(get(v), k), by = PA]
p[, `:=`(has_l2 = as.numeric(n_pa >= 2), has_l3 = as.numeric(n_pa >= 3))]
for (v in c("px", "pz")) p[, (paste0("cen_", v)) := (cumsum(get(v)) - get(v)) / pmax(n_all, 1L), by = G]
fv <- grep("^dev_m|^lag[123]_|^cen_", names(p), value = TRUE)
for (v in fv) set(p, which(is.na(p[[v]])), v, 0)
set(p, which(p$n_all == 0), c("dev_mx_all", "dev_mz_all", "cen_mx", "cen_mz", "cen_px", "cen_pz"), 0)
set(p, which(p$n_pa == 0), c("dev_mx_pa", "dev_mz_pa"), 0)
t <- merge(t, p[, c(KEY, "mx", "mz", fv, "has_l2", "has_l3"), with = FALSE], by = KEY)
rm(p); invisible(gc())
cat(sprintf("rows %d | has_pa %.3f has_all %.3f has_l2 %.3f has_l3 %.3f\n", nrow(t), mean(t$has_pa), mean(t$has_all), mean(t$has_l2), mean(t$has_l3)))
for (v in c(fv, "mx", "mz")) { q <- quantile(t[[v]][t$split != "test"], c(.005, .995)); set(t, j = v, value = pmin(pmax(t[[v]], q[1]), q[2])) }

te2 <- function(a, b, by, k = 6) sprintf("te(%s, %s, by = %s, k = c(%d, %d))", a, b, by, k, k)
ti2 <- function(a, b, by) sprintf("ti(%s, %s, by = %s, k = c(5, 5))", a, b, by)
BLOCKS <- list(
  move_pa   = te2("dev_mx_pa", "dev_mz_pa", "has_pa"),
  move_all  = te2("dev_mx_all", "dev_mz_all", "has_all"),
  lag1_move = te2("lag1_mx", "lag1_mz", "has_l1"),
  lag2      = c(te2("lag2_px", "lag2_pz", "has_l2"), te2("lag2_dx", "lag2_dz", "has_l2"), "s(lag2_velo, by = has_l2, k = 8)"),
  lag3      = c(te2("lag3_px", "lag3_pz", "has_l3"), te2("lag3_dx", "lag3_dz", "has_l3"), "s(lag3_velo, by = has_l3, k = 8)"),
  lag2_move = te2("lag2_mx", "lag2_mz", "has_l2"),
  loc_move  = c(ti2("dev_px_pa", "dev_mx_pa", "has_pa"), ti2("dev_pz_pa", "dev_mz_pa", "has_pa"),
                ti2("dev_velo_pa", "dev_mz_pa", "has_pa")),
  lag12     = c(ti2("lag1_px", "lag2_px", "has_l2"), ti2("lag1_pz", "lag2_pz", "has_l2")),
  cur_move  = c(ti2("mx", "dev_mx_all", "has_all"), ti2("mz", "dev_mz_all", "has_all")),
  # added after the pair diagnosis (scripts/_residual_surrogate_pairs.py): the largest pair families
  cen_move  = c(te2("cen_mx", "cen_px", "has_all"), te2("cen_mz", "cen_pz", "has_all"), te2("cen_mx", "cen_mz", "has_all")),
  dev_pa_all = c(ti2("dev_dx_all", "dev_dx_pa", "has_pa"), ti2("dev_dz_all", "dev_dz_pa", "has_pa")),
  cen_dev   = c(ti2("cen_px", "dev_dx_all", "has_all"), ti2("cen_pz", "dev_dz_all", "has_all")))

va <- t$split == "valid"
fit_pred <- function(blocks, rows, save = NULL) {
  if (!length(blocks)) return(t$eta_champ)
  fit <- bam(as.formula(paste("y ~ offset(eta_champ) +", paste(unlist(BLOCKS[blocks]), collapse = " + "))),
             family = binomial, data = t[rows], discrete = TRUE)
  if (!is.null(save)) saveRDS(fit, save)
  as.numeric(predict(fit, t, type = "link"))
}
SEL <- list(); kept <- character(0); eta_prev <- t$eta_champ
for (bl in names(BLOCKS)) {
  t0 <- Sys.time(); eta_new <- fit_pred(c(kept, bl), t$in_sel)
  b <- bootstrap_ll_diff(t$y[va], plogis(eta_new[va]), plogis(eta_prev[va]), t$game_pk[va])
  keep <- b[[3]] < 0
  cat(sprintf("[swing] + %-10s (valid): %.6f [%.6f, %.6f] -> %s  (%.1f min)\n", bl, b[[1]], b[[2]], b[[3]],
              if (keep) "keep" else "drop", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  SEL[[bl]] <- data.table(block = bl, diff_valid = b[[1]], ci_low = b[[2]], ci_high = b[[3]], kept = keep)
  if (keep) { kept <- c(kept, bl); eta_prev <- eta_new }
  fwrite(rbindlist(SEL), paste0("output/tables/layer2_selection", sfx, ".csv"))
}
b <- bootstrap_ll_diff(t$y[va], plogis(eta_prev[va]), plogis(t$eta_champ[va]), t$game_pk[va])
cat(sprintf("[swing] kept {%s} vs r5 (valid): %.6f [%.6f, %.6f]\n", paste(kept, collapse = ", "), b[[1]], b[[2]], b[[3]]))
if (length(kept)) {
  save <- sprintf("models/seencloud/fit_swing_layer2%s.rds", sfx)
  t[, eta_new := fit_pred(kept, t$split != "test", save)]
  x <- t[split == "test"]
  dv <- llv(x$y, x$eta_new) - llv(x$y, x$eta_champ)
  bg <- bootstrap_ll_diff(x$y, plogis(x$eta_new), plogis(x$eta_champ), x$game_pk)
  tw <- pigeon_ci(dv, x$batter, x$pitcher, if (SMOKE) 200 else 2000)
  cat(sprintf("[swing] 2024 (%s) vs r5: %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n",
              paste(kept, collapse = "+"), mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  cat(sprintf("[swing] 2024 log loss: r5 %.6f -> with layer %.6f | sequence effect %.6f\n",
              mean(llv(x$y, x$eta_champ)), mean(llv(x$y, x$eta_new)), mean(llv(x$y, x$eta_new) - llv(x$y, x$eta_G))))
  fwrite(data.table(blocks = paste(kept, collapse = "+"), n_2024 = nrow(x), diff = mean(dv), game_lo = bg[[2]], game_hi = bg[[3]],
                    twoway_lo = tw[1], twoway_hi = tw[2]), paste0("output/tables/layer2_final", sfx, ".csv"))
  s <- summary(readRDS(save))$s.table; print(round(s, 3))
  fwrite(data.table(term = rownames(s), s), paste0("output/tables/layer2_terms", sfx, ".csv"))
}
cat("Done.\n")
