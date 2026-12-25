# 16a_seen_cloud.R
# "The cloud of pitches seen" as a candidate sequence block on the r2 champion.
# Why: the surrogate diagnosis (_residual_surrogate.py) says the part of the probe's gain
# that hand-made summaries can recover sits mostly in (a) where the current pitch is
# relative to the CENTROID of the pitches this batter has seen, and (b) the difference
# vectors to the last three pitches in order. Outcome tallies and pitch mix add nothing.
# The champion only knows the nearest pitch per outcome class and lag-1 distances.
# Features (inches, x mirrored by batter side as in 09a; from data/processed/nn_probe/pitches.csv):
#   dev_*_pa   current minus mean of earlier pitches of this PA (plate px,pz; decision dx,dz)
#   dev_*_all  same over all earlier pitches of this game x pitcher x batter, plus velo
#   lagK_*     current minus the K-th previous pitch of this PA (K = 1, 2, 3)
# Blocks, forward selection (fit on the 2023 selection half, judge on 2023 valid, keep iff
# the game-bootstrap CI excludes 0), then one fit on all 2023 and one 2024 score with
# game and two-way (batter x pitcher) CIs. No 2025 data.
# Output: output/tables/seen_cloud_{selection,final}.csv, models/seencloud/fit_<stage>.rds
# Runtime ~20 min (single process). SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/champion.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
KEY   <- CHAMPION$key
dir.create("models/seencloud", showWarnings = FALSE, recursive = TRUE)
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
llv <- function(y, e) log1p(exp(e)) - y * e

cols <- c(KEY, "split", "y", "batter", "pitcher", "eta_champ")
T <- lapply(c(swing = "swing", whiff = "whiff"), function(s) readRDS(CHAMPION_R2$tab[[s]])[, ..cols])
p <- fread("data/processed/nn_probe/pitches.csv", select = c(KEY, "batter", "pitcher", "px", "pz", "dx", "dz", "velo"))
if (SMOKE) { set.seed(1); g <- sample(unique(T$swing$game_pk), 300); T <- lapply(T, function(x) x[game_pk %in% g]); p <- p[game_pk %in% g] }

setorder(p, game_pk, pitcher, batter, at_bat_number, pitch_number)
V <- c("px", "pz", "dx", "dz", "velo")
p[, n_all := seq_len(.N) - 1L, by = .(game_pk, pitcher, batter)]
p[, n_pa := seq_len(.N) - 1L, by = .(game_pk, at_bat_number)]
for (v in V) {
  p[, (paste0("dev_", v, "_all")) := get(v) - (cumsum(get(v)) - get(v)) / pmax(n_all, 1L), by = .(game_pk, pitcher, batter)]
  p[, (paste0("dev_", v, "_pa"))  := get(v) - (cumsum(get(v)) - get(v)) / pmax(n_pa, 1L),  by = .(game_pk, at_bat_number)]
  for (k in 1:3) p[, (paste0("lag", k, "_", v)) := get(v) - shift(get(v), k), by = .(game_pk, at_bat_number)]
}
p[, `:=`(has_all = as.numeric(n_all > 0), has_pa = as.numeric(n_pa > 0), has_l1 = as.numeric(n_pa >= 1),
         has_l2 = as.numeric(n_pa >= 2), has_l3 = as.numeric(n_pa >= 3))]
fv <- grep("^dev_|^lag[123]_", names(p), value = TRUE)
for (v in fv) set(p, which(is.na(p[[v]])), v, 0)
for (v in grep("_all$", fv, value = TRUE)) set(p, which(p$has_all == 0), v, 0)
for (v in grep("_pa$", fv, value = TRUE))  set(p, which(p$has_pa == 0), v, 0)
feat <- p[, c(KEY, fv, "has_all", "has_pa", "has_l1", "has_l2", "has_l3"), with = FALSE]
cat(sprintf("pitches %d | has_pa %.1f%% | has_all %.1f%% | has_l2 %.1f%% | has_l3 %.1f%%\n", nrow(feat),
            100 * mean(feat$has_pa), 100 * mean(feat$has_all), 100 * mean(feat$has_l2), 100 * mean(feat$has_l3)))

te2 <- function(a, b, by) sprintf("te(%s, %s, by = %s, k = c(6, 6))", a, b, by)
BLOCKS <- list(
  cloud_pa   = c(te2("dev_px_pa", "dev_pz_pa", "has_pa"), te2("dev_dx_pa", "dev_dz_pa", "has_pa")),
  cloud_all  = c(te2("dev_px_all", "dev_pz_all", "has_all"), te2("dev_dx_all", "dev_dz_all", "has_all")),
  cloud_velo = c("s(dev_velo_pa, by = has_pa, k = 8)", "s(dev_velo_all, by = has_all, k = 8)"),
  lag1_vec   = c(te2("lag1_px", "lag1_pz", "has_l1"), te2("lag1_dx", "lag1_dz", "has_l1")),
  lag2_vec   = c(te2("lag2_px", "lag2_pz", "has_l2"), te2("lag2_dx", "lag2_dz", "has_l2"), "s(lag2_velo, by = has_l2, k = 8)"),
  lag3_vec   = c(te2("lag3_px", "lag3_pz", "has_l3"), te2("lag3_dx", "lag3_dz", "has_l3"), "s(lag3_velo, by = has_l3, k = 8)"))
SEL <- list(); FIN <- list()
for (stage in c("whiff", "swing")) {
  cat("\n====", stage, "====\n")
  sel <- readRDS(sprintf("data/processed/%s_baseline_repair_eta.rds", stage))[, c(KEY, "in_sel"), with = FALSE]
  t <- merge(merge(T[[stage]], feat, by = KEY), sel, by = KEY)
  cat(sprintf("rows %d of %d matched\n", nrow(t), nrow(T[[stage]])))
  stopifnot(nrow(t) >= 0.999 * nrow(T[[stage]]))
  for (v in fv) { q <- quantile(t[[v]][t$split != "test"], c(.005, .995)); set(t, j = v, value = pmin(pmax(t[[v]], q[1]), q[2])) }
  va <- t$split == "valid"
  fit_pred <- function(blocks, rows, save = NULL) {
    fit <- bam(as.formula(paste("y ~ offset(eta_champ) +", paste(unlist(BLOCKS[blocks]), collapse = " + "))), family = binomial,
               data = t[rows], discrete = TRUE)
    if (!is.null(save)) saveRDS(fit, save)
    as.numeric(predict(fit, t, type = "link"))
  }
  kept <- character(0); eta_prev <- t$eta_champ
  for (bl in names(BLOCKS)) {
    eta_new <- fit_pred(c(kept, bl), t$in_sel)
    b <- bootstrap_ll_diff(t$y[va], plogis(eta_new[va]), plogis(eta_prev[va]), t$game_pk[va])
    keep <- b[[3]] < 0 || nzchar(Sys.getenv("FORCE"))
    cat(sprintf("[%s] + %-10s (valid): %.6f [%.6f, %.6f] -> %s\n", stage, bl, b[[1]], b[[2]], b[[3]], if (keep) "keep" else "drop"))
    SEL[[paste(stage, bl)]] <- data.table(stage = stage, block = bl, diff_valid = b[[1]], ci_low = b[[2]], ci_high = b[[3]], kept = keep)
    if (keep) { kept <- c(kept, bl); eta_prev <- eta_new }
    fwrite(rbindlist(SEL), paste0("output/tables/seen_cloud_selection", sfx, ".csv"))
  }
  b <- bootstrap_ll_diff(t$y[va], plogis(eta_prev[va]), plogis(t$eta_champ[va]), t$game_pk[va])
  cat(sprintf("[%s] kept {%s} total (valid): %.6f [%.6f, %.6f]\n", stage, paste(kept, collapse = ", "), b[[1]], b[[2]], b[[3]]))
  if (length(kept)) {
    save <- sprintf("models/seencloud/fit_%s%s.rds", stage, sfx)
    t[, eta_cloud := fit_pred(kept, t$split != "test", save)]
    te <- t[split == "test"]
    dv <- llv(te$y, te$eta_cloud) - llv(te$y, te$eta_champ)
    bg <- bootstrap_ll_diff(te$y, plogis(te$eta_cloud), plogis(te$eta_champ), te$game_pk)
    tw <- pigeon_ci(dv, te$batter, te$pitcher, if (SMOKE) 200 else 2000)
    cat(sprintf("[%s] 2024 cloud layer (%s) vs champion: %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n",
                stage, paste(kept, collapse = "+"), mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
    print(round(summary(readRDS(save))$s.table, 3))
    FIN[[stage]] <- data.table(stage = stage, blocks = paste(kept, collapse = "+"), n_2024 = nrow(te), diff = mean(dv),
                               game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
    fwrite(rbindlist(FIN), paste0("output/tables/seen_cloud_final", sfx, ".csv"))
    if (!SMOKE) saveRDS(t[, c(KEY, "eta_cloud"), with = FALSE], sprintf("models/seencloud/eta_%s.rds", stage))
  }
}
cat("Done.\n")
