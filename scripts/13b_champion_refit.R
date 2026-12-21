# 13b_champion_refit.R
# Refit the champion sequence layer on the repaired baseline (13a).
# Same formula, same features, same clamp bounds (R/champion.R); only the
# offset changes from the old eta_G to the repaired eta_G. Fit on 2023
# (split != "test"), score once on 2024:
#   new stack vs old stack (does the repair survive under the sequence layer?)
#   sequence effect on the repaired baseline (does it shrink once the count
#   structure is no longer left for the sequence terms to pick up?)
# Output: models/champion/fit_<stage>_r1.rds, final_tab_<stage>_r1.rds,
#   output/tables/champion_refit_r1.csv. Runtime ~2-3 h. SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/champion.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
KEY   <- CHAMPION$key
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
llv <- function(y, e) log1p(exp(e)) - y * e
ids <- unique(readRDS("data/processed/pitches.rds")[, c(KEY, "batter", "pitcher"), with = FALSE])

res <- list()
for (stage in c("whiff", "swing")) {
  cat("\n====", stage, "====\n")
  t <- readRDS(sprintf("models/champion/final_tab_%s.rds", stage))
  new <- readRDS(sprintf("data/processed/%s_baseline_repair_eta%s.rds", stage, sfx))
  t[, eta_champ_old := as.numeric(predict(champion_fit(stage, "v0"), t, type = "link"))]
  t[, eta_G_old := eta_G]
  t <- merge(t[, !c("eta_G", "eta_B"), with = FALSE], new[, c(KEY, "eta_G"), with = FALSE], by = KEY)
  if (!SMOKE) stopifnot(nrow(t) == nrow(new))
  t[, eta := eta_G]
  t <- merge(t, ids, by = KEY)
  cache <- sprintf("models/champion/fit_%s_r1%s.rds", stage, sfx)
  if (file.exists(cache)) fit <- readRDS(cache) else {
    cat("fitting champion on", t[split != "test", .N], "rows\n"); t0 <- Sys.time()
    fit <- fit_offset(champion_formula(stage), t[split != "test"])
    saveRDS(fit, cache)
    cat("  took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min\n")
  }
  t[, eta_champ := as.numeric(predict(fit, t, type = "link"))]
  if (!SMOKE) saveRDS(t, sprintf("models/champion/final_tab_%s_r1.rds", stage))
  te <- t[split == "test"]
  cmp <- function(what, a, b) {
    dv <- llv(te$y, a) - llv(te$y, b)
    g <- bootstrap_ll_diff(te$y, plogis(a), plogis(b), te$game_pk)
    w <- pigeon_ci(dv, te$batter, te$pitcher, if (SMOKE) 200 else 2000)
    cat(sprintf("[%s] %-44s %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n", stage, what, mean(dv), g[[2]], g[[3]], w[1], w[2]))
    res[[length(res) + 1]] <<- data.table(stage = stage, what = what, diff = mean(dv),
      game_lo = g[[2]], game_hi = g[[3]], twoway_lo = w[1], twoway_hi = w[2])
  }
  cmp("old sequence effect (old champ vs old eta_G)", te$eta_champ_old, te$eta_G_old)
  cmp("new sequence effect (new champ vs new eta_G)", te$eta_champ, te$eta_G)
  cmp("new baseline vs old baseline", te$eta_G, te$eta_G_old)
  cmp("NEW STACK vs OLD STACK", te$eta_champ, te$eta_champ_old)
  cat(sprintf("[%s] 2024 log loss: old stack %.6f | new stack %.6f\n", stage,
              mean(llv(te$y, te$eta_champ_old)), mean(llv(te$y, te$eta_champ))))
  s0 <- summary(champion_fit(stage, "v0"))$s.table; s1 <- summary(fit)$s.table
  chi <- data.table(term = rownames(s1), chi_old = round(s0[rownames(s1), "Chi.sq"], 1), chi_new = round(s1[, "Chi.sq"], 1))
  chi[, ratio := round(chi_new / chi_old, 2)]
  cat("terms whose chi-sq moved most (new / old):\n"); print(chi[chi_old > 30][order(ratio)][c(1:8, (.N - 3):.N)])
  fwrite(chi, sprintf("output/tables/champion_refit_r1_terms_%s%s.csv", stage, sfx))
  fwrite(rbindlist(res), paste0("output/tables/champion_refit_r1", sfx, ".csv"))
  rm(t, te, fit, new); invisible(gc())
}
cat("Done.\n")
