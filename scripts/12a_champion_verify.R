# 12a_champion_verify.R
# Proves that R/champion.R (the single definition of the frozen sequence
# model) reproduces what the four scripts it replaces built piece by piece
# (08j, 08r, 08p, 11b):
#   1. formula: term-for-term identical to the frozen fits
#   2. 2023-24 tables rebuilt from pitches.rds == cached models/memfull tables
#      on every model variable; training clamp bounds stored
#   3. frozen fit on the rebuilt 2024 test rows -> 0.438104 (swing) / 0.457701 (whiff)
#   4. 2025 tables rebuilt with the stored bounds == cached ablation tables,
#      and the frozen fit scores 0.445173 / 0.458793
# No fitting. ~40 min. Output: output/tables/champion_verify.csv and
# models/champion/final_bounds_<stage>.rds, final_tab_<stage>.rds, final_tab25_<stage>.rds.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/season_pipeline.R")
source("R/champion.R")

KEY <- CHAMPION$key
OLD   <- c(swing = "models/memfull/tab_swing.rds", whiff = "models/memfull/tab_whiff.rds")
OLD25 <- c(swing = "models/ablation/tab25x_swing.rds", whiff = "models/ablation/tab25x_whiff.rds")
ETA25 <- c(swing = "models/champion/eta25_swing_dist.rds", whiff = "models/champion/eta25_whiff.rds")
EXPECT <- list(swing = c(t24 = 0.438104, t25 = 0.445173), whiff = c(t24 = 0.457701, t25 = 0.458793))
ll <- function(y, p) { p <- pmin(pmax(p, 1e-12), 1 - 1e-12); -mean(y * log(p) + (1 - y) * log(1 - p)) }

# largest absolute difference per model variable between two tables
compare <- function(new, old, vars) {
  m <- merge(new[, c(KEY, vars), with = FALSE], old[, c(KEY, vars), with = FALSE], by = KEY, suffixes = c("_n", "_o"))
  data.table(var = vars, max_abs_diff = sapply(vars, function(v) {
    a <- m[[paste0(v, "_n")]]; b <- m[[paste0(v, "_o")]]
    if (is.numeric(a)) max(abs(a - b)) else as.numeric(any(as.character(a) != as.character(b)))
  }), rows = nrow(m))
}

res <- list()
note <- function(stage, check, value, expected, ok) {
  cat(sprintf("[%s] %-34s %s (expected %s) -> %s\n", stage, check, value, expected, if (ok) "OK" else "MISMATCH"))
  res[[length(res) + 1]] <<- data.table(stage = stage, check = check, value = as.character(value),
                                        expected = as.character(expected), ok = ok)
}
stopifnot(isTRUE(all.equal(readRDS("models/swing_v3_spec.rds")$best_tau, CHAMPION$tau_fixed)))

d2324 <- readRDS("data/processed/pitches.rds")
d25   <- load_season(2025)

for (stage in c("swing", "whiff")) {
  cat("\n====", stage, "====\n")
  fit  <- champion_fit(stage, "v0")
  vars <- setdiff(all.vars(formula(fit)), "y")
  a <- sort(gsub(" ", "", attr(terms(formula(fit)), "term.labels")))
  b <- sort(gsub(" ", "", attr(terms(champion_formula(stage)), "term.labels")))
  note(stage, "formula terms identical", length(b), length(a), identical(a, b))

  # 2023-24: rebuild, estimate bounds, compare with the cached table
  feat <- champion_features(copy(d2324), stage)
  tab  <- champion_table(feat, readRDS(CHAMPION_V0$spine[[stage]]), stage)
  rm(feat); invisible(gc())
  saveRDS(attr(tab, "bounds"), CHAMPION$bounds[[stage]])
  old <- readRDS(OLD[[stage]])
  note(stage, "2023-24 rows", nrow(tab), nrow(old), nrow(tab) == nrow(old))
  cmp <- compare(tab, old, c(vars, "y", "split"))
  print(cmp[max_abs_diff > 0])
  note(stage, "2023-24 max |diff|, all vars", signif(max(cmp$max_abs_diff), 3), 0, max(cmp$max_abs_diff) < 1e-9)
  rm(old); invisible(gc())
  te <- tab[split == "test"]
  v <- ll(te$y, champion_predict(te, stage, fit))
  note(stage, "2024 test log loss", sprintf("%.6f", v), sprintf("%.6f", EXPECT[[stage]][["t24"]]),
       abs(v - EXPECT[[stage]][["t24"]]) < 5e-7)
  saveRDS(tab, sprintf("models/champion/final_tab_%s.rds", stage))
  rm(tab, te); invisible(gc())

  # 2025: stored training bounds, nothing re-estimated
  feat <- champion_features(copy(d25), stage)
  t25  <- champion_table(feat, readRDS(ETA25[[stage]]), stage, bounds = champion_bounds(stage))
  rm(feat); invisible(gc())
  old <- readRDS(OLD25[[stage]])
  note(stage, "2025 rows", nrow(t25), nrow(old), nrow(t25) == nrow(old))
  cmp <- compare(t25, old, c(vars, "y"))
  print(cmp[max_abs_diff > 0])
  note(stage, "2025 max |diff|, all vars", signif(max(cmp$max_abs_diff), 3), 0, max(cmp$max_abs_diff) < 1e-9)
  v <- ll(t25$y, champion_predict(t25, stage, fit))
  note(stage, "2025 log loss", sprintf("%.6f", v), sprintf("%.6f", EXPECT[[stage]][["t25"]]),
       abs(v - EXPECT[[stage]][["t25"]]) < 5e-7)
  saveRDS(t25, sprintf("models/champion/final_tab25_%s.rds", stage))
  rm(t25, old, fit); invisible(gc())
}

R <- rbindlist(res)
fwrite(R, "output/tables/champion_verify.csv")
cat("\n"); print(R)
cat(if (all(R$ok)) "\nALL CHECKS PASSED\n" else "\nSOME CHECKS FAILED\n")
cat("Done.\n")
