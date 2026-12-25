# 18a_stack_r3.R
# Stack r3: the r2 champion refitted JOINTLY with the seen-cloud layer (R/seencloud.R),
# then one scoring on 2024 and one on 2025 (user-approved fourth read of 2025, 2026-12-24).
# Why joint: 16a/16b/17a judged the layer as an offset on top of a frozen champion, so
# the layer could not share information with the champion's own memory surfaces. The
# joint fit lets them; comparing it with the offset version says how much of the layer's
# gain was double counting.
# Fit: 2023 train + valid (split != "test"), champion formula + cloud_terms(stage),
# same baseline offset eta (= eta_G of r2). Nothing is fitted or re-estimated on 2025:
# 2025 features use the stored 2023 clamp bounds of both the champion and the layer.
# Reported (2024 and 2025): r3 vs r2 champion (game + two-way CI), offset version vs r2,
# r3 sequence effect (vs eta_G), log losses.
# Output: models/champion/fit_<stage>_r3.rds, final_tab_<stage>_r3.rds, final_tab25_<stage>_r3.rds,
#         r3_bounds_<stage>.rds, output/tables/stack_r3.csv. Runtime ~2.5 h. SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/season_pipeline.R")
source("R/champion.R")
source("R/seencloud.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
KEY   <- CHAMPION$key
llv <- function(y, e) log1p(exp(e)) - y * e
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}

## tokens and pitcher-day memory, both seasons
tok24 <- fread("data/processed/nn_probe/pitches.csv", select = c(KEY, "batter", "pitcher", "velo", "px", "pz", "pzn", "dx", "dz", "balls", "strikes", "out"))
pdn24 <- readRDS("models/audit_ci/11d_extra.rds")[has_pdn == 1, c(KEY, "has_pdn", "pdn_tun", "pdn_sep"), with = FALSE]
d25   <- load_season(2025)
if (SMOKE) {
  set.seed(1)
  g24 <- sample(unique(tok24$game_pk), 300); tok24 <- tok24[game_pk %in% g24]; pdn24 <- pdn24[game_pk %in% g24]
  d25 <- d25[game_pk %in% sample(unique(game_pk), 300)]
}
tok25 <- cloud_tokens(d25)
cat("2025 tokens:", nrow(tok25), "\n")
t0 <- Sys.time(); pdn25 <- pitcher_day_memory(d25)
cat(sprintf("2025 pitcher-day memory: %d pitches (%.1f min)\n", nrow(pdn25), as.numeric(difftime(Sys.time(), t0, units = "mins"))))
rm(d25); invisible(gc())

TAB <- lapply(c(swing = "swing", whiff = "whiff"), function(s) readRDS(CHAMPION_R2$tab[[s]]))
TAB25 <- lapply(c(swing = "swing", whiff = "whiff"), function(s) readRDS(CHAMPION_R2$tab25[[s]]))
if (SMOKE) { TAB <- lapply(TAB, function(x) x[game_pk %in% g24]); TAB25 <- lapply(TAB25, function(x) x[game_pk %in% unique(tok25$game_pk)]) }
f24 <- cloud_features(tok24, TAB$swing, pdn24)
f25 <- cloud_features(tok25, TAB25$swing, pdn25)
rm(tok24, tok25); invisible(gc())
cat(sprintf("repeat shares 2024-side %.4f / 2025 %.4f | pdn coverage %.3f / %.3f\n",
            mean(f24$sw1 + f24$sw2 > 0), mean(f25$sw1 + f25$sw2 > 0), mean(f24$has_pdn), mean(f25$has_pdn)))

RES <- list()
for (stage in c("whiff", "swing")) {
  cat("\n====", stage, "====\n")
  t <- merge(TAB[[stage]], f24, by = KEY, suffixes = c("", ".cl"))
  stopifnot(nrow(t) >= 0.999 * nrow(TAB[[stage]]))
  t <- cloud_clamp(t)
  bounds <- attr(t, "cloud_bounds")
  if (!SMOKE) saveRDS(bounds, sprintf("models/champion/r3_bounds_%s.rds", stage))
  t25 <- merge(TAB25[[stage]], f25, by = KEY, suffixes = c("", ".cl"))
  cat(sprintf("[%s] 2025 rows kept %d of %d\n", stage, nrow(t25), nrow(TAB25[[stage]])))
  stopifnot(nrow(t25) >= 0.995 * nrow(TAB25[[stage]]))
  t25 <- cloud_clamp(t25, bounds)
  terms <- cloud_terms(stage)

  ## joint refit
  f_fit <- sprintf("models/champion/fit_%s_r3%s.rds", stage, sfx)
  if (file.exists(f_fit)) { cat("joint fit cached\n"); fit <- readRDS(f_fit) } else {
    f <- update(champion_formula(stage), as.formula(paste(". ~ . +", paste(terms, collapse = " + "))))
    cat("fitting joint model on", t[split != "test", .N], "rows\n"); t0 <- Sys.time()
    fit <- fit_offset(f, t[split != "test"])
    cat(sprintf("  took %.0f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    saveRDS(fit, f_fit)
  }
  ## offset version: the same layer fitted on top of the frozen r2 champion
  f_off <- sprintf("models/champion/fit_%s_r3off%s.rds", stage, sfx)
  if (file.exists(f_off)) fo <- readRDS(f_off) else {
    t0 <- Sys.time()
    fo <- bam(as.formula(paste("y ~ offset(eta_champ) +", paste(terms, collapse = " + "))), family = binomial,
              data = t[split != "test"], discrete = length(grep("^(s|te|ti)\\(", terms)) > 0)
    cat(sprintf("  offset version took %.0f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    saveRDS(fo, f_off)
  }
  for (yr in c("2024", "2025")) {
    x <- if (yr == "2024") t[split == "test"] else t25
    x[, eta_r3 := as.numeric(predict(fit, x, type = "link"))]
    x[, eta_off := as.numeric(predict(fo, x, type = "link"))]
    cmp <- function(a, b, what) {
      dv <- llv(x$y, x[[a]]) - llv(x$y, x[[b]])
      bg <- bootstrap_ll_diff(x$y, plogis(x[[a]]), plogis(x[[b]]), x$game_pk)
      tw <- pigeon_ci(dv, x$batter, x$pitcher, if (SMOKE) 200 else 2000)
      cat(sprintf("[%s] %s %-28s %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n", stage, yr, what,
                  mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
      RES[[length(RES) + 1]] <<- data.table(stage = stage, year = yr, what = what, n = nrow(x), diff = mean(dv),
        game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
    }
    cmp("eta_r3", "eta_champ", "r3 (joint) vs r2")
    cmp("eta_off", "eta_champ", "offset layer vs r2")
    cmp("eta_r3", "eta_off", "joint vs offset")
    cmp("eta_champ", "eta_G", "r2 sequence effect")
    cmp("eta_r3", "eta_G", "r3 sequence effect")
    cat(sprintf("[%s] %s log loss: baseline %.6f | r2 %.6f | r3 %.6f\n", stage, yr,
                mean(llv(x$y, x$eta_G)), mean(llv(x$y, x$eta_champ)), mean(llv(x$y, x$eta_r3))))
    fwrite(rbindlist(RES), paste0("output/tables/stack_r3", sfx, ".csv"))
    if (!SMOKE && yr == "2025") { setnames(x, c("eta_champ", "eta_r3"), c("eta_champ_r2", "eta_champ")); saveRDS(x, sprintf("models/champion/final_tab25_%s_r3.rds", stage)) }
  }
  s <- summary(fit)
  st <- s$s.table; new <- st[!rownames(st) %in% rownames(summary(champion_fit(stage, "r2"))$s.table), , drop = FALSE]
  if (nrow(new)) print(round(new, 3))
  if (stage == "whiff") print(round(s$p.table[grepl("^(wh|sw|tk)[12]$", rownames(s$p.table)), , drop = FALSE], 4))
  if (!SMOKE) {
    t[, eta_champ_r2 := eta_champ][, eta_champ := as.numeric(predict(fit, t, type = "link"))]
    saveRDS(t, sprintf("models/champion/final_tab_%s_r3.rds", stage))
  }
  rm(t, t25, fit, fo); invisible(gc())
}
cat("Done.\n")
