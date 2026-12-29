# 19b_timing_state_placebo.R
# What: 19a found that the contact depth of the batter's last swing in the plate
#   appearance carries over to the next swing. Is that a sequence effect, or just the
#   batter's state that day (a batter who is late today is late all day)?
# How: take the 19a final fits (2025), remove the last-swing-depth term (prediction with
#   has_siy = 0) and use the rest as a fixed offset. Residual r = outcome - full 19a
#   prediction. Build residual histories that cannot be a within-PA sequence effect:
#     other  : this game, earlier plate appearances against OTHER pitchers (batter-day state)
#     prevg  : the batter's previous game (slow drift)
#     same   : this game, earlier plate appearances against the SAME pitcher
#   and the within-PA ones: siy (raw depth of the last swing, as in 19a) and
#     own    : mean residual of earlier swings of this plate appearance.
#   Offset-layer Gaussian models fitted on 2025, compared on 2026 (two-way CI):
#   does the last-swing term keep its gain once the state proxies are in?
# Note: 2026 was scored once in 19a; this is a diagnostic second look at it for these
#   outcomes (the residuals are out-of-sample only there). No spec is chosen from it.
# Output: output/tables/timing_state_placebo.csv. Runtime ~20 min. SMOKE not supported.

library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R"); source("R/swing_features.R")
source("R/surprisal.R"); source("R/sequence_features.R"); source("R/sequence_models.R")
source("R/season_pipeline.R"); source("R/champion.R")
CORES <- 4
source("R/timing.R")

m <- timing_table()
setorder(m, game_pk, at_bat_number, pitch_number)
cat("rows:", nrow(m), "| splits:", paste(names(table(m$split)), table(m$split), collapse = " "), "\n")
stopifnot("game_date" %in% names(m))

mean_before <- function(r) shift(cumsum(r), fill = 0) / pmax(seq_along(r) - 1, 1)
OUT <- list()
for (y in c("iy", "adir")) {
  cat("\n==== outcome:", y, "====\n")
  x <- copy(m); all25 <- x$split != "test"
  res <- parallel::mclapply(sort(unique(x$hand_group)), function(g) {
    fit <- readRDS(paste0("models/timing/", y, "_", g, ".rds"))
    trd <- droplevels(x[all25 & hand_group == g]); idx <- which(x$hand_group == g)
    full <- as.numeric(predict_with_unseen(fit, trd, x[idx], re_vars = RE, type = "link"))
    z <- copy(x[idx]); z[, `:=`(has_siy = 0, siy = 0)]
    list(idx = idx, full = full, nosiy = as.numeric(predict_with_unseen(fit, trd, z, re_vars = RE, type = "link")))
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error"); if (any(bad)) stop(res[[which(bad)[1]]])
  x[, `:=`(full = NA_real_, off = NA_real_)]
  for (r in res) { set(x, r$idx, "full", r$full); set(x, r$idx, "off", r$nosiy) }
  stopifnot(!anyNA(x$full), !anyNA(x$off))
  set(x, j = "yy", value = x[[y]]); x[, r := yy - full]   # (inside x[...] the name y is x's own column)
  te <- x$split == "test"
  cat(sprintf("[%s] 2026 mse: full 19a model %.4f | without last-swing depth %.4f\n", y, mean(x$r[te]^2), mean((x$yy[te] - x$off[te])^2)))

  ## residual histories
  x[, `:=`(own = mean_before(r), n_own = seq_len(.N) - 1L), by = .(game_pk, at_bat_number)]
  pa <- x[, .(s = sum(r), n = .N), by = .(game_pk, game_date, batter, pitcher, at_bat_number)]
  setorder(pa, game_pk, batter, at_bat_number)
  pa[, `:=`(gs = shift(cumsum(s), fill = 0), gn = shift(cumsum(n), fill = 0)), by = .(game_pk, batter)]
  pa[, `:=`(ss = shift(cumsum(s), fill = 0), sn = shift(cumsum(n), fill = 0)), by = .(game_pk, batter, pitcher)]
  gm <- pa[, .(s = sum(s), n = sum(n)), by = .(batter, game_date, game_pk)]
  setorder(gm, batter, game_date, game_pk)
  gm[, `:=`(prevg = shift(s / n), has_prevg = as.numeric(!is.na(shift(n))),
            same_season = shift(year(game_date)) == year(game_date)), by = batter]
  gm[is.na(same_season) | !same_season, `:=`(prevg = NA_real_, has_prevg = 0)]
  drop <- intersect(c("gs", "gn", "ss", "sn", "prevg", "has_prevg"), names(x)); if (length(drop)) x[, (drop) := NULL]
  x <- merge(x, pa[, .(game_pk, at_bat_number, gs, gn, ss, sn)], by = c("game_pk", "at_bat_number"))
  x <- merge(x, gm[, .(batter, game_pk, prevg, has_prevg)], by = c("batter", "game_pk"))
  x[, `:=`(has_own = as.numeric(n_own > 0), has_same = as.numeric(sn > 0), has_other = as.numeric(gn - sn > 0),
           same = ss / pmax(sn, 1), other = (gs - ss) / pmax(gn - sn, 1))]
  for (v in c("own", "same", "other", "prevg")) {
    h <- paste0("has_", v); set(x, which(x[[h]] == 0 | is.na(x[[v]])), v, 0)
    b <- quantile(x[split != "test" & get(h) == 1][[v]], c(.005, .995)); set(x, j = v, value = pmin(pmax(x[[v]], b[1]), b[2]))
  }
  cat(sprintf("[%s] coverage: last swing %.3f | own %.3f | same pitcher earlier PA %.3f | other pitchers %.3f | previous game %.3f\n",
              y, mean(x$has_siy), mean(x$has_own), mean(x$has_same), mean(x$has_other), mean(x$has_prevg)))
  cat(sprintf("[%s] corr of residual histories with the current residual (2026): own %.3f | same %.3f | other %.3f | prevg %.3f\n", y,
              x[split == "test" & has_own == 1, cor(own, r + (full - off))], x[split == "test" & has_same == 1, cor(same, r + (full - off))],
              x[split == "test" & has_other == 1, cor(other, r + (full - off))], x[split == "test" & has_prevg == 1, cor(prevg, r + (full - off))]))

  T <- list(siy   = "has_siy + s(siy, by = has_siy, k = 8)",
            own   = "has_own + s(own, by = has_own, k = 8)",
            state = "has_other + s(other, by = has_other, k = 8) + has_prevg + s(prevg, by = has_prevg, k = 8)",
            same  = "has_same + s(same, by = has_same, k = 8)")
  MODELS <- list(siy = "siy", own = "own", state = "state", same = "same", `state+siy` = c("state", "siy"),
                 `state+own` = c("state", "own"), `state+same` = c("state", "same"), all = c("state", "same", "siy", "own"))
  tr <- x[split != "test"]; ts <- x[split == "test"]
  P <- parallel::mclapply(MODELS, function(b) {
    fit <- bam(as.formula(paste("yy ~ offset(off) +", paste(unlist(T[b]), collapse = " + "))), data = tr, discrete = TRUE)
    list(p = as.numeric(predict(fit, ts)) , st = summary(fit)$s.table)
  }, mc.cores = CORES)
  bad <- vapply(P, inherits, logical(1), "try-error"); if (any(bad)) stop(P[[which(bad)[1]]])
  e0 <- (ts$yy - ts$off)^2; E <- lapply(P, function(p) (ts$yy - p$p)^2)
  cmp <- function(lab, a, b) {
    dv <- a - b; tw <- pigeon_ci(dv, ts$batter, ts$pitcher)
    cat(sprintf("[%s] %-38s %.5f [twoway %.5f, %.5f]\n", y, lab, mean(dv), tw[1], tw[2]))
    data.table(outcome = y, comparison = lab, diff = mean(dv), twoway_lo = tw[1], twoway_hi = tw[2])
  }
  OUT[[y]] <- rbind(
    cmp("last-swing depth alone",               E$siy, e0),
    cmp("own-PA residual alone",                E$own, e0),
    cmp("state (other pitchers + prev game)",   E$state, e0),
    cmp("same pitcher, earlier PA",             E$same, e0),
    cmp("last-swing depth | state",             E$`state+siy`, E$state),
    cmp("own-PA residual | state",              E$`state+own`, E$state),
    cmp("same pitcher earlier PA | state",      E$`state+same`, E$state),
    cmp("all four",                             E$all, e0))
  print(round(P$all$st, 3))
  fwrite(rbindlist(OUT), "output/tables/timing_state_placebo.csv")
}
cat("\nDone.\n")
