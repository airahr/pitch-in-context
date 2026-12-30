# 21a_batter_traits.R
# What: do batter swing traits (mean bat speed and swing length), as fixed batter-level
#   numbers, add information through their interaction with the pitch (speed, height,
#   horizontal location, vertical movement)? Batter random effects already hold the level;
#   the question is the trait x pitch interaction, which they cannot hold.
# Clean timing of information: traits = each batter's 2024 means (>= 100 swings with
#   bat speed >= 50 mph), models fit on 2025, read once on 2026. Per-swing bat speed is
#   never used (it is measured from the swing itself).
# Outcomes: whiff given swing (log loss) and contact depth iy (squared error).
# Model: eta0 = baseline + sequence blocks (per hand group, as in 19a/19c), then one
#   pooled offset layer with the trait terms.
# Time: about 1 hour. Output: output/tables/batter_traits_{gains,terms}.csv
# Status: test bench outside the standard stack (no 2023 tracking); not a stack change.

library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R"); source("R/swing_features.R")
source("R/surprisal.R"); source("R/sequence_features.R"); source("R/sequence_models.R")
source("R/season_pipeline.R"); source("R/champion.R")
CORES <- 4
source("R/timing.R")

## ---- 2024 batter traits ----------------------------------------------------
r <- fread("data/raw/stats_2024.csv", select = c("batter", "game_type", "bat_speed", "swing_length"))
r <- r[game_type == "R" & !is.na(bat_speed) & bat_speed >= 50 & !is.na(swing_length)]
tr24 <- r[, .(n24 = .N, bs_tr = mean(bat_speed), sl_tr = mean(swing_length)), by = batter][n24 >= 100]
rm(r)
cat(sprintf("2024 traits: %d batters | bat speed mean %.1f sd %.2f | swing length mean %.2f sd %.3f | corr %.2f\n",
            nrow(tr24), mean(tr24$bs_tr), sd(tr24$bs_tr), mean(tr24$sl_tr), sd(tr24$sl_tr), cor(tr24$bs_tr, tr24$sl_tr)))

m <- timing_table()
setorder(m, game_pk, at_bat_number, pitch_number)
tr24[, batter := as.character(batter)]
m[, bkey := as.character(batter)]
m <- merge(m, tr24, by.x = "bkey", by.y = "batter", all.x = TRUE)
setorder(m, game_pk, at_bat_number, pitch_number)
m[, has_tr := as.numeric(!is.na(bs_tr))]
m[is.na(bs_tr), `:=`(bs_tr = mean(tr24$bs_tr), sl_tr = mean(tr24$sl_tr))]
all25 <- m$split != "test"
cat(sprintf("swings with a 2024 trait: 2025 %.3f | 2026 %.3f\n", mean(m$has_tr[all25]), mean(m$has_tr[!all25])))
nb <- m[all25, .N, by = bkey]; setnames(nb, "N", "n25")
m <- merge(m, nb, by = "bkey", all.x = TRUE); m[is.na(n25), n25 := 0L]
setorder(m, game_pk, at_bat_number, pitch_number)
all25 <- m$split != "test"; te <- !all25
set(m, j = "whiff", value = as.numeric(m[["y"]]))

TRAIT <- paste(
  "has_tr + s(bs_tr, by = has_tr, k = 6) + s(sl_tr, by = has_tr, k = 6)",
  "+ ti(bs_tr, release_speed, by = has_tr, k = c(5, 5)) + ti(bs_tr, plate_z_norm, by = has_tr, k = c(5, 5))",
  "+ ti(bs_tr, plate_x_arm, by = has_tr, k = c(5, 5)) + ti(bs_tr, pfx_z, by = has_tr, k = c(5, 5))",
  "+ ti(sl_tr, release_speed, by = has_tr, k = c(5, 5)) + ti(sl_tr, plate_z_norm, by = has_tr, k = c(5, 5))",
  "+ ti(sl_tr, plate_x_arm, by = has_tr, k = c(5, 5)) + ti(sl_tr, pfx_z, by = has_tr, k = c(5, 5))")
LEVEL <- "has_tr + s(bs_tr, by = has_tr, k = 6) + s(sl_tr, by = has_tr, k = 6)"

fit_bin <- function(x, yv, blocks, tr) {
  f <- fml(yv, blocks)
  res <- parallel::mclapply(sort(unique(x$hand_group)), function(g) {
    trd <- droplevels(x[tr & hand_group == g]); fit <- bam(f, data = trd, family = binomial(), discrete = TRUE)
    idx <- which(x$hand_group == g)
    list(idx = idx, p = as.numeric(predict_with_unseen(fit, trd, x[idx], re_vars = RE, type = "link")))
  }, mc.cores = CORES)
  bad <- vapply(res, inherits, logical(1), "try-error"); if (any(bad)) stop(res[[which(bad)[1]]])
  p <- rep(NA_real_, nrow(x)); for (r in res) p[r$idx] <- r$p
  stopifnot(!anyNA(p)); p
}
ll <- function(yy, eta) -(yy * plogis(eta, log.p = TRUE) + (1 - yy) * plogis(-eta, log.p = TRUE))
SEQ <- c("lag_velo", "lag_geo", "lag_vec", "lag_out", "pa_velo", "last_swing", "game")
BLOCKS$last_swing <- "has_sw + s(dv_sw, by = has_sw, k = 8)"

GAINS <- list(); TERMS <- list()
for (o in c("whiff", "iy")) {
  t0 <- Sys.time()
  bin <- o == "whiff"
  eta0 <- if (bin) fit_bin(m, o, SEQ, all25) else fit_pred(m, o, SEQ, all25)$p
  set(m, j = "eta0", value = eta0)
  fam <- if (bin) binomial() else gaussian()
  loss <- if (bin) function(e) ll(m[[o]][te], e[te]) else function(e) (m[[o]][te] - e[te])^2
  cat(sprintf("\n[%s] 2026 n %d | loss with baseline + sequence %.5f  (%.0f min)\n", o, sum(te), mean(loss(eta0)),
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  for (nm in c("level", "trait")) {
    f <- as.formula(paste(o, "~ offset(eta0) +", if (nm == "level") LEVEL else TRAIT))
    fit <- bam(f, data = m[all25], family = fam, discrete = TRUE)
    e1 <- as.numeric(predict(fit, m, type = "link"))
    dv <- loss(e1) - loss(eta0)
    tw <- pigeon_ci(dv, m$batter[te], m$pitcher[te])
    cat(sprintf("[%s] %-6s vs baseline + sequence: %.6f [twoway %.6f, %.6f]\n", o, nm, mean(dv), tw[1], tw[2]))
    GAINS[[paste(o, nm)]] <- data.table(outcome = o, model = nm, group = "all", n = sum(te), diff = mean(dv), lo = tw[1], hi = tw[2])
    if (nm == "trait") {
      st <- summary(fit)$s.table; TERMS[[o]] <- data.table(outcome = o, term = rownames(st), st)
      print(round(st, 3))
      n25 <- m$n25[te]; ht <- m$has_tr[te]
      grp <- fifelse(ht == 0, "no 2024 trait", fifelse(n25 < 300, "trait, < 300 swings in 2025", "trait, >= 300 swings in 2025"))
      for (g in sort(unique(grp))) {
        k <- grp == g; tg <- pigeon_ci(dv[k], m$batter[te][k], m$pitcher[te][k])
        cat(sprintf("[%s]   %-30s n %6d  %.6f [twoway %.6f, %.6f]\n", o, g, sum(k), mean(dv[k]), tg[1], tg[2]))
        GAINS[[paste(o, nm, g)]] <- data.table(outcome = o, model = nm, group = g, n = sum(k), diff = mean(dv[k]), lo = tg[1], hi = tg[2])
      }
      # dose: effect of +1 sd bat speed on the outcome at slow / fast pitches and low / high pitches
      nd <- CJ(bs_tr = mean(tr24$bs_tr) + c(-1, 1) * sd(tr24$bs_tr), release_speed = c(82, 90, 97), plate_z_norm = c(0.1, 0.5, 0.9))
      nd[, `:=`(sl_tr = mean(tr24$sl_tr), has_tr = 1, plate_x_arm = 0, pfx_z = 0.5, eta0 = 0)]
      nd[, eff := as.numeric(predict(fit, nd, type = "link"))]
      cat("fast bat minus slow bat (+1 sd vs -1 sd), link scale:\n")
      print(dcast(nd[, .(d = round(diff(eff), 3)), by = .(release_speed, plate_z_norm)], release_speed ~ plate_z_norm, value.var = "d"))
    }
  }
  fwrite(rbindlist(GAINS), "output/tables/batter_traits_gains.csv")
  fwrite(rbindlist(TERMS, fill = TRUE), "output/tables/batter_traits_terms.csv")
}
cat("\nDone.\n")
