# 08d_static_matchup.R
# Static batter x pitch-type matchup ("궁합"): the baselines carry no
# batter-side pitch-type weakness (batter RE is an intercept), so this asks
# whether that interaction exists and how much structure it has.
#
# On top of the frozen baseline score (offset), per stage (swing, whiff):
#   M_main: batter drift a_i + pitch-type drift b_j  (no interaction)
#   M_mf:   + low-rank interaction u_i . v_j  (logistic MF, alternating
#           ridge via IRLS block updates; rank k and ridge lambda chosen
#           on the 2023 valid games, selection fit on the in_sel half)
#   M_re:   + unstructured batter x pitch-type random effect (mgcv),
#           the "full rank" comparison: does structure beat raw cells?
# Evaluation: 2024 test log loss vs the offset alone, game bootstrap.
# Also feeds the "천적 분해" practical question later: the MF embedding is
# the style component similar batters should share.
# Runtime: MF grids are minutes; the two bam RE fits dominate (~30-60 min).
# Cache: models/matchup/<stage>.rds. Output: output/tables/matchup_*.csv.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/swing_features.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
dir.create("models/matchup", showWarnings = FALSE, recursive = TRUE)
BASE <- c(swing = "data/processed/swing_baseline_v3_eta.rds",
          whiff = "data/processed/whiff_baseline_eta.rds")

gain <- function(y, p_new, p_old, game) {
  b <- bootstrap_ll_diff(y, p_new, p_old, game)
  data.table(diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]])
}

load_stage <- function(stage) {
  d <- readRDS("data/processed/pitches.rds")
  m <- prepare_swing_data(d, stage = stage)
  rm(d); invisible(gc())
  key <- c("game_pk", "at_bat_number", "pitch_number")
  t <- merge(readRDS(BASE[[stage]])[, c(key, "split", "y", "eta_F"), with = FALSE],
             m[, c(key, "game_year", "batter", "pitch_type"), with = FALSE], by = key)
  stopifnot(nrow(t) == nrow(readRDS(BASE[[stage]])))
  setnames(t, "eta_F", "eta")
  old <- t$split; add_splits(t); stopifnot(identical(old, t$split))
  if (SMOKE) {
    set.seed(1)
    keep <- t[, sample(unique(game_pk), min(300, uniqueN(game_pk)))]
    t <- t[game_pk %in% keep]
  }
  t
}

# Logistic MF with main effects, fitted by IRLS with closed-form block
# updates: eta = off + a_i + b_j + u_i . v_j, ridge lam on U and V,
# a mild fixed ridge on the mains. k = 0 gives the mains-only model.
mf_fit <- function(tr, k, lam, iters = 12, lam_main = 10) {
  bi <- as.integer(tr$batter_f); pj <- as.integer(tr$pt_f)
  nb <- nlevels(tr$batter_f);    npt <- nlevels(tr$pt_f)
  y <- tr$y; off <- tr$eta
  a <- rep(0, nb); b <- rep(0, npt)
  set.seed(42)
  U <- matrix(0, nb, k); V <- if (k > 0) matrix(rnorm(npt * k, 0, 0.01), npt, k) else NULL
  uv <- function() if (k > 0) rowSums(U[bi, , drop = FALSE] * V[pj, , drop = FALSE]) else 0
  for (it in seq_len(iters)) {
    eta <- off + a[bi] + b[pj] + uv()
    p <- plogis(eta); w <- pmax(p * (1 - p), 1e-4); z <- eta + (y - p) / w
    r <- z - off - b[pj] - uv()
    a <- data.table(bi, w, wr = w * r)[, sum(wr) / (sum(w) + lam_main), keyby = bi]$V1[
      match(seq_len(nb), sort(unique(bi)))]
    a[is.na(a)] <- 0
    r <- z - off - a[bi] - uv()
    b <- data.table(pj, w, wr = w * r)[, sum(wr) / (sum(w) + lam_main), keyby = pj]$V1[
      match(seq_len(npt), sort(unique(pj)))]
    b[is.na(b)] <- 0
    if (k > 0) {
      X <- V[pj, , drop = FALSE]
      r <- z - off - a[bi] - b[pj]
      U <- block_solve(bi, nb, X, w, r, k, lam)
      X <- U[bi, , drop = FALSE]
      V <- block_solve(pj, npt, X, w, r, k, lam)
    }
  }
  list(a = a, b = b, U = U, V = V,
       b_lev = levels(tr$batter_f), p_lev = levels(tr$pt_f), k = k, lam = lam)
}

# Weighted ridge solve of one k-vector per group: rows with group id g,
# design X (n x k), weights w, target r.
block_solve <- function(g, ng, X, w, r, k, lam) {
  dt <- data.table(g = g, w = w, r = r, X)
  xn <- names(dt)[-(1:3)]
  sums <- dt[, {
    xm <- as.matrix(.SD[, xn, with = FALSE])
    cp <- crossprod(xm, xm * w)
    tv <- crossprod(xm, w * r)
    as.list(c(cp[upper.tri(cp, diag = TRUE)], tv))
  }, keyby = g]
  out <- matrix(0, ng, k)
  iu <- which(upper.tri(diag(k), diag = TRUE))
  for (row in seq_len(nrow(sums))) {
    v <- as.numeric(sums[row, -1])
    A <- matrix(0, k, k); A[iu] <- v[seq_along(iu)]; A <- A + t(A) - diag(diag(A), k)
    tv <- v[(length(iu) + 1):(length(iu) + k)]
    out[sums$g[row], ] <- solve(A + diag(lam, k), tv)
  }
  out
}

mf_predict <- function(fit, newd) {
  bi <- match(as.character(newd$batter_f), fit$b_lev)
  pj <- match(as.character(newd$pt_f), fit$p_lev)
  a <- ifelse(is.na(bi), 0, fit$a[bi]); b <- ifelse(is.na(pj), 0, fit$b[pj])
  uv <- 0
  if (fit$k > 0) {
    U <- fit$U[ifelse(is.na(bi), 1, bi), , drop = FALSE]; U[is.na(bi), ] <- 0
    V <- fit$V[ifelse(is.na(pj), 1, pj), , drop = FALSE]; V[is.na(pj), ] <- 0
    uv <- rowSums(U * V)
  }
  plogis(newd$eta + a + b + uv)
}

KS <- c(1, 2, 3); LAMS <- c(5, 20, 80, 320)
all_gains <- list(); all_sel <- list()

for (stage in names(BASE)) {
  cat("\n======== stage:", stage, "========\n")
  t <- load_stage(stage)
  t[, batter_f := factor(batter)]
  t[, pt_f := factor(pitch_type)]
  cachef <- paste0("models/matchup/", stage, if (SMOKE) "_smoke", ".rds")

  if (file.exists(cachef)) {
    res <- readRDS(cachef); cat("cached selection + fits\n")
  } else {
    sel_rows <- t$in_sel; val <- t[split == "valid"]
    sel <- CJ(k = KS, lam = LAMS)
    sel[, ll := NA_real_]
    f_main_sel <- mf_fit(t[sel_rows], 0, 0)
    ll0 <- log_loss(val$y, mf_predict(f_main_sel, val))
    for (i in seq_len(nrow(sel))) {
      f <- mf_fit(t[sel_rows], sel$k[i], sel$lam[i])
      sel[i, ll := log_loss(val$y, mf_predict(f, val))]
      cat(sprintf("  select k=%d lam=%3d: valid ll %.6f (mains %.6f)\n",
                  sel$k[i], sel$lam[i], sel$ll[i], ll0))
    }
    best <- sel[which.min(ll)]
    cat(sprintf("  best: k=%d lam=%d\n", best$k, best$lam))
    f_main <- mf_fit(t[split == "train"], 0, 0)
    f_mf   <- mf_fit(t[split == "train"], best$k, best$lam)
    res <- list(sel = sel, ll0_sel = ll0, best = best, f_main = f_main, f_mf = f_mf)
    saveRDS(res, cachef)
  }

  # Unstructured comparison: batter x pitch-type RE next to re-estimated mains.
  ref <- paste0("models/matchup/", stage, "_re_eta", if (SMOKE) "_smoke", ".rds")
  te <- t[split == "test"]
  if (file.exists(ref)) {
    eta_re <- readRDS(ref)
  } else {
    tr <- droplevels(t[split == "train"])
    tr[, batter_pt := factor(paste(batter, pitch_type, sep = "_"))]
    te2 <- copy(te)
    te2[, batter_pt := factor(paste(batter, pitch_type, sep = "_"))]
    cat("  fitting batter_pt RE (bam)\n")
    fit <- bam(y ~ pitch_type + s(batter_f, bs = "re") + s(batter_pt, bs = "re") + offset(eta),
               family = binomial, data = tr, discrete = TRUE, nthreads = 2)
    eta_re <- predict_with_unseen(fit, tr, te2, re_vars = c("batter_f", "batter_pt"), type = "link")
    saveRDS(eta_re, ref)
    print(summary(fit)$s.table)
  }

  p0     <- plogis(te$eta)
  p_main <- mf_predict(res$f_main, te)
  p_mf   <- mf_predict(res$f_mf, te)
  p_re   <- plogis(eta_re)
  g <- rbind(
    cbind(what = "mains vs offset",        gain(te$y, p_main, p0,     te$game_pk)),
    cbind(what = "MF vs mains",            gain(te$y, p_mf,   p_main, te$game_pk)),
    cbind(what = "cell RE vs mains",       gain(te$y, p_re,   p_main, te$game_pk)),
    cbind(what = "MF vs cell RE",          gain(te$y, p_mf,   p_re,   te$game_pk)),
    cbind(what = "MF vs offset (total)",   gain(te$y, p_mf,   p0,     te$game_pk)))
  g <- cbind(stage = stage, g)
  cat("\n==== 2024 test gains (negative = first better), stage", stage, "====\n")
  print(g)
  all_gains[[stage]] <- g; all_sel[[stage]] <- cbind(stage = stage, res$sel)

  v <- data.table(pitch_type = res$f_mf$p_lev, round(res$f_mf$V, 4))
  cat("pitch-type loadings (V):\n"); print(v)
  fwrite(v, paste0("output/tables/matchup_V_", stage, ".csv"))
}

fwrite(rbindlist(all_gains), "output/tables/matchup_gains.csv")
fwrite(rbindlist(all_sel), "output/tables/matchup_select.csv")
cat("Done.\n")
