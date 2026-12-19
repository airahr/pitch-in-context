# 08h: does the batter's own BALL memory come from borderline balls?
# User question (2026-12-18): "볼이 얼마나 볼이었냐"가 뭉뚱그려져 있다.
# For umpire memory this split was decisive (06e: borderline-only ubn beats
# all-pitch unn). Here the same split is applied to the batter's own ball
# memory in the SWING stage: the remembered taken ball is classed by its
# take-baseline strike probability (plogis(eta_T3), borderline = 0.2-0.8,
# same rule as 06e). nn_ball and pnn_ball are each replaced by two memories
# (ballb = closest borderline ball, ballo = closest obvious ball).
# M0 = standard full sequence model, M1 = ball memories split; both on the
# eta_G baseline (08e), fit on 2023 (split != "test"), scored once on 2024,
# game bootstrap. Hypothesis: the ball-memory effect concentrates in ballb.
# Runtime: ~2h (3 memory passes ~15 min + 2 full sequence bam fits).
# Cache: models/ballmem/. Output: output/tables/ball_memory_{gains,terms}.csv

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
BASE <- "data/processed/swing_baseline_bpt_eta.rds"
dir.create("models/ballmem", showWarnings = FALSE, recursive = TRUE)

BALL6  <- c("has_nn_ball", "nn_tun_ball", "nn_sep_ball",
            "has_pnn_ball", "pnn_tun_ball", "pnn_sep_ball")
split_cols <- function(sfx2) sub("ball", paste0("ball", sfx2), BALL6)

tab_cache <- paste0("models/ballmem/tab", sfx, ".rds")
if (file.exists(tab_cache)) {
  t <- readRDS(tab_cache)
} else {
  d <- readRDS("data/processed/pitches.rds")
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)

  # borderline flag for every taken ball, from the take-stage baseline
  tk <- readRDS("data/processed/take_baseline_eta.rds")
  d[tk, on = c("game_pk", "at_bat_number", "pitch_number"),
    p_str := plogis(i.eta_T3)]
  d[, bdl := !is.na(p_str) & p_str >= 0.2 & p_str <= 0.8]
  cat("taken balls with take eta:", d[is_ball == TRUE, mean(!is.na(p_str))],
      "| borderline share among balls:", d[is_ball == TRUE, mean(bdl)], "\n")

  run_mem <- function() {
    # drop every column a previous pass wrote: the memory functions update
    # only matched rows, so stale median-filled values would otherwise
    # survive on rows with no memory and poison the recomputed has_ flags
    old <- grep("^(nn|pnn)_(tun|sep|back|dc|dxp|dzp|dxd|dzd)_|^has_(nn|pnn)_", names(d), value = TRUE)
    old <- old[!grepl("_sv$|ballb|ballo", old)]
    if (length(old)) d[, (old) := NULL]
    add_nearest_memory(d, tau_seq); add_prev_pa_memory(d, tau_seq)
  }
  stash <- function(cols, new) for (i in seq_along(cols)) d[, (new[i]) := get(cols[i])]

  run_mem()                                   # pass 1: standard
  stash(BALL6, paste0(BALL6, "_sv"))
  d[, is_ball_sv := is_ball]

  d[, is_ball := is_ball_sv & bdl]            # pass 2: borderline balls only
  run_mem()
  stash(BALL6, split_cols("b"))

  d[, is_ball := is_ball_sv & !bdl]           # pass 3: obvious balls only
  run_mem()
  stash(BALL6, split_cols("o"))

  d[, is_ball := is_ball_sv]                  # restore standard
  stash(paste0(BALL6, "_sv"), BALL6)

  extra <- c(mem_cols("nn"), mem_cols("pnn"), "times_faced",
             split_cols("b"), split_cols("o"))
  feat <- d[, c(SEQ_KEY, extra), with = FALSE]
  rm(d); invisible(gc())

  t <- build_sequence_table(tau_seq, eta_col = "eta_G", base_file = BASE)
  t[feat, on = SEQ_KEY, (extra) := mget(paste0("i.", extra))]
  stopifnot(!anyNA(t[, c(mem_cols("nn"), mem_cols("pnn")), with = FALSE]))
  clamp_seq_distances(t)
  for (s2 in c("b", "o")) for (pre in c("nn", "pnn")) for (v in c("tun", "sep")) {
    cl <- paste0(pre, "_", v, "_ball", s2); h <- paste0("has_", pre, "_ball", s2)
    b <- quantile(t[split != "test" & get(h) == 1, get(cl)], 0.995)
    set(t, j = cl, value = pmin(t[[cl]], b))
  }
  saveRDS(t, tab_cache)
}
cat("memory coverage: has_nn_ball", t[, mean(has_nn_ball)],
    "ballb", t[, mean(has_nn_ballb)], "ballo", t[, mean(has_nn_ballo)], "\n")

if (SMOKE) {
  set.seed(1); g <- sample(unique(t$game_pk), 400)
  t <- t[game_pk %in% g]
}

ball_split_terms <- function(pre) paste0(
  "te(", pre, "_tun_ball", c("b", "o"), ", ", pre, "_sep_ball", c("b", "o"),
  ", by = has_", pre, "_ball", c("b", "o"), ", k = c(6, 6))", collapse = " + ")
f0 <- seq_formula()
f1 <- as.formula(paste("y ~ 1 + offset(eta) +",
  paste(c(SEQ_TERMS$core, SEQ_TERMS$lag1,
          mem_terms("nn", c("swung", "cstr")), ball_split_terms("nn"),
          SEQ_TERMS$tf,
          mem_terms("pnn", c("swung", "cstr")), ball_split_terms("pnn")),
        collapse = " + ")))

tr <- t[split != "test"]; te <- t[split == "test"]
fits <- list()
for (which in c("M0", "M1")) {
  cache <- paste0("models/ballmem/fit_", which, sfx, ".rds")
  if (file.exists(cache)) { fits[[which]] <- readRDS(cache); next }
  cat("fitting", which, "on", nrow(tr), "rows\n")
  fits[[which]] <- fit_offset(if (which == "M0") f0 else f1, tr)
  saveRDS(fits[[which]], cache)
}

p0 <- as.numeric(predict(fits$M0, te, type = "response"))
p1 <- as.numeric(predict(fits$M1, te, type = "response"))
pb <- plogis(te$eta)
g1 <- bootstrap_ll_diff(te$y, p1, p0, te$game_pk)
g0 <- bootstrap_ll_diff(te$y, p0, pb, te$game_pk)
g2 <- bootstrap_ll_diff(te$y, p1, pb, te$game_pk)
gains <- data.table(what = c("seq M0 vs baseline", "seq M1 vs baseline",
                             "M1 vs M0 (neg = split helps)"),
                    diff = c(g0[1], g2[1], g1[1]),
                    ci_low = c(g0[2], g2[2], g1[2]),
                    ci_high = c(g0[3], g2[3], g1[3]))
fwrite(gains, paste0("output/tables/ball_memory_gains", sfx, ".csv"))
cat("\n==== 2024 test gains ====\n"); print(gains)

st <- function(f, w) { s <- summary(f)$s.table
  data.table(model = w, term = rownames(s), edf = round(s[, "edf"], 1),
             chi = round(s[, "Chi.sq"], 1)) }
terms <- rbind(st(fits$M0, "M0"), st(fits$M1, "M1"))
fwrite(terms, paste0("output/tables/ball_memory_terms", sfx, ".csv"))
cat("\n==== ball-related smooth terms ====\n")
print(terms[grepl("ball", term)])
cat("Done.\n")
