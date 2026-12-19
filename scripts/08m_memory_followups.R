# 08m_memory_followups.R
# Three incremental questions on top of the 08l champion spec (M1), all run
# on the 08l caches (old eta_G baseline): incremental comparisons proved
# baseline-insensitive in 08e, so these do NOT wait for the 08n/08o rebuild;
# any adopted winner gets re-checked on the new baseline there.
#
#   T1  M2 difference vector: te(dxp - dxd, dzp - dzd) per swung class --
#       the head-on encoding of "how much MORE (and which way) did it break
#       vs the memory than it looked at the decision point". The M1 panels
#       show opposite-sign gradients (plate vs decision point), i.e. M1 is
#       emulating a difference function additively; does the direct
#       difference term add anything on top?
#   T2  Recency: split each nn distance surface by how many pitches back
#       the memory is (rec: <= 2 back, old: >= 3 back). Overlaps lag1 for
#       rec, so interpret as incremental only.
#   T3  Chase location (user question 2026-12-19): the vector/distance
#       surfaces assume translation invariance -- a chase memory is a chase
#       memory wherever it was. Split the swing chase memory by WHERE the
#       chase was (low: below the zone, plate_z_norm < 0, vs other) with
#       the 08h masking machinery; separate distance + vector surfaces.
#
# Each test is one fit, compared to the cached M1 fit on identical rows,
# 2024 game bootstrap. Runtime ~1-1.5h (5 fits + one memory-pass rebuild).
# Caches: models/memtests/. SMOKE=1 subsamples 400 games.
# Output: output/tables/memory_followups_{gains,terms}.csv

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
dir.create("models/memtests", showWarnings = FALSE, recursive = TRUE)
stopifnot(file.exists("models/vecmem/fit_swing_M1.rds"))

VEC4 <- c("nn_dxp_swung", "nn_dzp_swung", "nn_dxd_swung", "nn_dzd_swung")
SW6  <- c("has_nn_swung", "nn_tun_swung", "nn_sep_swung",
          "has_pnn_swung", "pnn_tun_swung", "pnn_sep_swung")
BACK1 <- "nn_back_swung"
split_cols <- function(cols, s2) sub("swung", paste0("swung", s2), cols)
vec_terms <- function(classes) {
  unlist(lapply(classes, function(o) c(
    sprintf("te(nn_dxp_%s, nn_dzp_%s, by = has_nn_%s, k = c(6, 6))", o, o, o),
    sprintf("te(nn_dxd_%s, nn_dzd_%s, by = has_nn_%s, k = c(6, 6))", o, o, o))))
}
swung_split_terms <- function(pre) paste0(
  "te(", pre, "_tun_swung", c("z", "c"), ", ", pre, "_sep_swung", c("z", "c"),
  ", by = has_", pre, "_swung", c("z", "c"), ", k = c(6, 6))", collapse = " + ")
clamp_tr <- function(t, cols, has_of) {
  for (cl in cols) {
    v <- t[split != "test" & get(has_of[[cl]]) == 1, get(cl)]
    b <- quantile(v, c(0.005, 0.995))
    set(t, j = cl, value = pmin(pmax(t[[cl]], b[1]), b[2]))
  }
}

## ---- extra memory columns for the swing table ------------------------------
# One rebuild of the memory passes over pitches.rds, stashing per pass:
#   pass z / c  : back counts for the split swung classes (T2)
#   pass cl / co: chase-low / chase-other distance + vector columns (T3)
# plus pass 1 back counts for ball / cstr (T2). Merged into the cached tab.

feat_cache <- paste0("models/memtests/swing_extra", sfx, ".rds")
if (file.exists(feat_cache)) {
  feat <- readRDS(feat_cache)
} else {
  d <- readRDS("data/processed/pitches.rds")
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)
  d[, iz := abs(plate_x) <= 0.83 & plate_z_norm >= 0 & plate_z_norm <= 1 &
            !is.na(plate_x) & !is.na(plate_z_norm)]
  d[, lowb := !is.na(plate_z_norm) & plate_z_norm < 0]

  run_mem <- function() {
    old <- grep("^(nn|pnn)_(tun|sep|back|dc|dxp|dzp|dxd|dzd)_|^has_(nn|pnn)_",
                names(d), value = TRUE)
    old <- old[!grepl("_sv$|swungz|swungc|swungl|swungo", old)]
    if (length(old)) d[, (old) := NULL]
    add_nearest_memory(d, tau_seq); add_prev_pa_memory(d, tau_seq)
  }
  stash <- function(cols, new) for (i in seq_along(cols)) d[, (new[i]) := get(cols[i])]

  d[, `:=`(is_whiff_sv = is_whiff, is_foul_sv = is_foul)]

  run_mem()                                        # pass 1: standard (OUT3)
  stash(c("nn_back_ball", "nn_back_cstr"), c("bk_ball", "bk_cstr"))

  d[, `:=`(is_whiff = is_whiff_sv & iz, is_foul = is_foul_sv & iz)]
  run_mem()                                        # pass z: in-zone swings
  stash(BACK1, "bk_swungz")

  d[, `:=`(is_whiff = is_whiff_sv & !iz, is_foul = is_foul_sv & !iz)]
  run_mem()                                        # pass c: all chases
  stash(BACK1, "bk_swungc")

  d[, `:=`(is_whiff = is_whiff_sv & !iz & lowb, is_foul = is_foul_sv & !iz & lowb)]
  run_mem()                                        # pass cl: low chases
  stash(c(SW6, VEC4), split_cols(c(SW6, VEC4), "l"))

  d[, `:=`(is_whiff = is_whiff_sv & !iz & !lowb, is_foul = is_foul_sv & !iz & !lowb)]
  run_mem()                                        # pass co: other chases
  stash(c(SW6, VEC4), split_cols(c(SW6, VEC4), "o"))

  extra <- c("bk_ball", "bk_cstr", "bk_swungz", "bk_swungc",
             split_cols(c(SW6, VEC4), "l"), split_cols(c(SW6, VEC4), "o"))
  feat <- d[, c(SEQ_KEY, extra), with = FALSE]
  saveRDS(feat, feat_cache)
  rm(d); invisible(gc())
}

## ---- assemble tables --------------------------------------------------------

ts <- readRDS("models/vecmem/tab_swing.rds")
ts[feat, on = SEQ_KEY, (setdiff(names(feat), SEQ_KEY)) :=
     mget(paste0("i.", setdiff(names(feat), SEQ_KEY)))]
stopifnot(!anyNA(ts$bk_swungz[ts$has_nn_swungz == 1]))
stopifnot(ts[, all((has_nn_swungl == 1 | has_nn_swungo == 1) == (has_nn_swungc == 1))])
cat("chase memory coverage: low", round(ts[, mean(has_nn_swungl)], 3),
    "other", round(ts[, mean(has_nn_swungo)], 3),
    "pooled", round(ts[, mean(has_nn_swungc)], 3), "\n")

# clamp the new chase-split distance and vector columns (train quantiles)
for (s2 in c("l", "o")) {
  dcols <- paste0("nn_", c("tun", "sep"), "_swung", s2)
  for (cl in dcols) {
    b <- quantile(ts[split != "test" & get(paste0("has_nn_swung", s2)) == 1, get(cl)], 0.995)
    set(ts, j = cl, value = pmin(ts[[cl]], b))
  }
  vcols <- split_cols(VEC4, s2)
  clamp_tr(ts, vcols, setNames(as.list(rep(paste0("has_nn_swung", s2), 4)), vcols))
}

# T1 columns (difference vectors) + T2 dummies, swing
for (o in c("swungz", "swungc")) {
  ts[, (paste0("nn_ddx_", o)) := get(paste0("nn_dxp_", o)) - get(paste0("nn_dxd_", o))]
  ts[, (paste0("nn_ddz_", o)) := get(paste0("nn_dzp_", o)) - get(paste0("nn_dzd_", o))]
  dd <- paste0("nn_dd", c("x", "z"), "_", o)
  clamp_tr(ts, dd, setNames(as.list(rep(paste0("has_nn_", o), 2)), dd))
}
bk_of <- c(swungz = "bk_swungz", swungc = "bk_swungc", ball = "bk_ball", cstr = "bk_cstr")
for (o in names(bk_of)) {
  h <- paste0("has_nn_", o)
  ts[, (paste0(h, "_rec")) := as.numeric(get(h) == 1 & get(bk_of[[o]]) <= 2)]
  ts[, (paste0(h, "_old")) := as.numeric(get(h) == 1 & get(bk_of[[o]]) >= 3)]
}
cat("swing rec/old shares:",
    paste(names(bk_of), sapply(names(bk_of), function(o)
      sprintf("%.2f/%.2f", ts[, mean(get(paste0("has_nn_", o, "_rec")))],
              ts[, mean(get(paste0("has_nn_", o, "_old")))])), collapse = "  "), "\n")

# whiff: back columns via one table rebuild, then merge onto the cache
tw <- readRDS("models/vecmem/tab_whiff.rds")
backw_cache <- paste0("models/memtests/whiff_back", sfx, ".rds")
if (file.exists(backw_cache)) {
  bw <- readRDS(backw_cache)
} else {
  tw2 <- build_full_sequence_table(tau_seq, "data/processed/whiff_baseline_bpt_eta.rds",
                                   extra_cols = c("nn_back_swung", "nn_back_ball", "nn_back_cstr"),
                                   eta_col = "eta_G")
  bw <- tw2[, c(SEQ_KEY, "nn_back_swung", "nn_back_ball", "nn_back_cstr"), with = FALSE]
  saveRDS(bw, backw_cache)
  rm(tw2); invisible(gc())
}
tw[bw, on = SEQ_KEY, `:=`(bk_swung = i.nn_back_swung, bk_ball = i.nn_back_ball,
                          bk_cstr = i.nn_back_cstr)]
for (o in OUT3) {
  h <- paste0("has_nn_", o)
  tw[, (paste0(h, "_rec")) := as.numeric(get(h) == 1 & get(paste0("bk_", o)) <= 2)]
  tw[, (paste0(h, "_old")) := as.numeric(get(h) == 1 & get(paste0("bk_", o)) >= 3)]
}
tw[, nn_ddx_swung := nn_dxp_swung - nn_dxd_swung]
tw[, nn_ddz_swung := nn_dzp_swung - nn_dzd_swung]
clamp_tr(tw, c("nn_ddx_swung", "nn_ddz_swung"),
         list(nn_ddx_swung = "has_nn_swung", nn_ddz_swung = "has_nn_swung"))

if (SMOKE) {
  set.seed(1)
  ts <- ts[game_pk %in% sample(unique(game_pk), 400)]
  tw <- tw[game_pk %in% sample(unique(game_pk), 400)]
}

## ---- formulas ---------------------------------------------------------------

f_whiff1 <- update(seq_formula(),
  as.formula(paste("~ . +", paste(vec_terms("swung"), collapse = " + "))))
f_swing0 <- as.formula(paste("y ~ 1 + offset(eta) +",
  paste(c(SEQ_TERMS$core, SEQ_TERMS$lag1,
          mem_terms("nn", c("ball", "cstr")), swung_split_terms("nn"),
          SEQ_TERMS$tf,
          mem_terms("pnn", c("ball", "cstr")), swung_split_terms("pnn")),
        collapse = " + ")))
f_swing1 <- update(f_swing0,
  as.formula(paste("~ . +",
    paste(vec_terms(c("swungz", "swungc")), collapse = " + "))))

dd_terms <- function(classes) sapply(classes, function(o)
  sprintf("te(nn_ddx_%s, nn_ddz_%s, by = has_nn_%s, k = c(6, 6))", o, o, o))
rec_terms <- function(classes) unlist(lapply(classes, function(o) c(
  sprintf("te(nn_tun_%s, nn_sep_%s, by = has_nn_%s_rec, k = c(6, 6))", o, o, o),
  sprintf("te(nn_tun_%s, nn_sep_%s, by = has_nn_%s_old, k = c(6, 6))", o, o, o))))
drop_nn_dist <- function(f, classes) {
  tl <- attr(terms(f), "term.labels")
  pat <- paste0("^te\\(nn_tun_(", paste(classes, collapse = "|"), "),")
  reformulate(c("1", "offset(eta)", tl[!grepl(pat, tl)]), response = "y")
}

# swing T1 / T2 / T3
f_s_M2   <- update(f_swing1, as.formula(paste("~ . +",
              paste(dd_terms(c("swungz", "swungc")), collapse = " + "))))
f_s_rec  <- update(drop_nn_dist(f_swing1, names(bk_of)), as.formula(paste("~ . +",
              paste(rec_terms(names(bk_of)), collapse = " + "))))
f_s_chl  <- local({
  tl <- attr(terms(f_swing1), "term.labels")
  tl <- tl[!grepl("^te\\(nn_(tun|dxp|dxd)_swungc,", tl)]
  add <- c(sprintf("te(nn_tun_swung%s, nn_sep_swung%s, by = has_nn_swung%s, k = c(6, 6))",
                   c("l", "o"), c("l", "o"), c("l", "o")),
           vec_terms(c("swungl", "swungo")))
  reformulate(c("1", "offset(eta)", tl, add), response = "y")
})
# whiff T1 / T2
f_w_M2  <- update(f_whiff1, as.formula(paste("~ . +", dd_terms("swung"))))
f_w_rec <- update(drop_nn_dist(f_whiff1, OUT3), as.formula(paste("~ . +",
             paste(rec_terms(OUT3), collapse = " + "))))

## ---- fit and score ----------------------------------------------------------

run_test <- function(name, stage, t, f, fit_M1) {
  tr <- t[split != "test"]; te_ <- t[split == "test"]
  cache <- paste0("models/memtests/fit_", name, sfx, ".rds")
  if (file.exists(cache)) fit <- readRDS(cache) else {
    cat("fitting", name, "on", nrow(tr), "rows\n")
    fit <- fit_offset(f, tr); saveRDS(fit, cache)
  }
  p1 <- as.numeric(predict(fit_M1, te_, type = "response"))
  p2 <- as.numeric(predict(fit, te_, type = "response"))
  b <- bootstrap_ll_diff(te_$y, p2, p1, te_$game_pk)
  s <- summary(fit)$s.table
  new_terms <- data.table(test = name, stage = stage, term = rownames(s),
                          edf = round(s[, "edf"], 1), chi = round(s[, "Chi.sq"], 1))
  list(gain = data.table(test = name, stage = stage,
                         diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]]),
       terms = new_terms)
}

fitS <- readRDS("models/vecmem/fit_swing_M1.rds")
fitW <- readRDS("models/vecmem/fit_whiff_M1.rds")

res <- list(
  run_test("T1_diffvec_swing", "swing", ts, f_s_M2,  fitS),
  run_test("T2_recency_swing", "swing", ts, f_s_rec, fitS),
  run_test("T3_chaseloc_swing", "swing", ts, f_s_chl, fitS),
  run_test("T1_diffvec_whiff", "whiff", tw, f_w_M2,  fitW),
  run_test("T2_recency_whiff", "whiff", tw, f_w_rec, fitW))

gains <- rbindlist(lapply(res, `[[`, "gain"))
terms <- rbindlist(lapply(res, `[[`, "terms"))
fwrite(gains, paste0("output/tables/memory_followups_gains", sfx, ".csv"))
fwrite(terms, paste0("output/tables/memory_followups_terms", sfx, ".csv"))
cat("\n==== 2024 gains vs M1 (negative = the variant helps) ====\n")
print(gains)
cat("\n==== new terms ====\n")
print(terms[grepl("dd|_rec|_old|swungl|swungo", term)])
cat("Done.\n")
