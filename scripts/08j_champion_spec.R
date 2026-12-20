# 08j_champion_spec.R
# The 08j cycle, part 1 of 2: compose the champion sequence spec and settle
# the decision-distance consistency question end to end.
#
# (A) CHAMPION COMPOSITION. Every winner so far was tested against its own
#     comparator but never combined: 08i 4-class memory (swungz/swungc/ball/
#     cstr), 08l vector surfaces, T1 difference vectors, T4 platoon-split
#     vectors (swing only; whiff ns -> pooled), T3c chase-memory-location
#     layer (main + 6 ti), whiff on the NEW y (foul_tip = whiff). One model
#     per stage, fit 2023, scored once on 2024 vs eta_G (game bootstrap).
#
# (B) DISTANCE CONSISTENCY, END TO END (user challenge 2026-12-19: "the
#     baseline and the sequence layer must look at the SAME decision point,
#     otherwise the evaluation is wrong"). 08n only swapped the baseline
#     under the OLD time-tau sequence coordinates; piecewise tests can miss
#     a consistency gain. Here the full swing stack is built twice:
#       time stack: eta_G (time-tau F + bpt) + sequence coords at tau=0.25s
#       dist stack: dist F (28.75 ft, 08n cache) -> bpt layer -> sequence
#                   coords at row-wise tau(28.75 ft)
#     and the two champion fits are compared on common 2024 pitches. In the
#     dist stack both pitches of every pair are evaluated on the SAME plane
#     (y = 28.75 ft), which is also conceptually cleaner. Whiff is excluded:
#     08k found no interior decision point there (cutoff 0 = plate location
#     is everything), so there is no distance claim to be consistent with.
#
# Not here: component-wise s_i (08j2, needs the champion fit), new figures.
# Runtime: ~1h bpt + ~30min tables + 3 champion fits (~1-1.5h each) = ~5h.
# Caches: models/champion/, data/processed/swing_baseline_dist_bpt_eta.rds.
# Output: output/tables/champion_{gains,terms}.csv
# SMOKE=1: 300 games, skips cached-comparator checks.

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
D_FT  <- 28.75
KEY   <- SEQ_KEY
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
dir.create("models/champion", showWarnings = FALSE, recursive = TRUE)

DIST_F   <- paste0("data/processed/swing_baseline_dist_eta", sfx, ".rds")
DIST_BPT <- paste0("data/processed/swing_baseline_dist_bpt_eta", sfx, ".rds")
TIME_BPT <- "data/processed/swing_baseline_bpt_eta.rds"
WHIFF_BPT <- paste0("data/processed/whiff_baseline_dist_bpt_eta", sfx, ".rds")

## ---- shared helpers (08l / 08m conventions) ---------------------------------

VEC4 <- c("nn_dxp_swung", "nn_dzp_swung", "nn_dxd_swung", "nn_dzd_swung")
SW6  <- c("has_nn_swung", "nn_tun_swung", "nn_sep_swung",
          "has_pnn_swung", "pnn_tun_swung", "pnn_sep_swung")
split_cols <- function(cols, s2) sub("swung", paste0("swung", s2), cols)

clamp_vectors <- function(t, cols) {
  for (cl in cols) {
    h <- sub("^(nn|pnn)_(dxp|dzp|dxd|dzd)_", "has_\\1_", cl)
    b <- quantile(t[split != "test" & get(h) == 1, get(cl)], c(0.005, 0.995))
    set(t, j = cl, value = pmin(pmax(t[[cl]], b[1]), b[2]))
  }
}
add_dd <- function(t, classes) {
  for (o in classes) {
    t[, (paste0("nn_ddx_", o)) := get(paste0("nn_dxp_", o)) - get(paste0("nn_dxd_", o))]
    t[, (paste0("nn_ddz_", o)) := get(paste0("nn_dzp_", o)) - get(paste0("nn_dzd_", o))]
    for (ax in c("x", "z")) {
      cl <- paste0("nn_dd", ax, "_", o)
      b <- quantile(t[split != "test" & get(paste0("has_nn_", o)) == 1, get(cl)], c(0.005, 0.995))
      set(t, j = cl, value = pmin(pmax(t[[cl]], b[1]), b[2]))
    }
  }
}
add_platoon <- function(t, classes) {
  t[, sh := as.numeric(substr(hand_group, 1, 1) == substr(hand_group, 3, 3))]
  for (o in classes) {
    h <- paste0("has_nn_", o)
    t[, (paste0(h, "_sh")) := get(h) * sh]
    t[, (paste0(h, "_oh")) := get(h) * (1 - sh)]
  }
}
# chase-memory location in the vector frame (T3c v2): plate coords only,
# independent of the projection tau, so identical construction in both stacks
add_t3c_coords <- function(t) {
  t[, x_in := 12 * plate_x * fifelse(stand == "L", 1, -1)]
  t[, nn_mxi_swungc := fifelse(has_nn_swungc == 1, x_in - nn_dxp_swungc, 0)]
  t[, nn_mzn_swungc := fifelse(has_nn_swungc == 1,
       (plate_z - nn_dzp_swungc / 12 - sz_bot) / (sz_top - sz_bot), 0)]
  for (cl in c("nn_mxi_swungc", "nn_mzn_swungc")) {
    b <- quantile(t[split != "test" & has_nn_swungc == 1, get(cl)], c(0.005, 0.995))
    set(t, j = cl, value = pmin(pmax(t[[cl]], b[1]), b[2]))
  }
}

vec_terms <- function(classes) {
  unlist(lapply(classes, function(o) c(
    sprintf("te(nn_dxp_%s, nn_dzp_%s, by = has_nn_%s, k = c(6, 6))", o, o, o),
    sprintf("te(nn_dxd_%s, nn_dzd_%s, by = has_nn_%s, k = c(6, 6))", o, o, o))))
}
vec_terms_by <- function(o, by) c(
  sprintf("te(nn_dxp_%s, nn_dzp_%s, by = %s, k = c(6, 6))", o, o, by),
  sprintf("te(nn_dxd_%s, nn_dzd_%s, by = %s, k = c(6, 6))", o, o, by))
dd_term <- function(o, by = paste0("has_nn_", o))
  sprintf("te(nn_ddx_%s, nn_ddz_%s, by = %s, k = c(6, 6))", o, o, by)
swung_split_terms <- function(pre) paste0(
  "te(", pre, "_tun_swung", c("z", "c"), ", ", pre, "_sep_swung", c("z", "c"),
  ", by = has_", pre, "_swung", c("z", "c"), ", k = c(6, 6))", collapse = " + ")

## ---- Part 1: bpt layer on the distance baseline (swing) ---------------------

if (file.exists(DIST_BPT)) { cat("Part 1 (dist bpt): cached\n") } else {
  cat("\n==== Part 1: batter x pitch-type layer on the 28.75 ft baseline ====\n")
  stopifnot(file.exists(DIST_F))
  d <- readRDS("data/processed/pitches.rds")
  m <- prepare_swing_data(d, stage = "swing")
  rm(d); invisible(gc())
  base <- readRDS(DIST_F)
  t <- merge(base, m[, c(KEY, "batter", "pitch_type"), with = FALSE], by = KEY)
  stopifnot(nrow(t) == nrow(base))
  rm(m); invisible(gc())
  setnames(t, "eta_B", "eta")
  t[, batter_f := factor(batter)]
  t[, batter_pt := factor(paste(batter, pitch_type, sep = "_"))]
  t[, pitch_type := factor(pitch_type)]
  tr <- droplevels(t[split != "test"])
  cat("fitting batter_pt RE on", nrow(tr), "rows\n")
  fit <- bam(y ~ pitch_type + s(batter_f, bs = "re") + s(batter_pt, bs = "re") + offset(eta),
             family = binomial, data = tr, discrete = TRUE, nthreads = 2)
  print(round(summary(fit)$s.table, 2))
  eta_G <- predict_with_unseen(fit, tr, t, re_vars = c("batter_f", "batter_pt"), type = "link")
  te_ <- t[split == "test"]
  b <- bootstrap_ll_diff(te_$y, plogis(eta_G[t$split == "test"]), plogis(te_$eta), te_$game_pk)
  cat(sprintf("2024: dist eta_G vs dist F (neg = RE layer helps): %.6f [%.6f, %.6f]\n",
              b[[1]], b[[2]], b[[3]]))
  out <- t[, c(KEY, "split", "y"), with = FALSE]
  out[, `:=`(eta_B = t$eta, eta_G = eta_G)]
  saveRDS(out, DIST_BPT)
  rm(t, tr, te_, fit, base, out); invisible(gc())
}

## ---- Part 2a: swing table, TIME stack (vecmem tab + champion columns) -------

TAB_T <- paste0("models/champion/tab_swing_time", sfx, ".rds")
if (file.exists(TAB_T)) { tst <- readRDS(TAB_T) } else {
  cat("\n==== Part 2a: swing time-stack table ====\n")
  tst <- readRDS("models/archive/vecmem/tab_swing.rds")
  d <- readRDS("data/processed/pitches.rds")
  pc <- d[, c(KEY, "plate_x", "plate_z", "sz_bot", "sz_top", "stand"), with = FALSE]
  rm(d); invisible(gc())
  tst[pc, on = KEY, `:=`(plate_x = i.plate_x, plate_z = i.plate_z,
                         sz_bot = i.sz_bot, sz_top = i.sz_top, stand = i.stand)]
  rm(pc); invisible(gc())
  add_dd(tst, c("swungz", "swungc"))
  add_platoon(tst, c("swungz", "swungc"))
  add_t3c_coords(tst)
  saveRDS(tst, TAB_T)
}
if (SMOKE) { set.seed(1); tst <- tst[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))] }

## ---- Part 2b: swing table, DIST stack (row-wise tau at 28.75 ft) ------------

TAB_D <- paste0("models/champion/tab_swing_dist", sfx, ".rds")
if (file.exists(TAB_D)) { tsd <- readRDS(TAB_D) } else {
  cat("\n==== Part 2b: swing dist-stack table (fresh build) ====\n")
  d <- readRDS("data/processed/pitches.rds")
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)
  if (SMOKE) { set.seed(1); d <- d[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))] }
  d[, tau_row := pmax(t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, vy0, ay), 0)]
  d[is.na(tau_row), tau_row := tau_seq]
  cat("row-wise tau: median", round(median(d$tau_row), 4), "IQR",
      paste(round(quantile(d$tau_row, c(.25, .75)), 4), collapse = "-"), "\n")
  d[, surprisal := compute_surprisal(d, alpha = c(a1 = 20, a2 = 20, a3 = 20), cap = 8)]
  # sets x_dec/z_dec at the row tau; the memory passes below reuse that cache,
  # so every coordinate of this stack sits on the y = 28.75 ft plane
  add_prev_relation(d, d$tau_row)
  add_prev_outcome(d)
  d[, iz := abs(plate_x) <= 0.83 & plate_z_norm >= 0 & plate_z_norm <= 1 &
            !is.na(plate_x) & !is.na(plate_z_norm)]
  run_mem <- function() {
    old <- grep("^(nn|pnn)_(tun|sep|back|dc|dxp|dzp|dxd|dzd)_|^has_(nn|pnn)_",
                names(d), value = TRUE)
    old <- old[!grepl("_sv$|swungz|swungc", old)]
    if (length(old)) d[, (old) := NULL]
    add_nearest_memory(d, d$tau_row); add_prev_pa_memory(d, d$tau_row)
  }
  stash <- function(cols, new) for (i in seq_along(cols)) d[, (new[i]) := get(cols[i])]
  run_mem()
  stash(c(SW6, VEC4), paste0(c(SW6, VEC4), "_sv"))
  d[, `:=`(is_whiff_sv = is_whiff, is_foul_sv = is_foul)]
  d[, `:=`(is_whiff = is_whiff_sv & iz, is_foul = is_foul_sv & iz)]
  run_mem()
  stash(c(SW6, VEC4), split_cols(c(SW6, VEC4), "z"))
  d[, `:=`(is_whiff = is_whiff_sv & !iz, is_foul = is_foul_sv & !iz)]
  run_mem()
  stash(c(SW6, VEC4), split_cols(c(SW6, VEC4), "c"))
  d[, `:=`(is_whiff = is_whiff_sv, is_foul = is_foul_sv)]
  stash(paste0(c(SW6, VEC4), "_sv"), c(SW6, VEC4))

  feat_spine <- c("strikes", "surprisal", "has_prev", "same_type", "dvelo",
                  "tunnel_in", "platesep_in", "prev_out", paste0("prev_", PREV_OUTS))
  extra <- c(mem_cols("nn"), mem_cols("pnn"), "times_faced",
             split_cols(SW6, "z"), split_cols(SW6, "c"),
             split_cols(VEC4, "z"), split_cols(VEC4, "c"),
             "stand", "p_throws", "plate_x", "plate_z", "sz_bot", "sz_top")
  feat <- d[, c(KEY, feat_spine, extra), with = FALSE]
  rm(d); invisible(gc())

  base <- readRDS(DIST_BPT)
  tsd <- merge(base, feat, by = KEY)
  if (!SMOKE) stopifnot(nrow(tsd) == nrow(base))
  rm(base, feat); invisible(gc())
  tsd[, two_strikes := factor(fifelse(strikes == 2, "two", "lt2"), levels = c("lt2", "two"))]
  tsd[, eta := eta_G]
  tsd[, hand_group := paste(stand, p_throws, sep = "_")]
  stopifnot(!anyNA(tsd[, c(mem_cols("nn"), mem_cols("pnn"), "times_faced"), with = FALSE]))
  clamp_seq_distances(tsd)
  for (s2 in c("z", "c")) for (pre in c("nn", "pnn")) for (v in c("tun", "sep")) {
    cl <- paste0(pre, "_", v, "_swung", s2); h <- paste0("has_", pre, "_swung", s2)
    b <- quantile(tsd[split != "test" & get(h) == 1, get(cl)], 0.995)
    set(tsd, j = cl, value = pmin(tsd[[cl]], b))
  }
  clamp_vectors(tsd, c(split_cols(VEC4, "z"), split_cols(VEC4, "c")))
  add_dd(tsd, c("swungz", "swungc"))
  add_platoon(tsd, c("swungz", "swungc"))
  add_t3c_coords(tsd)
  saveRDS(tsd, TAB_D)
}

## ---- Part 2c: whiff table (fresh build on the new-y baseline) ---------------

TAB_W <- paste0("models/champion/tab_whiff", sfx, ".rds")
if (file.exists(TAB_W)) { tw <- readRDS(TAB_W) } else {
  cat("\n==== Part 2c: whiff table (new y) ====\n")
  tw <- build_full_sequence_table(tau_seq, WHIFF_BPT, extra_cols = VEC4,
                                  eta_col = "eta_G", y_col = "is_whiff")
  clamp_seq_distances(tw)
  clamp_vectors(tw, VEC4)
  add_dd(tw, "swung")
  saveRDS(tw, TAB_W)
}
if (SMOKE) { set.seed(1); tw <- tw[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))] }
cat("\nrows: swing time", nrow(tst), "| swing dist", nrow(tsd), "| whiff", nrow(tw), "\n")
cat("whiff y rate (new y, should be ~0.256):", round(mean(tw$y), 4), "\n")

## ---- Part 3: champion formulas ----------------------------------------------

f_swing0 <- as.formula(paste("y ~ 1 + offset(eta) +",
  paste(c(SEQ_TERMS$core, SEQ_TERMS$lag1,
          mem_terms("nn", c("ball", "cstr")), swung_split_terms("nn"),
          SEQ_TERMS$tf,
          mem_terms("pnn", c("ball", "cstr")), swung_split_terms("pnn")),
        collapse = " + ")))
platoon_add <- unlist(lapply(c("swungz", "swungc"), function(o) c(
  vec_terms_by(o, paste0("has_nn_", o, "_sh")),
  vec_terms_by(o, paste0("has_nn_", o, "_oh")),
  dd_term(o, paste0("has_nn_", o, "_sh")),
  dd_term(o, paste0("has_nn_", o, "_oh")))))
t3c_add <- c(
  "te(nn_mxi_swungc, nn_mzn_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mzn_swungc, nn_dzp_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mzn_swungc, nn_dzd_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mzn_swungc, nn_ddz_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mxi_swungc, nn_dxp_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mxi_swungc, nn_dxd_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mxi_swungc, nn_ddx_swungc, by = has_nn_swungc, k = c(5, 5))")
f_champ_s <- update(f_swing0,
  as.formula(paste("~ . +", paste(c(platoon_add, t3c_add), collapse = " + "))))
f_champ_w <- update(seq_formula(),
  as.formula(paste("~ . +", paste(c(vec_terms("swung"), dd_term("swung")), collapse = " + "))))

## ---- Part 4: fits and scoring -----------------------------------------------

fit_cached <- function(name, f, tr) {
  cache <- paste0("models/champion/fit_", name, sfx, ".rds")
  if (file.exists(cache)) return(readRDS(cache))
  cat("fitting", name, "on", nrow(tr), "rows\n")
  fit <- fit_offset(f, tr); saveRDS(fit, cache); fit
}
gains <- list(); TL <- list()
grow <- function(what, stage, b) data.table(stage = stage, what = what,
  diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]])
trow <- function(fit, stage, model) { s <- summary(fit)$s.table
  data.table(stage = stage, model = model, term = rownames(s),
             edf = round(s[, "edf"], 1), chi = round(s[, "Chi.sq"], 1)) }

# swing, time stack
tr <- tst[split != "test"]; teT <- tst[split == "test"]
rm(tst); invisible(gc())
fitT <- fit_cached("swing_time", f_champ_s, tr)
pT <- as.numeric(predict(fitT, teT, type = "response"))
gains$st <- grow("champion vs eta_G (total seq effect)", "swing_time",
                 bootstrap_ll_diff(teT$y, pT, plogis(teT$eta), teT$game_pk))
if (!SMOKE) {
  for (cmp in list(c("models/archive/memtests/fit_T3c_chasexy_swing.rds", "champion vs T3c full (adds platoon)"),
                   c("models/archive/memtests/fit_T1_diffvec_swing.rds", "champion vs T1 (adds T3c + platoon)"))) {
    if (!file.exists(cmp[1])) next
    pC <- try(as.numeric(predict(readRDS(cmp[1]), teT, type = "response")), silent = TRUE)
    if (inherits(pC, "try-error")) next
    gains[[cmp[2]]] <- grow(cmp[2], "swing_time", bootstrap_ll_diff(teT$y, pT, pC, teT$game_pk))
  }
}
TL$st <- trow(fitT, "swing_time", "champion")
rm(tr, fitT); invisible(gc())

# swing, dist stack
tr <- tsd[split != "test"]; teD <- tsd[split == "test"]
rm(tsd); invisible(gc())
fitD <- fit_cached("swing_dist", f_champ_s, tr)
pD <- as.numeric(predict(fitD, teD, type = "response"))
gains$sd <- grow("champion vs eta_G (total seq effect)", "swing_dist",
                 bootstrap_ll_diff(teD$y, pD, plogis(teD$eta), teD$game_pk))
TL$sd <- trow(fitD, "swing_dist", "champion")
rm(tr); invisible(gc())

# THE consistency test: dist-consistent stack vs time-consistent stack,
# end to end (baseline + bpt + sequence coordinates all at the same decision
# point), on common 2024 pitches
h <- merge(cbind(teT[, c(KEY, "y"), with = FALSE], pT = pT),
           cbind(teD[, KEY, with = FALSE], pD = pD), by = KEY)
cat("\nhead-to-head rows (2024, both stacks):", nrow(h), "of", nrow(teT), "/", nrow(teD), "\n")
bH <- bootstrap_ll_diff(h$y, h$pD, h$pT, h$game_pk)
gains$h2h <- grow("DIST stack vs TIME stack (neg = 28.75 ft consistent stack wins)",
                  "swing", bH)
cat(sprintf("dist vs time, end to end: %.7f [%.7f, %.7f]\n", bH[[1]], bH[[2]], bH[[3]]))
rm(teT, teD, h, fitD); invisible(gc())

# whiff champion
tr <- tw[split != "test"]; teW <- tw[split == "test"]
fitW <- fit_cached("whiff", f_champ_w, tr)
pW <- as.numeric(predict(fitW, teW, type = "response"))
gains$w <- grow("champion vs eta_G (total seq effect)", "whiff",
                bootstrap_ll_diff(teW$y, pW, plogis(teW$eta), teW$game_pk))
if (!SMOKE && file.exists("models/distbase/seq_whiff_M1.rds")) {
  pC <- try(as.numeric(predict(readRDS("models/distbase/seq_whiff_M1.rds"), teW,
                               type = "response")), silent = TRUE)
  if (!inherits(pC, "try-error"))
    gains$wc <- grow("champion vs 08o M1 (adds dd + fresh table)", "whiff",
                     bootstrap_ll_diff(teW$y, pW, pC, teW$game_pk))
}
TL$w <- trow(fitW, "whiff", "champion")

## ---- Part 5: outputs ----------------------------------------------------------

G <- rbindlist(gains); TM <- rbindlist(TL)
fwrite(G, paste0("output/tables/champion_gains", sfx, ".csv"))
fwrite(TM, paste0("output/tables/champion_terms", sfx, ".csv"))
cat("\n==== champion gains (2024) ====\n"); print(G)
cat("\n==== edf sanity (maxed smooths suggest overfit) ====\n")
print(TM[edf >= 30][order(-edf)])
cat("Done.\n")