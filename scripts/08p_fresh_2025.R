# 08p_fresh_2025.R
# Pre-registered fresh scoring (2026-12-19): the 2024 holdout has been reused
# across the 08x cycle (audit note 6), so the champion stacks are scored ONCE
# on 2025, which no model or spec choice has ever touched.
#
# Chain, frozen at training (no refit on 2025, no clamp recomputation):
#   swing TIME stack: F (tau = 0.25 s, models/swing_v3_F_*) -> bpt coefs
#     (models/bpt/swing_coefs.rds) -> champion fit_swing_time on a 2025 table
#     built at tau = 0.25 with training clamp bounds.
#   swing DIST stack: F (28.75 ft, models/distbase/swing_F_*) -> bpt layer
#     (refit here once from the cached 2023 etas, coefs saved) -> champion
#     fit_swing_dist on a 2025 table at row-wise tau(28.75 ft).
#   whiff: F (new y, tau = 0.15, models/distbase/whiff_F_*) -> bpt layer
#     (refit here once, coefs saved) -> champion fit_whiff.
# Unseen 2025 players/levels: RE -> 0 (predict_with_unseen / coef merge miss).
# Clamp bounds for 2025 features = min/max of the clamped TRAIN rows of the
# cached champion tables (recovers the training bound exactly).
#
# Verdicts reported: (a) champion sequence effect per stage on fresh 2025,
# (b) DIST vs TIME head-to-head on common 2025 pitches (the 08j decision's
# fresh confirmation). Output: output/tables/fresh2025_gains.csv.
# Runtime: ~1.2h bpt refits + ~2h F predictions + ~40min tables + ~30min
# champion predictions. SMOKE=1: 300 games of 2025, smoke bpt refits.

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

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
D_FT  <- 28.75
TAU_W <- 0.15
KEY   <- SEQ_KEY
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau

VEC4 <- c("nn_dxp_swung", "nn_dzp_swung", "nn_dxd_swung", "nn_dzd_swung")
SW6  <- c("has_nn_swung", "nn_tun_swung", "nn_sep_swung",
          "has_pnn_swung", "pnn_tun_swung", "pnn_sep_swung")
split_cols <- function(cols, s2) sub("swung", paste0("swung", s2), cols)

## ---- Part 0: bpt coefficient extraction (refit once from cached 2023 etas) ---

bpt_refit <- function(stage, base_file, out_file) {
  if (file.exists(out_file)) { cat("Part 0", stage, ": cached\n"); return(invisible()) }
  cat("\n==== Part 0: bpt coefs,", stage, "====\n")
  d <- readRDS("data/processed/pitches.rds")
  m <- prepare_swing_data(d, stage = stage)
  rm(d); invisible(gc())
  base <- readRDS(base_file)
  t <- merge(base, m[, c(KEY, "batter", "pitch_type"), with = FALSE], by = KEY)
  stopifnot(nrow(t) == nrow(base))
  rm(m, base); invisible(gc())
  setnames(t, "eta_B", "eta")
  if (SMOKE) { set.seed(1); t <- t[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))] }
  t[, batter_f := factor(batter)]
  t[, batter_pt := factor(paste(batter, pitch_type, sep = "_"))]
  t[, pitch_type := factor(pitch_type)]
  tr <- droplevels(t[split != "test"])
  cat("fitting batter_pt RE on", nrow(tr), "rows\n")
  fit <- bam(y ~ pitch_type + s(batter_f, bs = "re") + s(batter_pt, bs = "re") + offset(eta),
             family = binomial, data = tr, discrete = TRUE, nthreads = 2)
  cf <- coef(fit)
  saveRDS(list(intercept  = cf["(Intercept)"],
               pitch_type = cf[grep("^pitch_type", names(cf))],
               batter_f   = data.table(batter = levels(tr$batter_f),
                                       b = unname(cf[grep("s(batter_f)", names(cf), fixed = TRUE)])),
               batter_pt  = data.table(batter_pt = levels(tr$batter_pt),
                                       b = unname(cf[grep("s(batter_pt)", names(cf), fixed = TRUE)]))),
          out_file)
  rm(t, tr, fit); invisible(gc())
}

bpt_refit("swing", paste0("data/processed/swing_baseline_dist_eta", sfx, ".rds"),
          paste0("models/champion/bpt_coefs_swing_dist", sfx, ".rds"))
bpt_refit("whiff", paste0("data/processed/whiff_baseline_refit_eta", sfx, ".rds"),
          paste0("models/champion/bpt_coefs_whiff", sfx, ".rds"))

apply_bpt <- function(m, coef_file) {
  co <- readRDS(coef_file)
  off <- rep(as.numeric(co$intercept), nrow(m))
  nm  <- paste0("pitch_type", as.character(m$pitch_type))
  hit <- nm %in% names(co$pitch_type)
  off[hit] <- off[hit] + as.numeric(co$pitch_type[nm[hit]])
  bmap <- setNames(co$batter_f$b, co$batter_f$batter)
  bk   <- as.character(m$batter); hit <- bk %in% names(bmap)
  off[hit] <- off[hit] + as.numeric(bmap[bk[hit]])
  pmap <- setNames(co$batter_pt$b, co$batter_pt$batter_pt)
  pk   <- paste(m$batter, m$pitch_type, sep = "_"); hit <- pk %in% names(pmap)
  off[hit] <- off[hit] + as.numeric(pmap[pk[hit]])
  cat("  bpt offset: matched batter_pt on", round(100 * mean(hit), 1), "% of rows\n")
  off
}

## ---- Part 1: 2025 baseline etas (frozen 2023 fits, unseen RE -> 0) ----------

# Reproduce the 2023 training features (for factor levels and clamp bounds),
# and prepare 2025 the same way with the 2023 train bounds applied.
BASE_CLAMP <- c("plate_x", "plate_z_norm", "plate_x_arm", "pfx_x_arm", "pfx_z",
                "release_speed", "proj_x", "proj_z_norm", "proj_x_arm",
                "late_x_arm", "late_z")

prep23 <- function(stage, tau_mode) {
  d <- readRDS("data/processed/pitches.rds")
  m <- prepare_swing_features(d, stage = stage)
  rm(d); invisible(gc())
  if (tau_mode == "dist") {
    m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
    tau_v <- pmax(m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m$vy0, m$ay), 0)
  } else tau_v <- if (stage == "whiff") TAU_W else tau_seq
  set_projection(m, tau_v)
  m
}

prep25 <- function(d25, stage, tau_mode, m23) {
  m <- prepare_swing_data(d25, stage = stage, ref_year = 2025)
  m[, plate_x_raw := plate_x]
  m[, plate_x_arm := arm(plate_x, p_throws)]
  m[, pitcher_pt  := factor(paste(pitcher, pitch_type, sep = "_"))]
  m[, hand_group  := paste0(stand, "_", p_throws)]
  m <- m[!is.na(t_plate) & !is.na(vy0) & !is.na(ay)]
  if (tau_mode == "dist") {
    tau_v <- pmax(m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, m$vy0, m$ay), 0)
  } else tau_v <- if (stage == "whiff") TAU_W else tau_seq
  add_projected_location(m, tau_v)
  m[, late_x := plate_x_raw - proj_x]
  m[, `:=`(late_x_arm = arm(late_x, p_throws), proj_x_arm = arm(proj_x, p_throws))]
  tr23 <- m23[game_year == 2023]
  for (v in BASE_CLAMP) {
    b <- range(tr23[[v]], na.rm = TRUE)
    set(m, j = v, value = pmin(pmax(m[[v]], b[1]), b[2]))
  }
  m
}

predict_F_2025 <- function(m23, m25, prefix) {
  eta <- rep(NA_real_, nrow(m25))
  for (g in sort(unique(m25$hand_group))) {
    fit <- readRDS(paste0(prefix, "_", g, ".rds"))
    tr  <- droplevels(m23[game_year == 2023 & hand_group == g])
    pr  <- m25[hand_group == g]
    cat("  group", g, ":", nrow(pr), "rows\n")
    eta[m25$hand_group == g] <- predict_with_unseen(fit, tr, pr, RE3, type = "link")
    rm(fit, tr, pr); invisible(gc())
  }
  stopifnot(!anyNA(eta))
  eta
}

ETA25 <- c(swing_time = paste0("models/champion/eta25_swing_time", sfx, ".rds"),
           swing_dist = paste0("models/champion/eta25_swing_dist", sfx, ".rds"),
           whiff      = paste0("models/champion/eta25_whiff", sfx, ".rds"))
SPEC25 <- list(
  swing_time = list(stage = "swing", tau_mode = "time",
                    prefix = "models/swing_v3_F",
                    coefs = "models/bpt/swing_coefs.rds"),
  swing_dist = list(stage = "swing", tau_mode = "dist",
                    prefix = "models/distbase/swing_F",
                    coefs = paste0("models/champion/bpt_coefs_swing_dist", sfx, ".rds")),
  whiff      = list(stage = "whiff", tau_mode = "time",
                    prefix = "models/distbase/whiff_F",
                    coefs = paste0("models/champion/bpt_coefs_whiff", sfx, ".rds")))

d25_full <- load_season(2025)
if (SMOKE) { set.seed(1); d25_full <- d25_full[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))] }

for (nm in names(SPEC25)) {
  if (file.exists(ETA25[[nm]])) { cat("Part 1", nm, ": cached\n"); next }
  sp <- SPEC25[[nm]]
  cat("\n==== Part 1: 2025 etas,", nm, "====\n")
  m23 <- prep23(sp$stage, sp$tau_mode)
  m25 <- prep25(copy(d25_full), sp$stage, sp$tau_mode, m23)
  eta_F <- predict_F_2025(m23, m25, sp$prefix)
  rm(m23); invisible(gc())
  eta_G <- eta_F + apply_bpt(m25, sp$coefs)
  out <- m25[, c(KEY, "y"), with = FALSE]
  out[, `:=`(eta_B = eta_F, eta_G = eta_G)]
  cat(nm, ": 2025 rows", nrow(out), "| y rate", round(mean(out$y), 4),
      "| log loss G", round(log_loss(out$y, plogis(out$eta_G)), 5), "\n")
  saveRDS(out, ETA25[[nm]])
  rm(m25, out); invisible(gc())
}

## ---- Part 2: 2025 sequence tables (training clamp bounds) -------------------

frz_hi <- function(t, tab_tr, col, has) {
  b <- max(tab_tr[get(has) == 1, get(col)])
  set(t, j = col, value = pmin(t[[col]], b)); invisible(t)
}
frz_both <- function(t, tab_tr, col, has) {
  b <- range(tab_tr[get(has) == 1, get(col)])
  set(t, j = col, value = pmin(pmax(t[[col]], b[1]), b[2])); invisible(t)
}

build25 <- function(d, tau_vec, spine, zc) {
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)
  d[, surprisal := compute_surprisal(d, alpha = c(a1 = 20, a2 = 20, a3 = 20), cap = 8)]
  add_prev_relation(d, tau_vec)
  add_prev_outcome(d)
  if (zc) {
    d[, iz := abs(plate_x) <= 0.83 & plate_z_norm >= 0 & plate_z_norm <= 1 &
              !is.na(plate_x) & !is.na(plate_z_norm)]
    run_mem <- function() {
      old <- grep("^(nn|pnn)_(tun|sep|back|dc|dxp|dzp|dxd|dzd)_|^has_(nn|pnn)_",
                  names(d), value = TRUE)
      old <- old[!grepl("_sv$|swungz|swungc", old)]
      if (length(old)) d[, (old) := NULL]
      add_nearest_memory(d, tau_vec); add_prev_pa_memory(d, tau_vec)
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
    extra <- c(mem_cols("nn"), mem_cols("pnn"), "times_faced",
               split_cols(SW6, "z"), split_cols(SW6, "c"),
               split_cols(VEC4, "z"), split_cols(VEC4, "c"),
               "stand", "p_throws", "plate_x", "plate_z", "sz_bot", "sz_top")
  } else {
    add_nearest_memory(d, tau_vec); add_prev_pa_memory(d, tau_vec)
    extra <- c(mem_cols("nn"), mem_cols("pnn"), "times_faced", VEC4)
  }
  feat_spine <- c("strikes", "surprisal", "has_prev", "same_type", "dvelo",
                  "tunnel_in", "platesep_in", "prev_out", paste0("prev_", PREV_OUTS))
  feat <- d[, c(KEY, feat_spine, extra), with = FALSE]
  rm(d); invisible(gc())
  t <- merge(spine, feat, by = KEY)
  stopifnot(nrow(t) == nrow(spine))
  t[, two_strikes := factor(fifelse(strikes == 2, "two", "lt2"), levels = c("lt2", "two"))]
  t[, eta := eta_G]
  if (zc) t[, hand_group := paste(stand, p_throws, sep = "_")]
  stopifnot(!anyNA(t[, c(mem_cols("nn"), mem_cols("pnn"), "times_faced"), with = FALSE]))
  t
}

# frozen clamps + derived columns, in the exact order of the 08j build
finish_swing <- function(t, tab_file) {
  tab_tr <- readRDS(tab_file)[split != "test"]
  frz_hi(t, tab_tr, "tunnel_in", "has_prev"); frz_hi(t, tab_tr, "platesep_in", "has_prev")
  for (pre in c("nn", "pnn")) for (o in OUT3) for (v in c("tun", "sep"))
    frz_hi(t, tab_tr, paste0(pre, "_", v, "_", o), paste0("has_", pre, "_", o))
  for (s2 in c("z", "c")) for (pre in c("nn", "pnn")) for (v in c("tun", "sep"))
    frz_hi(t, tab_tr, paste0(pre, "_", v, "_swung", s2), paste0("has_", pre, "_swung", s2))
  for (cl in c(split_cols(VEC4, "z"), split_cols(VEC4, "c")))
    frz_both(t, tab_tr, cl, sub("^nn_(dxp|dzp|dxd|dzd)_", "has_nn_", cl))
  for (o in c("swungz", "swungc")) {
    t[, (paste0("nn_ddx_", o)) := get(paste0("nn_dxp_", o)) - get(paste0("nn_dxd_", o))]
    t[, (paste0("nn_ddz_", o)) := get(paste0("nn_dzp_", o)) - get(paste0("nn_dzd_", o))]
    for (ax in c("x", "z"))
      frz_both(t, tab_tr, paste0("nn_dd", ax, "_", o), paste0("has_nn_", o))
  }
  t[, sh := as.numeric(substr(hand_group, 1, 1) == substr(hand_group, 3, 3))]
  for (o in c("swungz", "swungc")) {
    h <- paste0("has_nn_", o)
    t[, (paste0(h, "_sh")) := get(h) * sh]
    t[, (paste0(h, "_oh")) := get(h) * (1 - sh)]
  }
  t[, x_in := 12 * plate_x * fifelse(stand == "L", 1, -1)]
  t[, nn_mxi_swungc := fifelse(has_nn_swungc == 1, x_in - nn_dxp_swungc, 0)]
  t[, nn_mzn_swungc := fifelse(has_nn_swungc == 1,
       (plate_z - nn_dzp_swungc / 12 - sz_bot) / (sz_top - sz_bot), 0)]
  for (cl in c("nn_mxi_swungc", "nn_mzn_swungc")) frz_both(t, tab_tr, cl, "has_nn_swungc")
  rm(tab_tr); invisible(gc())
  t
}
finish_whiff <- function(t, tab_file) {
  tab_tr <- readRDS(tab_file)[split != "test"]
  frz_hi(t, tab_tr, "tunnel_in", "has_prev"); frz_hi(t, tab_tr, "platesep_in", "has_prev")
  for (pre in c("nn", "pnn")) for (o in OUT3) for (v in c("tun", "sep"))
    frz_hi(t, tab_tr, paste0(pre, "_", v, "_", o), paste0("has_", pre, "_", o))
  for (cl in VEC4) frz_both(t, tab_tr, cl, "has_nn_swung")
  t[, nn_ddx_swung := nn_dxp_swung - nn_dxd_swung]
  t[, nn_ddz_swung := nn_dzp_swung - nn_dzd_swung]
  for (ax in c("x", "z")) frz_both(t, tab_tr, paste0("nn_dd", ax, "_swung"), "has_nn_swung")
  rm(tab_tr); invisible(gc())
  t
}

TAB25 <- c(swing_time = paste0("models/champion/tab25_swing_time", sfx, ".rds"),
           swing_dist = paste0("models/champion/tab25_swing_dist", sfx, ".rds"),
           whiff      = paste0("models/champion/tab25_whiff", sfx, ".rds"))

if (!file.exists(TAB25[["swing_time"]])) {
  cat("\n==== Part 2: 2025 table, swing TIME stack ====\n")
  sp <- readRDS(ETA25[["swing_time"]])
  t <- build25(copy(d25_full), tau_seq, sp, zc = TRUE)
  t <- finish_swing(t, "models/champion/tab_swing_time.rds")
  saveRDS(t, TAB25[["swing_time"]]); rm(t, sp); invisible(gc())
}
if (!file.exists(TAB25[["swing_dist"]])) {
  cat("\n==== Part 2: 2025 table, swing DIST stack ====\n")
  sp <- readRDS(ETA25[["swing_dist"]])
  d <- copy(d25_full)
  setorder(d, game_pk, at_bat_number, pitch_number)
  d[, tau_row := pmax(t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, vy0, ay), 0)]
  d[is.na(tau_row), tau_row := tau_seq]
  t <- build25(d, d$tau_row, sp, zc = TRUE)
  t <- finish_swing(t, "models/champion/tab_swing_dist.rds")
  saveRDS(t, TAB25[["swing_dist"]]); rm(t, sp, d); invisible(gc())
}
if (!file.exists(TAB25[["whiff"]])) {
  cat("\n==== Part 2: 2025 table, whiff ====\n")
  sp <- readRDS(ETA25[["whiff"]])
  t <- build25(copy(d25_full), tau_seq, sp, zc = FALSE)
  t <- finish_whiff(t, "models/champion/tab_whiff.rds")
  saveRDS(t, TAB25[["whiff"]]); rm(t, sp); invisible(gc())
}
rm(d25_full); invisible(gc())

## ---- Part 3: fresh 2025 scoring ---------------------------------------------

FITS <- c(swing_time = "models/champion/fit_swing_time.rds",
          swing_dist = "models/champion/fit_swing_dist.rds",
          whiff      = "models/champion/fit_whiff.rds")

gains <- list(); preds <- list()
for (nm in names(FITS)) {
  cat("\n==== Part 3: scoring", nm, "====\n")
  t <- readRDS(TAB25[[nm]])
  fit <- readRDS(FITS[[nm]])
  miss <- setdiff(setdiff(all.vars(formula(fit)), "y"), names(t))
  if (length(miss)) stop(nm, ": table lacks ", paste(miss, collapse = ", "))
  p <- as.numeric(predict(fit, t, type = "response"))
  rm(fit); invisible(gc())
  llB <- log_loss(t$y, plogis(t$eta)); llC <- log_loss(t$y, p)
  cat(sprintf("%s 2025: baseline G %.5f | champion %.5f\n", nm, llB, llC))
  b <- bootstrap_ll_diff(t$y, p, plogis(t$eta), t$game_pk)
  cat(sprintf("%s: champion vs eta_G on 2025: %.6f [%.6f, %.6f]\n", nm, b[[1]], b[[2]], b[[3]]))
  gains[[nm]] <- data.table(stage = nm, what = "champion vs eta_G (fresh 2025)",
                            diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]],
                            ll_base = llB, ll_champ = llC)
  preds[[nm]] <- cbind(t[, c(KEY, "y"), with = FALSE], p = p)
  rm(t, p); invisible(gc())
}

h <- merge(preds$swing_time, preds$swing_dist[, c(KEY, "p"), with = FALSE],
           by = KEY, suffixes = c("T", "D"))
cat("\nhead-to-head rows (2025, both stacks):", nrow(h), "\n")
bH <- bootstrap_ll_diff(h$y, h$pD, h$pT, h$game_pk)
cat(sprintf("FRESH 2025, DIST vs TIME end to end (neg = 28.75 ft wins): %.7f [%.7f, %.7f]\n",
            bH[[1]], bH[[2]], bH[[3]]))
gains$h2h <- data.table(stage = "swing",
                        what = "DIST stack vs TIME stack (fresh 2025, neg = 28.75 ft wins)",
                        diff = bH[[1]], ci_low = bH[[2]], ci_high = bH[[3]],
                        ll_base = NA_real_, ll_champ = NA_real_)

G <- rbindlist(gains)
fwrite(G, paste0("output/tables/fresh2025_gains", sfx, ".csv"))
cat("\n==== fresh 2025 gains ====\n"); print(G)
cat("Done.\n")
