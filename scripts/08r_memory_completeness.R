# 08r_memory_completeness.R
# Memory-completeness pass (user 2026-12-19 "다 해"): three positional layers
# that the champion spec still lacks, each tested ON TOP of the champion
# (28.75 ft distance stack), fit on 2023 train, scored once on 2024 vs the
# cached champion fit with the game bootstrap:
#   (A) nn ball/cstr VECTOR surfaces (plate / decision / unexpected-break dd)
#       - vectors exist only for swung memories so far; taken-pitch memories
#         enter as distances only
#   (B) swungz memory-LOCATION layer (main te + 6 ti), extending T3c beyond
#       chase - translation invariance is still assumed for swungz/ball/cstr
#   (C) pnn VECTOR surfaces (swing: swungz/swungc split, pooled platoon;
#       whiff: pooled swung) - cross-PA memory enters as distances only
# Then one combined fit per stage with every winner (bootstrap CI excl. 0).
#
# Components are rebuilt from pitches.rds at the row-wise tau (28.75 ft plane,
# exactly the 08j part-2b pass structure) and merged onto the champion tables.
# Prerequisite R change: add_prev_pa_memory now emits pnn_dxp/dzp/dxd/dzd_<o>.
# Whiff memory coords stay at tau = 0.25 (no decision point there, 08k).
#
# Runtime: ~25 min components + 3-4 whiff fits (~20 min) + 3-4 swing fits
# (~40 min) ~= 4-5 h. Caches models/memfull/. Output memfull_{gains,terms}.csv.
# SMOKE=1: 300 games.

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
dir.create("models/memfull", showWarnings = FALSE, recursive = TRUE)

WHIFF_BPT <- "data/processed/whiff_baseline_dist_bpt_eta.rds"

VEC4   <- c("nn_dxp_swung", "nn_dzp_swung", "nn_dxd_swung", "nn_dzd_swung")
VEC_BC <- as.vector(outer(c("nn_dxp_", "nn_dzp_", "nn_dxd_", "nn_dzd_"),
                          c("ball", "cstr"), paste0))
PNNV   <- c("pnn_dxp_swung", "pnn_dzp_swung", "pnn_dxd_swung", "pnn_dzd_swung")
split_cols <- function(cols, s2) sub("swung", paste0("swung", s2), cols)

## ---- 08j helpers (copied conventions) ---------------------------------------

clamp_vectors <- function(t, cols) {
  for (cl in cols) {
    h <- sub("^(nn|pnn)_(dxp|dzp|dxd|dzd)_", "has_\\1_", cl)
    b <- quantile(t[split != "test" & get(h) == 1, get(cl)], c(0.005, 0.995))
    set(t, j = cl, value = pmin(pmax(t[[cl]], b[1]), b[2]))
  }
}
add_dd_pre <- function(t, pre, classes) {
  for (o in classes) {
    t[, (paste0(pre, "_ddx_", o)) := get(paste0(pre, "_dxp_", o)) - get(paste0(pre, "_dxd_", o))]
    t[, (paste0(pre, "_ddz_", o)) := get(paste0(pre, "_dzp_", o)) - get(paste0(pre, "_dzd_", o))]
    for (ax in c("x", "z")) {
      cl <- paste0(pre, "_dd", ax, "_", o)
      b <- quantile(t[split != "test" & get(paste0("has_", pre, "_", o)) == 1, get(cl)], c(0.005, 0.995))
      set(t, j = cl, value = pmin(pmax(t[[cl]], b[1]), b[2]))
    }
  }
}
# memory-ball location in the vector frame, reconstructed current - delta
# (same convention as 08j add_t3c_coords; delta already clamped, as there)
add_loc_coords <- function(t, o) {
  if (!"x_in" %in% names(t)) t[, x_in := 12 * plate_x * fifelse(stand == "L", 1, -1)]
  h <- paste0("has_nn_", o)
  mx <- paste0("nn_mxi_", o); mz <- paste0("nn_mzn_", o)
  t[, (mx) := fifelse(get(h) == 1, x_in - get(paste0("nn_dxp_", o)), 0)]
  t[, (mz) := fifelse(get(h) == 1,
       (plate_z - get(paste0("nn_dzp_", o)) / 12 - sz_bot) / (sz_top - sz_bot), 0)]
  for (cl in c(mx, mz)) {
    b <- quantile(t[split != "test" & get(h) == 1, get(cl)], c(0.005, 0.995))
    set(t, j = cl, value = pmin(pmax(t[[cl]], b[1]), b[2]))
  }
}

vec3_terms <- function(pre, o, k = 6) c(
  sprintf("te(%s_dxp_%s, %s_dzp_%s, by = has_%s_%s, k = c(%d, %d))", pre, o, pre, o, pre, o, k, k),
  sprintf("te(%s_dxd_%s, %s_dzd_%s, by = has_%s_%s, k = c(%d, %d))", pre, o, pre, o, pre, o, k, k),
  sprintf("te(%s_ddx_%s, %s_ddz_%s, by = has_%s_%s, k = c(%d, %d))", pre, o, pre, o, pre, o, k, k))
loc_terms <- function(o) c(
  sprintf("te(nn_mxi_%s, nn_mzn_%s, by = has_nn_%s, k = c(5, 5))", o, o, o),
  sprintf("ti(nn_mzn_%s, nn_dzp_%s, by = has_nn_%s, k = c(5, 5))", o, o, o),
  sprintf("ti(nn_mzn_%s, nn_dzd_%s, by = has_nn_%s, k = c(5, 5))", o, o, o),
  sprintf("ti(nn_mzn_%s, nn_ddz_%s, by = has_nn_%s, k = c(5, 5))", o, o, o),
  sprintf("ti(nn_mxi_%s, nn_dxp_%s, by = has_nn_%s, k = c(5, 5))", o, o, o),
  sprintf("ti(nn_mxi_%s, nn_dxd_%s, by = has_nn_%s, k = c(5, 5))", o, o, o),
  sprintf("ti(nn_mxi_%s, nn_ddx_%s, by = has_nn_%s, k = c(5, 5))", o, o, o))

## ---- Part 1: swing components at row-wise tau, merged onto champion table ---

TAB_S <- paste0("models/memfull/tab_swing", sfx, ".rds")
if (file.exists(TAB_S)) { ts <- readRDS(TAB_S) } else {
  cat("\n==== Part 1: swing components (row-wise tau) ====\n")
  ts <- readRDS("models/champion/tab_swing_dist.rds")
  stopifnot(all(c("sz_bot", "sz_top", "stand", "plate_x", "plate_z") %in% names(ts)))
  d <- readRDS("data/processed/pitches.rds")
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)
  if (SMOKE) {
    set.seed(1); gs <- sample(unique(ts$game_pk), min(300, length(unique(ts$game_pk))))
    ts <- ts[game_pk %in% gs]; d <- d[game_pk %in% gs]
  }
  d[, tau_row := pmax(t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, vy0, ay), 0)]
  d[is.na(tau_row), tau_row := tau_seq]
  add_prev_relation(d, d$tau_row)   # caches x_dec/z_dec on the 28.75 ft plane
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
  run_mem()                                          # standard pass
  stash(VEC_BC, paste0(VEC_BC, "_sv"))               #   -> nn ball/cstr vectors
  d[, `:=`(is_whiff_sv = is_whiff, is_foul_sv = is_foul)]
  d[, `:=`(is_whiff = is_whiff_sv & iz, is_foul = is_foul_sv & iz)]
  run_mem()                                          # swungz pass
  stash(PNNV, split_cols(PNNV, "z"))
  d[, `:=`(is_whiff = is_whiff_sv & !iz, is_foul = is_foul_sv & !iz)]
  run_mem()                                          # swungc pass
  stash(PNNV, split_cols(PNNV, "c"))
  d[, `:=`(is_whiff = is_whiff_sv, is_foul = is_foul_sv)]
  newc <- c(paste0(VEC_BC, "_sv"), split_cols(PNNV, "z"), split_cols(PNNV, "c"))
  feat <- d[, c(KEY, newc), with = FALSE]
  setnames(feat, paste0(VEC_BC, "_sv"), VEC_BC)
  rm(d); invisible(gc())
  ts[feat, on = KEY, (sub("_sv$", "", newc)) := mget(paste0("i.", sub("_sv$", "", newc)))]
  rm(feat); invisible(gc())
  newc <- sub("_sv$", "", newc)
  stopifnot(!anyNA(ts[, ..newc]))
  clamp_vectors(ts, newc)
  add_dd_pre(ts, "nn", c("ball", "cstr"))
  add_dd_pre(ts, "pnn", c("swungz", "swungc"))
  add_loc_coords(ts, "swungz")
  saveRDS(ts, TAB_S)
}
cat("swing table:", nrow(ts), "rows\n")

## ---- Part 2: whiff table rebuilt with the new components --------------------

TAB_W <- paste0("models/memfull/tab_whiff", sfx, ".rds")
if (file.exists(TAB_W)) { tw <- readRDS(TAB_W) } else {
  cat("\n==== Part 2: whiff table (tau = 0.25, extended columns) ====\n")
  tw <- build_full_sequence_table(tau_seq, WHIFF_BPT,
          extra_cols = c(VEC4, VEC_BC, PNNV,
                         "plate_x", "plate_z", "sz_bot", "sz_top", "stand"),
          eta_col = "eta_G", y_col = "is_whiff")
  if (SMOKE) { set.seed(1); tw <- tw[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))] }
  clamp_seq_distances(tw)
  clamp_vectors(tw, c(VEC4, VEC_BC, PNNV))
  add_dd_pre(tw, "nn", c("swung", "ball", "cstr"))
  add_dd_pre(tw, "pnn", "swung")
  add_loc_coords(tw, "swung")
  saveRDS(tw, TAB_W)
}
cat("whiff table:", nrow(tw), "rows | y rate", round(mean(tw$y), 4), "\n")

## ---- Part 3: champion base formulas (exactly 08j) ----------------------------

SW6  <- c("has_nn_swung", "nn_tun_swung", "nn_sep_swung",
          "has_pnn_swung", "pnn_tun_swung", "pnn_sep_swung")
swung_split_terms <- function(pre) paste0(
  "te(", pre, "_tun_swung", c("z", "c"), ", ", pre, "_sep_swung", c("z", "c"),
  ", by = has_", pre, "_swung", c("z", "c"), ", k = c(6, 6))", collapse = " + ")
vec_terms_by <- function(o, by) c(
  sprintf("te(nn_dxp_%s, nn_dzp_%s, by = %s, k = c(6, 6))", o, o, by),
  sprintf("te(nn_dxd_%s, nn_dzd_%s, by = %s, k = c(6, 6))", o, o, by))
dd_term <- function(o, by = paste0("has_nn_", o))
  sprintf("te(nn_ddx_%s, nn_ddz_%s, by = %s, k = c(6, 6))", o, o, by)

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
t3c_add <- loc_terms("swungc")
f_champ_s <- update(f_swing0,
  as.formula(paste("~ . +", paste(c(platoon_add, t3c_add), collapse = " + "))))
f_champ_w <- update(seq_formula(),
  as.formula(paste("~ . +", paste(c(vec_terms_by("swung", "has_nn_swung"),
                                    dd_term("swung")), collapse = " + "))))

VARIANTS <- list(
  swing = list(
    A_taken_vectors = vec3_terms("nn", c("ball", "cstr"))[c(1:3, 4:6)] |>
      (\(x) unlist(lapply(c("ball", "cstr"), function(o) vec3_terms("nn", o))))(),
    B_swungz_location = loc_terms("swungz"),
    C_pnn_vectors = unlist(lapply(c("swungz", "swungc"), function(o) vec3_terms("pnn", o)))),
  whiff = list(
    A_taken_vectors = unlist(lapply(c("ball", "cstr"), function(o) vec3_terms("nn", o))),
    B_swung_location = loc_terms("swung"),
    C_pnn_vectors = vec3_terms("pnn", "swung")))

## ---- Part 4: fits and scoring ------------------------------------------------

fit_cached <- function(name, f, tr) {
  cache <- paste0("models/memfull/fit_", name, sfx, ".rds")
  if (file.exists(cache)) return(readRDS(cache))
  cat("fitting", name, "on", nrow(tr), "rows\n")
  fit <- fit_offset(f, tr); saveRDS(fit, cache); fit
}
gains <- list(); TL <- list()

run_stage <- function(stage, tab, f_base, champ_fit_file) {
  tr <- tab[split != "test"]; te <- tab[split == "test"]
  champ <- readRDS(champ_fit_file)
  p0 <- as.numeric(predict(champ, te, type = "response"))
  b0 <- bootstrap_ll_diff(te$y, p0, plogis(te$eta), te$game_pk)
  cat(sprintf("[%s] champion vs eta_G (context): %.6f [%.6f, %.6f]\n",
              stage, b0[[1]], b0[[2]], b0[[3]]))
  rm(champ); invisible(gc())
  vs <- VARIANTS[[stage]]
  winners <- character(0)
  for (nm in names(vs)) {
    f1 <- update(f_base, as.formula(paste("~ . +", paste(vs[[nm]], collapse = " + "))))
    fit <- fit_cached(paste0(stage, "_", nm), f1, tr)
    p1 <- as.numeric(predict(fit, te, type = "response"))
    b <- bootstrap_ll_diff(te$y, p1, p0, te$game_pk)
    cat(sprintf("[%s] %s vs champion (neg = helps): %.7f [%.7f, %.7f]\n",
                stage, nm, b[[1]], b[[2]], b[[3]]))
    gains[[paste(stage, nm)]] <<- data.table(stage = stage, what = nm,
      diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]])
    s <- summary(fit)$s.table
    new_rows <- grepl("mxi|mzn|ball|cstr|pnn_dx|pnn_dz|pnn_dd", rownames(s))
    TL[[paste(stage, nm)]] <<- data.table(stage = stage, model = nm,
      term = rownames(s)[new_rows], edf = round(s[new_rows, "edf"], 1),
      chi = round(s[new_rows, "Chi.sq"], 1))
    if (b[[3]] < 0) winners <- c(winners, nm)
    rm(fit, p1); invisible(gc())
  }
  if (length(winners) >= 2) {
    add <- unlist(vs[winners])
    f1 <- update(f_base, as.formula(paste("~ . +", paste(add, collapse = " + "))))
    fit <- fit_cached(paste0(stage, "_combined"), f1, tr)
    p1 <- as.numeric(predict(fit, te, type = "response"))
    b <- bootstrap_ll_diff(te$y, p1, p0, te$game_pk)
    cat(sprintf("[%s] combined(%s) vs champion: %.7f [%.7f, %.7f]\n",
                stage, paste(winners, collapse = "+"), b[[1]], b[[2]], b[[3]]))
    gains[[paste(stage, "combined")]] <<- data.table(stage = stage,
      what = paste0("combined:", paste(winners, collapse = "+")),
      diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]])
    bt <- bootstrap_ll_diff(te$y, p1, plogis(te$eta), te$game_pk)
    gains[[paste(stage, "total")]] <<- data.table(stage = stage,
      what = "combined vs eta_G (new total seq effect)",
      diff = bt[[1]], ci_low = bt[[2]], ci_high = bt[[3]])
    rm(fit, p1); invisible(gc())
  }
  invisible(NULL)
}

run_stage("whiff", tw, f_champ_w, "models/champion/fit_whiff.rds")
rm(tw); invisible(gc())
run_stage("swing", ts, f_champ_s, "models/champion/fit_swing_dist.rds")

## ---- Part 5: D = chase vectors split by out-zone quadrant x platoon ---------
# (user 2026-12-19: Savant-style out-zone quadrants, with platoon). Replaces the
# swungc modulation machinery (pooled-location platoon vectors + continuous T3c)
# with 8 fully separate cells (up/down x in/out x same/opp hand), 3 surfaces
# each. Head-to-head vs the champion's continuous version. swungz unchanged.
cat("\n==== Part 5: quadrant x platoon chase vectors (swing D) ====\n")
ts[, q4c := paste0(fifelse(nn_mzn_swungc > 0.5, "u", "d"),
                   fifelse(nn_mxi_swungc > 0, "i", "o"),
                   fifelse(sh == 1, "S", "O"))]
QC <- as.vector(outer(c("duS","duO"), "", paste0))  # placeholder, replaced below
QC <- c(t(outer(c("d","u"), paste0(c("i","o"), rep(c("S","O"), each=2)), paste0)))
QC <- unique(ts$q4c[ts$has_nn_swungc == 1])
for (cl in QC) ts[, (paste0("hq_", cl)) := has_nn_swungc * (q4c == cl)]
quad_terms <- unlist(lapply(QC, function(cl) c(
  sprintf("te(nn_dxp_swungc, nn_dzp_swungc, by = hq_%s, k = c(6, 6))", cl),
  sprintf("te(nn_dxd_swungc, nn_dzd_swungc, by = hq_%s, k = c(6, 6))", cl),
  sprintf("te(nn_ddx_swungc, nn_ddz_swungc, by = hq_%s, k = c(6, 6))", cl))))
swungz_add <- c(vec_terms_by("swungz", "has_nn_swungz_sh"),
                vec_terms_by("swungz", "has_nn_swungz_oh"),
                dd_term("swungz", "has_nn_swungz_sh"),
                dd_term("swungz", "has_nn_swungz_oh"))
f_quad <- update(f_swing0,
  as.formula(paste("~ . +", paste(c(swungz_add, quad_terms), collapse = " + "))))
tr <- ts[split != "test"]; te <- ts[split == "test"]
champ <- readRDS("models/champion/fit_swing_dist.rds")
p0 <- as.numeric(predict(champ, te, type = "response"))
rm(champ); invisible(gc())
fitD <- fit_cached("swing_D_quad_platoon", f_quad, tr)
pD <- as.numeric(predict(fitD, te, type = "response"))
b <- bootstrap_ll_diff(te$y, pD, p0, te$game_pk)
cat(sprintf("[swing] D_quad_platoon vs champion (neg = quadrant split wins): %.7f [%.7f, %.7f]\n",
            b[[1]], b[[2]], b[[3]]))
gains[["swing D"]] <- data.table(stage = "swing", what = "D_quad_platoon_vs_champion",
  diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]])
bt <- bootstrap_ll_diff(te$y, pD, plogis(te$eta), te$game_pk)
gains[["swing D total"]] <- data.table(stage = "swing", what = "D_quad_platoon vs eta_G",
  diff = bt[[1]], ci_low = bt[[2]], ci_high = bt[[3]])
sD <- summary(fitD)$s.table
qr <- grepl("hq_", rownames(sD))
TL[["swing D"]] <- data.table(stage = "swing", model = "D_quad_platoon",
  term = rownames(sD)[qr], edf = round(sD[qr, "edf"], 1), chi = round(sD[qr, "Chi.sq"], 1))
rm(fitD, pD, tr, te, ts); invisible(gc())

G <- rbindlist(gains); Tt <- rbindlist(TL)
print(G)
fwrite(G, paste0("output/tables/memfull_gains", sfx, ".csv"))
fwrite(Tt, paste0("output/tables/memfull_terms", sfx, ".csv"))
cat("\nDone.\n")
