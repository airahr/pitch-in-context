# 08l: is memory similarity really only a MAGNITUDE, or does the 2-D direction
# of the difference matter? (user challenge 2026-12-18 evening)
# 06c/06f only ever tested the zone-center RADIAL direction (dcen/dproj) and
# rejected it for contact; the signed vector difference (inside/outside x
# up/down) between the current pitch and the remembered pitch was never
# tested. add_nearest_memory now also returns those components (dxp/dzp at
# the plate, dxd/dzd at the decision point; x mirrored so positive = inside).
# Design, both stages on eta_G, fit 2023 / scored once on 2024, game bootstrap:
#   whiff: M0 = standard full sequence model (OUT3), M1 = M0 + two vector
#          surfaces for the swung memory (plate + decision point).
#   swing: M0 = 08i's 4-class model (swungz/swungc), M1 = M0 + four vector
#          surfaces (swungz, swungc x plate, decision point).
# Hypothesis (whiff): the bat is thin vertically and long horizontally, so a
# remembered-swing difference straight down cannot equal one to the outside -
# expect a vertically asymmetric surface. If M1 adds nothing, the "contact
# ignores direction" conclusion is upgraded from radial-only to vector-tested.
# Caveat: whiff eta_G predates the foul_tip->whiff reclassification (same
# offset for M0 and M1, so the comparison stays fair; full whiff rebuild is
# the 08j cycle). Runtime: ~4-6h full. Cache: models/vecmem/.
# Output: output/tables/vector_memory_{gains,terms}.csv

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
BASE <- list(swing = "data/processed/swing_baseline_bpt_eta.rds",
             whiff = "data/processed/whiff_baseline_bpt_eta.rds")
dir.create("models/vecmem", showWarnings = FALSE, recursive = TRUE)

VEC4 <- c("nn_dxp_swung", "nn_dzp_swung", "nn_dxd_swung", "nn_dzd_swung")
SW6  <- c("has_nn_swung", "nn_tun_swung", "nn_sep_swung",
          "has_pnn_swung", "pnn_tun_swung", "pnn_sep_swung")
split_cols <- function(cols, s2) sub("swung", paste0("swung", s2), cols)

clamp_vectors <- function(t, cols) {
  for (cl in cols) {
    h <- sub("^(nn|pnn)_(dxp|dzp|dxd|dzd)_", "has_\\1_", cl)
    v <- t[split != "test" & get(h) == 1, get(cl)]
    b <- quantile(v, c(0.005, 0.995))
    set(t, j = cl, value = pmin(pmax(t[[cl]], b[1]), b[2]))
  }
}

vec_terms <- function(classes) {
  unlist(lapply(classes, function(o) c(
    sprintf("te(nn_dxp_%s, nn_dzp_%s, by = has_nn_%s, k = c(6, 6))", o, o, o),
    sprintf("te(nn_dxd_%s, nn_dzd_%s, by = has_nn_%s, k = c(6, 6))", o, o, o))))
}

# ---------------------------------------------------------------- whiff table
tabw_cache <- paste0("models/vecmem/tab_whiff", sfx, ".rds")
if (file.exists(tabw_cache)) {
  tw <- readRDS(tabw_cache)
} else {
  tw <- build_full_sequence_table(tau_seq, BASE$whiff, extra_cols = VEC4,
                                  eta_col = "eta_G")
  clamp_seq_distances(tw)
  clamp_vectors(tw, VEC4)
  saveRDS(tw, tabw_cache)
}

# ---------------------------------------------------------------- swing table
# three memory passes as in 08i (standard / in-zone swings / chases), each now
# also carrying the vector components of the nn swung memory
tabs_cache <- paste0("models/vecmem/tab_swing", sfx, ".rds")
if (file.exists(tabs_cache)) {
  ts <- readRDS(tabs_cache)
} else {
  d <- readRDS("data/processed/pitches.rds")
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)
  d[, iz := abs(plate_x) <= 0.83 & plate_z_norm >= 0 & plate_z_norm <= 1 &
            !is.na(plate_x) & !is.na(plate_z_norm)]

  run_mem <- function() {
    old <- grep("^(nn|pnn)_(tun|sep|back|dc|dxp|dzp|dxd|dzd)_|^has_(nn|pnn)_",
                names(d), value = TRUE)
    old <- old[!grepl("_sv$|swungz|swungc", old)]
    if (length(old)) d[, (old) := NULL]
    add_nearest_memory(d, tau_seq); add_prev_pa_memory(d, tau_seq)
  }
  stash <- function(cols, new) for (i in seq_along(cols)) d[, (new[i]) := get(cols[i])]

  run_mem()                                   # pass 1: standard (OUT3)
  stash(c(SW6, VEC4), paste0(c(SW6, VEC4), "_sv"))
  d[, `:=`(is_whiff_sv = is_whiff, is_foul_sv = is_foul)]

  d[, `:=`(is_whiff = is_whiff_sv & iz,       # pass 2: in-zone swings only
           is_foul  = is_foul_sv  & iz)]
  run_mem()
  stash(c(SW6, VEC4), split_cols(c(SW6, VEC4), "z"))

  d[, `:=`(is_whiff = is_whiff_sv & !iz,      # pass 3: chases only
           is_foul  = is_foul_sv  & !iz)]
  run_mem()
  stash(c(SW6, VEC4), split_cols(c(SW6, VEC4), "c"))

  d[, `:=`(is_whiff = is_whiff_sv, is_foul = is_foul_sv)]
  stash(paste0(c(SW6, VEC4), "_sv"), c(SW6, VEC4))

  extra <- c(mem_cols("nn"), mem_cols("pnn"), "times_faced",
             split_cols(SW6, "z"), split_cols(SW6, "c"),
             split_cols(VEC4, "z"), split_cols(VEC4, "c"))
  feat <- d[, c(SEQ_KEY, extra), with = FALSE]
  rm(d); invisible(gc())

  ts <- build_sequence_table(tau_seq, eta_col = "eta_G", base_file = BASE$swing)
  ts[feat, on = SEQ_KEY, (extra) := mget(paste0("i.", extra))]
  stopifnot(!anyNA(ts[, c(mem_cols("nn"), mem_cols("pnn")), with = FALSE]))
  clamp_seq_distances(ts)
  for (s2 in c("z", "c")) for (pre in c("nn", "pnn")) for (v in c("tun", "sep")) {
    cl <- paste0(pre, "_", v, "_swung", s2); h <- paste0("has_", pre, "_swung", s2)
    b <- quantile(ts[split != "test" & get(h) == 1, get(cl)], 0.995)
    set(ts, j = cl, value = pmin(ts[[cl]], b))
  }
  clamp_vectors(ts, c(split_cols(VEC4, "z"), split_cols(VEC4, "c")))
  saveRDS(ts, tabs_cache)
}

if (SMOKE) {
  set.seed(1)
  gw <- sample(unique(tw$game_pk), 400); tw <- tw[game_pk %in% gw]
  gs <- sample(unique(ts$game_pk), 400); ts <- ts[game_pk %in% gs]
}
cat("whiff rows:", nrow(tw), " swing rows:", nrow(ts), "\n")
cat("vector sanity (whiff, has==1): mean dxp",
    round(tw[has_nn_swung == 1, mean(nn_dxp_swung)], 2), "sd",
    round(tw[has_nn_swung == 1, sd(nn_dxp_swung)], 2), "| mean dzp",
    round(tw[has_nn_swung == 1, mean(nn_dzp_swung)], 2), "sd",
    round(tw[has_nn_swung == 1, sd(nn_dzp_swung)], 2), "\n")

# ---------------------------------------------------------------- formulas
f_whiff0 <- seq_formula()
f_whiff1 <- update(f_whiff0,
  as.formula(paste("~ . +", paste(vec_terms("swung"), collapse = " + "))))

swung_split_terms <- function(pre) paste0(
  "te(", pre, "_tun_swung", c("z", "c"), ", ", pre, "_sep_swung", c("z", "c"),
  ", by = has_", pre, "_swung", c("z", "c"), ", k = c(6, 6))", collapse = " + ")
f_swing0 <- as.formula(paste("y ~ 1 + offset(eta) +",
  paste(c(SEQ_TERMS$core, SEQ_TERMS$lag1,
          mem_terms("nn", c("ball", "cstr")), swung_split_terms("nn"),
          SEQ_TERMS$tf,
          mem_terms("pnn", c("ball", "cstr")), swung_split_terms("pnn")),
        collapse = " + ")))
f_swing1 <- update(f_swing0,
  as.formula(paste("~ . +",
    paste(vec_terms(c("swungz", "swungc")), collapse = " + "))))

# ---------------------------------------------------------------- fit + score
run_stage <- function(stage, t, f0, f1) {
  tr <- t[split != "test"]; te_ <- t[split == "test"]
  fits <- list()
  for (which in c("M0", "M1")) {
    cache <- paste0("models/vecmem/fit_", stage, "_", which, sfx, ".rds")
    if (file.exists(cache)) { fits[[which]] <- readRDS(cache); next }
    cat("fitting", stage, which, "on", nrow(tr), "rows\n")
    fits[[which]] <- fit_offset(if (which == "M0") f0 else f1, tr)
    saveRDS(fits[[which]], cache)
  }
  p0 <- as.numeric(predict(fits$M0, te_, type = "response"))
  p1 <- as.numeric(predict(fits$M1, te_, type = "response"))
  pb <- plogis(te_$eta)
  g1 <- bootstrap_ll_diff(te_$y, p1, p0, te_$game_pk)
  g0 <- bootstrap_ll_diff(te_$y, p0, pb, te_$game_pk)
  gains <- data.table(stage = stage,
                      what = c("seq M0 vs baseline", "M1 vs M0 (neg = vectors help)"),
                      diff = c(g0[1], g1[1]), ci_low = c(g0[2], g1[2]),
                      ci_high = c(g0[3], g1[3]))
  st <- function(f, w) { s <- summary(f)$s.table
    data.table(stage = stage, model = w, term = rownames(s),
               edf = round(s[, "edf"], 1), chi = round(s[, "Chi.sq"], 1)) }
  list(gains = gains, terms = rbind(st(fits$M0, "M0"), st(fits$M1, "M1")))
}

res_w <- run_stage("whiff", tw, f_whiff0, f_whiff1)
rm(tw); invisible(gc())
res_s <- run_stage("swing", ts, f_swing0, f_swing1)

gains <- rbind(res_w$gains, res_s$gains)
terms <- rbind(res_w$terms, res_s$terms)
fwrite(gains, paste0("output/tables/vector_memory_gains", sfx, ".csv"))
fwrite(terms, paste0("output/tables/vector_memory_terms", sfx, ".csv"))
cat("\n==== 2024 test gains ====\n"); print(gains)
cat("\n==== vector smooth terms ====\n")
print(terms[grepl("dxp|dxd", term)])
cat("Done.\n")
