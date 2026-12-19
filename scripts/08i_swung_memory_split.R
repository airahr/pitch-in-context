# 08i: does the batter's SWUNG memory distinguish "swings I was fooled into"?
# Symmetric follow-up to 08h (user question 2026-12-18): the swung-pitch
# memory currently ignores WHERE the remembered swing was. Split it into
#   swungz = closest earlier swing at an in-zone pitch
#   swungc = closest earlier CHASE (swing at a ball - the "fooled" experience)
# zone rule: |plate_x| <= 0.83 ft and plate_z_norm in [0, 1] (as the chase
# covariate in 08b/08g). nn_swung and pnn_swung are each replaced by two
# memories. M0 = standard model on eta_G (identical to 08h M0 - its cached
# fit is reused in the full run), M1 = swung split; fit 2023, scored once on
# 2024, game bootstrap. Hypothesis: being fooled is remembered differently -
# in-zone swings are ordinary contact attempts, chases carry the deception.
# Runtime: ~1h full (3 memory passes + 1 bam fit; M0 reused from 08h).
# Cache: models/swungmem/. Output: output/tables/swung_memory_{gains,terms}.csv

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
dir.create("models/swungmem", showWarnings = FALSE, recursive = TRUE)

SW6 <- c("has_nn_swung", "nn_tun_swung", "nn_sep_swung",
         "has_pnn_swung", "pnn_tun_swung", "pnn_sep_swung")
split_cols <- function(s2) sub("swung", paste0("swung", s2), SW6)

tab_cache <- paste0("models/swungmem/tab", sfx, ".rds")
if (file.exists(tab_cache)) {
  t <- readRDS(tab_cache)
} else {
  d <- readRDS("data/processed/pitches.rds")
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)

  d[, iz := abs(plate_x) <= 0.83 & plate_z_norm >= 0 & plate_z_norm <= 1 &
            !is.na(plate_x) & !is.na(plate_z_norm)]
  cat("chase share among swung (whiff/foul) pitches:",
      d[is_whiff | is_foul, mean(!iz)], "\n")

  run_mem <- function() {
    old <- grep("^(nn|pnn)_(tun|sep|back|dc|dxp|dzp|dxd|dzd)_|^has_(nn|pnn)_", names(d), value = TRUE)
    old <- old[!grepl("_sv$|swungz|swungc", old)]
    if (length(old)) d[, (old) := NULL]
    add_nearest_memory(d, tau_seq); add_prev_pa_memory(d, tau_seq)
  }
  stash <- function(cols, new) for (i in seq_along(cols)) d[, (new[i]) := get(cols[i])]

  run_mem()                                   # pass 1: standard
  stash(SW6, paste0(SW6, "_sv"))
  d[, `:=`(is_whiff_sv = is_whiff, is_foul_sv = is_foul)]

  d[, `:=`(is_whiff = is_whiff_sv & iz,       # pass 2: in-zone swings only
           is_foul  = is_foul_sv  & iz)]
  run_mem()
  stash(SW6, split_cols("z"))

  d[, `:=`(is_whiff = is_whiff_sv & !iz,      # pass 3: chases only
           is_foul  = is_foul_sv  & !iz)]
  run_mem()
  stash(SW6, split_cols("c"))

  d[, `:=`(is_whiff = is_whiff_sv, is_foul = is_foul_sv)]
  stash(paste0(SW6, "_sv"), SW6)

  extra <- c(mem_cols("nn"), mem_cols("pnn"), "times_faced",
             split_cols("z"), split_cols("c"))
  feat <- d[, c(SEQ_KEY, extra), with = FALSE]
  rm(d); invisible(gc())

  t <- build_sequence_table(tau_seq, eta_col = "eta_G", base_file = BASE)
  t[feat, on = SEQ_KEY, (extra) := mget(paste0("i.", extra))]
  stopifnot(!anyNA(t[, c(mem_cols("nn"), mem_cols("pnn")), with = FALSE]))
  clamp_seq_distances(t)
  for (s2 in c("z", "c")) for (pre in c("nn", "pnn")) for (v in c("tun", "sep")) {
    cl <- paste0(pre, "_", v, "_swung", s2); h <- paste0("has_", pre, "_swung", s2)
    b <- quantile(t[split != "test" & get(h) == 1, get(cl)], 0.995)
    set(t, j = cl, value = pmin(t[[cl]], b))
  }
  saveRDS(t, tab_cache)
}
cat("memory coverage: has_nn_swung", t[, mean(has_nn_swung)],
    "swungz", t[, mean(has_nn_swungz)], "swungc", t[, mean(has_nn_swungc)], "\n")

if (SMOKE) {
  set.seed(1); g <- sample(unique(t$game_pk), 400)
  t <- t[game_pk %in% g]
}

swung_split_terms <- function(pre) paste0(
  "te(", pre, "_tun_swung", c("z", "c"), ", ", pre, "_sep_swung", c("z", "c"),
  ", by = has_", pre, "_swung", c("z", "c"), ", k = c(6, 6))", collapse = " + ")
f0 <- seq_formula()
f1 <- as.formula(paste("y ~ 1 + offset(eta) +",
  paste(c(SEQ_TERMS$core, SEQ_TERMS$lag1,
          mem_terms("nn", c("ball", "cstr")), swung_split_terms("nn"),
          SEQ_TERMS$tf,
          mem_terms("pnn", c("ball", "cstr")), swung_split_terms("pnn")),
        collapse = " + ")))

tr <- t[split != "test"]; te <- t[split == "test"]
fits <- list()
m0_shared <- paste0("models/ballmem/fit_M0", sfx, ".rds")  # same rows, same formula
for (which in c("M0", "M1")) {
  cache <- paste0("models/swungmem/fit_", which, sfx, ".rds")
  if (file.exists(cache)) { fits[[which]] <- readRDS(cache); next }
  if (which == "M0" && file.exists(m0_shared) && !SMOKE) {
    cat("reusing 08h M0 fit\n"); fits[[which]] <- readRDS(m0_shared); next
  }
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
fwrite(gains, paste0("output/tables/swung_memory_gains", sfx, ".csv"))
cat("\n==== 2024 test gains ====\n"); print(gains)

st <- function(f, w) { s <- summary(f)$s.table
  data.table(model = w, term = rownames(s), edf = round(s[, "edf"], 1),
             chi = round(s[, "Chi.sq"], 1)) }
terms <- rbind(st(fits$M0, "M0"), st(fits$M1, "M1"))
fwrite(terms, paste0("output/tables/swung_memory_terms", sfx, ".csv"))
cat("\n==== swung-related smooth terms ====\n")
print(terms[grepl("swung", term)])
cat("Done.\n")
