# 08m_t4_platoon.R
# T4: the vector layer pools pitcher handedness -- a hole the user ordered
# fixed (2026-12-19). The x components are stand-mirrored (+ = inside), so
# batter side is folded, but a same-hand breaking ball and an opposite-hand
# one with the same (dx, dz) are pooled, although frontdoor/backdoor
# geometry is defined by the pitcher's hand. Scope note: every distance
# feature (03-08k) is rotation-invariant and unaffected; the hole opens
# with the signed-x layers (08l vectors, T1 difference vectors, T3c memory
# x), i.e. this cycle only.
# Test: split every vector surface and difference-vector surface by platoon
# (same hand vs opposite hand), both stages, on top of the T1 spec
# (M1 + difference vectors), same rows, scored vs the cached T1 fits on
# 2024 (game bootstrap). A win makes platoon-split vectors the standard.
# Runtime: one swing fit (~40 min, 12 split surfaces) + one whiff fit.
# Caches: models/memtests/. SMOKE=1: 400 games, comparator falls back to M1.
# Output: appends test = T4_platoon_{stage} to memory_followups_{gains,terms}.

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
dir.create("models/memtests", showWarnings = FALSE, recursive = TRUE)

split_cols <- function(cols, s2) sub("swung", paste0("swung", s2), cols)
vec_terms <- function(classes) {
  unlist(lapply(classes, function(o) c(
    sprintf("te(nn_dxp_%s, nn_dzp_%s, by = has_nn_%s, k = c(6, 6))", o, o, o),
    sprintf("te(nn_dxd_%s, nn_dzd_%s, by = has_nn_%s, k = c(6, 6))", o, o, o))))
}
swung_split_terms <- function(pre) paste0(
  "te(", pre, "_tun_swung", c("z", "c"), ", ", pre, "_sep_swung", c("z", "c"),
  ", by = has_", pre, "_swung", c("z", "c"), ", k = c(6, 6))", collapse = " + ")
dd_term <- function(o, by = paste0("has_nn_", o))
  sprintf("te(nn_ddx_%s, nn_ddz_%s, by = %s, k = c(6, 6))", o, o, by)
vec_terms_by <- function(o, by) c(
  sprintf("te(nn_dxp_%s, nn_dzp_%s, by = %s, k = c(6, 6))", o, o, by),
  sprintf("te(nn_dxd_%s, nn_dzd_%s, by = %s, k = c(6, 6))", o, o, by))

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

run_t4 <- function(stage, tabf, classes, f_t1, cmp_file) {
  t <- setalloccol(readRDS(tabf))
  add_dd(t, classes)
  add_platoon(t, classes)
  cat(stage, "same-hand share:", round(mean(t$sh), 3), " vector coverage sh/oh:",
      paste(classes, sapply(classes, function(o)
        sprintf("%.3f/%.3f", mean(t[[paste0("has_nn_", o, "_sh")]]),
                mean(t[[paste0("has_nn_", o, "_oh")]]))), collapse = "  "), "\n")
  if (SMOKE) { set.seed(1); t <- t[game_pk %in% sample(unique(game_pk), 400)] }

  # drop pooled vector + dd terms, add platoon-split versions
  tl <- attr(terms(f_t1), "term.labels")
  pat <- paste0("^te\\(nn_(dxp|dxd|ddx)_(", paste(classes, collapse = "|"), "),")
  keep <- tl[!grepl(pat, tl)]
  add <- unlist(lapply(classes, function(o) c(
    vec_terms_by(o, paste0("has_nn_", o, "_sh")),
    vec_terms_by(o, paste0("has_nn_", o, "_oh")),
    dd_term(o, paste0("has_nn_", o, "_sh")),
    dd_term(o, paste0("has_nn_", o, "_oh")))))
  f_t4 <- reformulate(c("1", "offset(eta)", keep, add), response = "y")

  tr <- t[split != "test"]; te_ <- t[split == "test"]
  cache <- paste0("models/memtests/fit_T4_platoon_", stage, sfx, ".rds")
  if (file.exists(cache)) fit <- readRDS(cache) else {
    cat("fitting T4", stage, "on", nrow(tr), "rows\n")
    fit <- fit_offset(f_t4, tr); saveRDS(fit, cache)
  }
  if (!file.exists(cmp_file)) { cat("NOTE: T1 fit missing, comparing vs M1\n")
    cmp_file <- paste0("models/vecmem/fit_", stage, "_M1.rds") }
  fit0 <- readRDS(cmp_file)
  p0 <- as.numeric(predict(fit0, te_, type = "response"))
  p1 <- as.numeric(predict(fit, te_, type = "response"))
  b <- bootstrap_ll_diff(te_$y, p1, p0, te_$game_pk)
  cat(sprintf("T4 %s vs T1 on 2024 (neg = platoon split helps): %.7f [%.7f, %.7f]\n",
              stage, b[[1]], b[[2]], b[[3]]))
  s <- summary(fit)$s.table
  list(gain = data.table(test = paste0("T4_platoon_", stage), stage = stage,
                         diff = b[[1]], ci_low = b[[2]], ci_high = b[[3]]),
       terms = data.table(test = paste0("T4_platoon_", stage), stage = stage,
                          term = rownames(s), edf = round(s[, "edf"], 1),
                          chi = round(s[, "Chi.sq"], 1)))
}

f_whiff1 <- update(seq_formula(),
  as.formula(paste("~ . +", paste(vec_terms("swung"), collapse = " + "))))
f_w_t1 <- update(f_whiff1, as.formula(paste("~ . +", dd_term("swung"))))
f_swing0 <- as.formula(paste("y ~ 1 + offset(eta) +",
  paste(c(SEQ_TERMS$core, SEQ_TERMS$lag1,
          mem_terms("nn", c("ball", "cstr")), swung_split_terms("nn"),
          SEQ_TERMS$tf,
          mem_terms("pnn", c("ball", "cstr")), swung_split_terms("pnn")),
        collapse = " + ")))
f_s_t1 <- update(f_swing0, as.formula(paste("~ . +",
  paste(c(vec_terms(c("swungz", "swungc")), dd_term("swungz"), dd_term("swungc")),
        collapse = " + "))))

res <- list(
  run_t4("swing", "models/vecmem/tab_swing.rds", c("swungz", "swungc"), f_s_t1,
         paste0("models/memtests/fit_T1_diffvec_swing", sfx, ".rds")),
  run_t4("whiff", "models/vecmem/tab_whiff.rds", "swung", f_w_t1,
         paste0("models/memtests/fit_T1_diffvec_whiff", sfx, ".rds")))

gains <- rbindlist(lapply(res, `[[`, "gain"))
terms <- rbindlist(lapply(res, `[[`, "terms"))
gfile <- paste0("output/tables/memory_followups_gains", sfx, ".csv")
tfile <- paste0("output/tables/memory_followups_terms", sfx, ".csv")
for (fl in list(list(gfile, gains), list(tfile, terms))) {
  if (file.exists(fl[[1]])) {
    old <- fread(fl[[1]])[!grepl("^T4_platoon", test)]
    fwrite(rbind(old, fl[[2]], fill = TRUE), fl[[1]])
  } else fwrite(fl[[2]], fl[[1]])
}
cat("\n==== T4 new terms ====\n")
print(terms[grepl("_sh|_oh", term)])
cat("Done.\n")
