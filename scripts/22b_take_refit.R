# 22b_take_refit.R
# 22a repaired the take baseline (absolute height, location x velocity:
# 2024 log loss 0.1556 -> 0.1437) and suggested that much of the umpire-memory
# gain of 05c/05d was standing in for the missing absolute height. Here the
# umpire-memory layer and the take sequence model are refit on the repaired
# baseline, next to the same fits on the old T3 baseline (same table, same
# rows), protocol of 05d: fit on 2023, score 2024, no 2025 read.
#   for base in (T3, repaired):
#     umpire memory offset model      -> gain vs base, by borderline / clear pitch
#     full sequence model on top      -> gain vs base + umpire memory
#     level shifts by previous outcome (gambler's fallacy check)
# Output: output/tables/take_refit_{gains,terms,levels}.csv,
#         data/processed/take_baseline_repair_ump_eta.rds (eta_R, eta_ump, eta_seq)
# Runtime: ~30 min. SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
dir.create("models/take_r", showWarnings = FALSE, recursive = TRUE)
tau_seq  <- readRDS("models/swing_v3_spec.rds")$best_tau
UMP_COLS <- c(paste0("has_unn_", c("cstr", "ball")), paste0("unn_tun_", c("cstr", "ball")),
              paste0("unn_sep_", c("cstr", "ball")))
TAB <- "models/take_r/tab.rds"
if (file.exists(TAB)) tb <- readRDS(TAB) else {
  prep <- function(d) {
    add_umpire_memory(d, tau_seq)
    d[, pitch_count := seq_len(.N), by = .(game_pk, pitcher)]
  }
  tb <- build_full_sequence_table(tau_seq, "data/processed/take_baseline_repair_eta.rds",
                                  extra_cols = c(UMP_COLS, "pitch_count"), eta_col = "eta_R", prep = prep)
  clamp_seq_distances(tb)
  if (!all(c("batter", "pitcher") %in% names(tb))) {
    d <- readRDS("data/processed/pitches.rds")[, c(SEQ_KEY, "batter", "pitcher"), with = FALSE]
    tb <- merge(tb, d, by = SEQ_KEY); rm(d)
  }
  saveRDS(tb, TAB)
}
if (SMOKE) { set.seed(1); tb <- tb[game_pk %in% sample(unique(game_pk), 300)] }
cat("rows", nrow(tb), "\n"); print(tb[, .N, by = split])

pigeon_ci <- function(dv, bat, pit, B = if (SMOKE) 200 else 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
llv <- function(y, e) log1p(exp(e)) - y * e
G <- list(); TM <- list(); LV <- list()
gain <- function(base, what, te, new, old, rows = rep(TRUE, nrow(te)), label = "all") {
  x <- te[rows]; dv <- llv(x$y, x[[new]]) - llv(x$y, x[[old]])
  bg <- bootstrap_ll_diff(x$y, plogis(x[[new]]), plogis(x[[old]]), x$game_pk)
  tw <- pigeon_ci(dv, x$batter, x$pitcher)
  cat(sprintf("[%s] 2024 %s (%s, n %d): %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n",
              base, what, label, nrow(x), mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  G[[length(G) + 1]] <<- data.table(base = base, layer = what, rows = label, n = nrow(x), diff = mean(dv),
                                    game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
}

for (base in c("T3", "repaired")) {
  cat("\n==== base:", base, "====\n")
  tb[, eta0 := if (base == "T3") eta_B else eta_R]
  tb[, eta := eta0]
  f_ump <- fit_offset(as.formula(paste("y ~ 1 + offset(eta) +", mem_terms("unn", c("cstr", "ball")))), tb[split != "test"])
  tb[, eta_ump := as.numeric(predict(f_ump, newdata = tb, type = "link"))]
  st <- summary(f_ump)$s.table
  TM[[paste(base, "ump")]] <- data.table(base = base, model = "umpire", term = rownames(st), edf = st[, "edf"], chisq = st[, "Chi.sq"])
  tb[, eta := eta_ump]
  f_seq <- fit_offset(seq_formula(c("core", "lag1", "nn", "tf", "pnn")), tb[split != "test"])
  tb[, eta_seq := as.numeric(predict(f_seq, newdata = tb, type = "link"))]
  st <- summary(f_seq)$s.table
  TM[[paste(base, "seq")]] <- data.table(base = base, model = "sequence", term = rownames(st), edf = st[, "edf"], chisq = st[, "Chi.sq"])
  cat("sequence model smooth terms:\n"); print(round(st[, c("edf", "Chi.sq")], 1))
  te <- tb[split == "test"]
  bd <- plogis(te$eta0) > 0.2 & plogis(te$eta0) < 0.8
  cat(sprintf("[%s] 2024 log loss: base %.6f | + umpire %.6f | + sequence %.6f\n", base,
              mean(llv(te$y, te$eta0)), mean(llv(te$y, te$eta_ump)), mean(llv(te$y, te$eta_seq))))
  gain(base, "umpire memory vs base", te, "eta_ump", "eta0")
  gain(base, "umpire memory vs base", te, "eta_ump", "eta0", bd, "borderline")
  gain(base, "umpire memory vs base", te, "eta_ump", "eta0", !bd, "clear")
  gain(base, "sequence vs base + umpire", te, "eta_seq", "eta_ump")
  gain(base, "sequence vs base + umpire", te, "eta_seq", "eta_ump", bd, "borderline")
  tr <- tb[split != "test"]
  tr[, prev_out_f := relevel(factor(prev_out), ref = "none")]
  tr[, borderline := plogis(eta) > 0.2 & plogis(eta) < 0.8]
  lev <- function(data, lab) {
    s <- summary(glm(y ~ offset(eta) + prev_out_f, family = binomial, data = data))$coefficients
    s <- s[grepl("prev_out_f", rownames(s)), 1:2, drop = FALSE]
    data.table(base = base, rows = lab, prev = sub("prev_out_f", "", rownames(s)), logit = round(s[, 1], 3), se = round(s[, 2], 3))
  }
  LV[[base]] <- rbind(lev(tr, "all"), lev(tr[borderline == TRUE], "borderline"))
  cat("level shift vs first pitch of the PA (logit), on base + umpire memory:\n"); print(LV[[base]])
  if (base == "repaired" && !SMOKE) {
    saveRDS(f_ump, "models/take_r/fit_umpire.rds"); saveRDS(f_seq, "models/take_r/fit_seq.rds")
    saveRDS(tb[, c(SEQ_KEY, "split", "y", "eta_B", "eta_R", "eta_ump", "eta_seq"), with = FALSE],
            "data/processed/take_baseline_repair_ump_eta.rds")
  }
  fwrite(rbindlist(G), paste0("output/tables/take_refit_gains", sfx, ".csv"))
  fwrite(rbindlist(TM), paste0("output/tables/take_refit_terms", sfx, ".csv"))
  fwrite(rbindlist(LV), paste0("output/tables/take_refit_levels", sfx, ".csv"))
}
cat("Done.\n")
