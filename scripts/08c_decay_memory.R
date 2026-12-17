# 08c_decay_memory.R
# Is within-PA memory a MAX (the one closest pitch, as the nn block assumes)
# or a SUM (every earlier pitch, discounted by recency and dissimilarity)?
# The nn summary throws away how often a similar pitch was seen; a decayed
# similarity sum keeps it. Rejected-approach 11 (adding more lags) does not
# cover this: lags index recency only, not similarity.
#
# Decay features, per outcome class o in {swung, ball, cstr} of the EARLIER
# pitch, for the current pitch t:
#   S_tun_o = sum over earlier pitches j of that class of
#             lambda^(back_j - 1) * exp(-tunnel_j / h_tun)
#   S_sep_o = same with the plate distance and h_sep
# (back_j = how many pitches back j was, so the previous pitch has weight 1;
#  lambda = 1 is a pure similarity count, h -> large a pure exposure count.)
#
# Selection (2023): lambda in {0.5, 0.7, 0.85, 1} x h multiplier {0.5, 1, 2}
# of the median distances (7 in decision, 17 in plate). Fit core+lag1+decay
# per grid point on the selection rows, pick by validation log loss.
# Final (2023 train+valid fit, 2024 test, as 03g): A core+lag1+nn (reference),
# B core+lag1+decay(best), C core+lag1+nn+decay(best).
#   B vs A: which fixed-dimension summary is better;
#   C vs A: does the sum add anything the closest pitch misses.
# Scope: within-PA memory only (pnn/tf excluded from every model, so the
# comparison isolates the summary choice).
# 12 selection fits + 4 final fits, offset bam; about 1.5-2 h. Selection and
# final results cached in models/decay_selection.rds / decay_final.rds.
# Env: SMOKE=1 subsamples 400 games, shrinks the grid, skips caching.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/season_pipeline.R")   # ll_gain, chisq_table

SMOKE <- nzchar(Sys.getenv("SMOKE"))
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
H0 <- c(tun = 7, sep = 17)
lambdas <- c(0.5, 0.7, 0.85, 1); hms <- c(0.5, 1, 2)
if (SMOKE) { lambdas <- c(0.7, 1); hms <- 1 }

# ---- pairwise earlier-pitch table (as add_nearest_memory, kept whole) ---------------
d <- readRDS("data/processed/pitches.rds")
setorder(d, game_pk, at_bat_number, pitch_number)
pos <- decision_position(d, tau_seq)
d[, `:=`(x_dec = pos$x, z_dec = pos$z)]
d[, .out := fcase(is_whiff | is_foul, "swung", is_ball, "ball", is_called_strike, "cstr", default = "other")]
cur <- d[has_physics == TRUE, .(pa_id, pn = pitch_number, xd = x_dec, zd = z_dec, px = plate_x, pz = plate_z)]
prv <- d[has_physics == TRUE & .out != "other",
         .(pa_id, ppn = pitch_number, pxd = x_dec, pzd = z_dec, ppx = plate_x, ppz = plate_z, out = .out)]
pr <- prv[cur, on = .(pa_id, ppn < pn), nomatch = 0L, allow.cartesian = TRUE,
          .(pa_id, pn = i.pn, back = i.pn - x.ppn, out,
            tun = 12 * sqrt((i.xd - x.pxd)^2 + (i.zd - x.pzd)^2),
            sep = 12 * sqrt((i.px - x.ppx)^2 + (i.pz - x.ppz)^2))]
key_map <- d[, .(pa_id, game_pk, at_bat_number, pitch_number)]
rm(d, cur, prv, pos); invisible(gc())

decay_features <- function(lam, hm) {
  f <- pr[, .(S_tun = sum(lam^(back - 1) * exp(-tun / (H0["tun"] * hm))),
              S_sep = sum(lam^(back - 1) * exp(-sep / (H0["sep"] * hm)))), by = .(pa_id, pn, out)]
  w <- dcast(f, pa_id + pn ~ out, value.var = c("S_tun", "S_sep"), fill = 0)
  for (o in OUT3) for (v in c("S_tun", "S_sep"))
    if (!paste0(v, "_", o) %in% names(w)) w[, paste0(v, "_", o) := 0]
  w
}
DECAY_COLS <- as.vector(outer(c("S_tun_", "S_sep_"), OUT3, paste0))
decay_terms <- paste0("s(", DECAY_COLS, ", k = 6)", collapse = " + ")
attach_decay <- function(t, w) {
  old <- intersect(DECAY_COLS, names(t))
  if (length(old)) t[, (old) := NULL]
  t[key_map[w, on = .(pa_id, pitch_number = pn)],
    on = c("game_pk", "at_bat_number", "pitch_number"),
    (DECAY_COLS) := mget(paste0("i.", DECAY_COLS))]
  for (cc in DECAY_COLS) t[is.na(get(cc)), (cc) := 0]
  invisible(t)
}

# ---- modelling table ----------------------------------------------------------------
t <- build_full_sequence_table(tau_seq, "data/processed/swing_baseline_v3_eta.rds")
clamp_seq_distances(t)
if (SMOKE) { set.seed(1); t <- t[game_pk %in% sample(unique(game_pk), 400)] }
sel_rows <- if ("in_sel" %in% names(t)) t$in_sel else t$split == "train"
tr_sel <- t[sel_rows]; va <- t[split == "valid"]
cat(sprintf("selection fit rows %d, valid rows %d\n", nrow(tr_sel), nrow(va)))

# ---- selection grid -----------------------------------------------------------------
f_sel <- if (!SMOKE && file.exists("models/decay_selection.rds")) {
  cat("selection grid cached\n"); readRDS("models/decay_selection.rds")
} else {
  grid <- CJ(lambda = lambdas, hm = hms)
  out <- list()
  for (i in seq_len(nrow(grid))) {
    g <- grid[i]; cat(sprintf("selection lambda %.2f  h x %.1f\n", g$lambda, g$hm))
    w <- decay_features(g$lambda, g$hm)
    attach_decay(tr_sel, w); attach_decay(va, w)
    fit <- fit_offset(seq_formula(c("core", "lag1"), extra = decay_terms), tr_sel)
    p <- as.numeric(predict(fit, newdata = va, type = "response"))
    out[[i]] <- data.table(g, valid_ll = log_loss(va$y, p))
  }
  s <- rbindlist(out)
  if (!SMOKE) saveRDS(s, "models/decay_selection.rds")
  s
}
cat("\n==== selection: validation log loss ====\n")
print(dcast(f_sel, lambda ~ hm, value.var = "valid_ll"))
best <- f_sel[which.min(valid_ll)]
cat(sprintf("best: lambda %.2f, h x %.1f\n", best$lambda, best$hm))

# ---- final fits: 2023 train+valid, 2024 test ----------------------------------------
w <- decay_features(best$lambda, best$hm)
attach_decay(t, w)
tr <- t[split != "test"]; te <- t[split == "test"]
fits <- if (!SMOKE && file.exists("models/decay_final.rds")) {
  cat("final fits cached\n"); readRDS("models/decay_final.rds")
} else {
  cat("final fits (4)\n")
  fl <- list(base  = seq_formula(c("core", "lag1")),
             A_nn  = seq_formula(c("core", "lag1", "nn")),
             B_dec = seq_formula(c("core", "lag1"), extra = decay_terms),
             C_both = seq_formula(c("core", "lag1", "nn"), extra = decay_terms))
  r <- lapply(names(fl), function(k) {
    cat("  ", k, "\n")
    f <- fit_offset(fl[[k]], tr)
    list(p = as.numeric(predict(f, newdata = te, type = "response")), chisq = chisq_table(f))
  })
  names(r) <- names(fl)
  if (!SMOKE) saveRDS(r, "models/decay_final.rds")
  r
}
lp <- function(pa, pb) ll_gain(te$y, pa, pb, te$game_pk)
cmp <- rbind(
  data.table(what = "A nn vs base (nn block)",        lp(fits$A_nn$p, fits$base$p)),
  data.table(what = "B decay vs base (decay block)",  lp(fits$B_dec$p, fits$base$p)),
  data.table(what = "B decay vs A nn (sum vs max)",   lp(fits$B_dec$p, fits$A_nn$p)),
  data.table(what = "C both vs A nn (sum adds?)",     lp(fits$C_both$p, fits$A_nn$p)))
cat("\n==== 2024 test, game bootstrap (negative = first model better) ====\n")
print(cmp)
cat("\ndecay smooths in C (chisq = unique contribution next to nn):\n")
print(fits$C_both$chisq[grepl("S_tun|S_sep", term)])
if (!SMOKE) {
  fwrite(f_sel, "output/tables/decay_selection.csv")
  fwrite(cmp, "output/tables/decay_comparison.csv")
  fwrite(fits$C_both$chisq, "output/tables/decay_chisq.csv")
}
cat("Done.\n")
