# 13e_sequence_joint.R
# Joint structure between the count, the pitch type and the earlier pitches.
# In the champion these only add up on the logit scale: count x pitch type is
# a level shift per cell, and the previous-pitch and memory surfaces apply the
# same way in every count and to every pitch type. The one place where count,
# previous type and current type meet is surprisal, squeezed into one number.
# Three blocks, each a layer on the champion logit (stack TAB, default r2):
#   type_trans  previous pitch type x current pitch type x count group
#               (random effect per cell: does a switch play differently when
#               ahead / behind?)
#   lag_count   previous-pitch surfaces (tunnel x plate distance, by previous
#               outcome) split by count group
#   mem_family  nearest-memory surfaces (by class) split by the family of the
#               current pitch (fastball / breaking / offspeed)
# Protocol as 13a: forward selection fitted on the selection half of 2023 and
# judged on the 2023 valid games (kept iff the game-bootstrap CI excludes 0),
# then one fit on all 2023 and one 2024 score with game and two-way CIs.
# Caveat: the champion offset was itself fitted on train + valid, so the valid
# judgement is slightly conservative for additions.
# Output: output/tables/sequence_joint_{selection,final}.csv, models/seqjoint/.
# Runtime ~30-60 min. SMOKE=1: 300 games.

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/swing_data.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/champion.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
TAB   <- Sys.getenv("TAB", "r2")
sfx   <- paste0("_", TAB, if (SMOKE) "_smoke" else "")
KEY   <- CHAMPION$key
dir.create("models/seqjoint", showWarnings = FALSE, recursive = TRUE)
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
llv <- function(y, e) log1p(exp(e)) - y * e
family_of <- function(p) fifelse(p %in% c("FF", "SI", "FC"), "FB", fifelse(p %in% c("SL", "CU", "ST", "KC", "SV"), "BR", "OS"))

d <- readRDS("data/processed/pitches.rds")
setorder(d, game_pk, at_bat_number, pitch_number)
d[, prev_type := shift(pitch_type), by = .(game_pk, at_bat_number)]
info <- d[, .(game_pk, at_bat_number, pitch_number, balls, pitch_type, prev_type)]
rm(d); invisible(gc())

SEL <- list(); FIN <- list()
for (stage in c("whiff", "swing")) {
  cat("\n====", stage, "====\n")
  t <- readRDS(sprintf("models/champion/final_tab_%s_%s.rds", stage, TAB))
  sel <- readRDS(sprintf("data/processed/%s_baseline_repair_eta.rds", stage))[, c(KEY, "in_sel"), with = FALSE]
  n0 <- nrow(t)
  t <- merge(merge(t, info, by = KEY), sel, by = KEY)
  stopifnot(nrow(t) == n0)
  if (SMOKE) { set.seed(1); t <- t[game_pk %in% sample(unique(game_pk), 300)] }
  t[, eta := eta_champ]
  t[, cg := fifelse(strikes == 2 & balls <= 1, "ahead", fifelse(balls >= 2 & strikes <= 1 & balls > strikes, "behind", "even"))]
  t[, fam := family_of(pitch_type)]
  top <- t[split != "test", .N, by = pitch_type][N >= 2000, pitch_type]
  t[, `:=`(pt = fifelse(pitch_type %in% top, pitch_type, "OTHER"),
           ppt = fifelse(is.na(prev_type), "none", fifelse(prev_type %in% top, prev_type, "OTHER")))]
  t[, trans := factor(fifelse(ppt == "none", "first", paste(ppt, pt, cg)))]
  cat("rows", nrow(t), "| transition cells", nlevels(t$trans), "| count groups:", paste(names(table(t$cg)), table(t$cg), collapse = ", "), "\n")

  lag_terms <- character(0)
  for (o in c("ball", "called_strike", "whiff", "foul")) for (g in c("ahead", "behind", "even")) {
    v <- sprintf("lc_%s_%s", o, g); set(t, j = v, value = as.numeric(t[[paste0("prev_", o)]] == 1 & t$cg == g))
    if (sum(t[[v]][t$in_sel]) >= 1500) lag_terms <- c(lag_terms, sprintf("te(tunnel_in, platesep_in, by = %s, k = c(5, 5))", v))
  }
  mem_terms <- character(0)
  for (cl in CHAMPION$classes[[stage]]) for (f in c("FB", "BR", "OS")) {
    v <- sprintf("mf_%s_%s", cl, f); set(t, j = v, value = as.numeric(t[[paste0("has_nn_", cl)]] == 1 & t$fam == f))
    if (sum(t[[v]][t$in_sel]) >= 1500) mem_terms <- c(mem_terms, sprintf("te(nn_tun_%s, nn_sep_%s, by = %s, k = c(5, 5))", cl, cl, v))
  }
  BLOCKS <- list(type_trans = "s(trans, bs = 're')", lag_count = paste(lag_terms, collapse = " + "),
                 mem_family = paste(mem_terms, collapse = " + "))
  cat("surfaces: lag_count", length(lag_terms), "| mem_family", length(mem_terms), "\n")
  form <- function(blocks) as.formula(paste("y ~ offset(eta)", if (length(blocks)) paste("+", paste(unlist(BLOCKS[blocks]), collapse = " + "))))
  fit_pred <- function(blocks, rows, save = NULL) {
    if (!length(blocks)) return(t$eta)
    tr  <- droplevels(t[rows])
    fit <- bam(form(blocks), family = binomial, data = tr, discrete = TRUE)
    if (!is.null(save)) saveRDS(fit, save)
    if ("type_trans" %in% blocks) predict_with_unseen(fit, tr, t, re_vars = "trans", type = "link")
    else as.numeric(predict(fit, t, type = "link"))
  }

  va <- t$split == "valid"; kept <- character(0); eta_prev <- t$eta
  for (bl in names(BLOCKS)) {
    t0 <- Sys.time()
    eta_new <- fit_pred(c(kept, bl), t$in_sel)
    b <- bootstrap_ll_diff(t$y[va], plogis(eta_new[va]), plogis(eta_prev[va]), t$game_pk[va])
    keep <- b[[3]] < 0 || nzchar(Sys.getenv("FORCE"))   # FORCE: smoke-test the final path
    cat(sprintf("[%s] + %-10s (valid, vs previous): %.6f [%.6f, %.6f] -> %s  (%.1f min)\n", stage, bl,
                b[[1]], b[[2]], b[[3]], if (keep) "keep" else "drop", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    SEL[[paste(stage, bl)]] <- data.table(stage = stage, block = bl, diff_valid = b[[1]], ci_low = b[[2]], ci_high = b[[3]], kept = keep)
    if (keep) { kept <- c(kept, bl); eta_prev <- eta_new }
  }
  fwrite(rbindlist(SEL), paste0("output/tables/sequence_joint_selection", sfx, ".csv"))
  cat("[", stage, "] kept:", if (length(kept)) paste(kept, collapse = ", ") else "(none)", "\n")
  if (!length(kept)) next

  save <- sprintf("models/seqjoint/fit_%s%s.rds", stage, sfx)
  t[, eta_J := fit_pred(kept, t$split != "test", save)]
  te <- t[split == "test"]
  dv <- llv(te$y, te$eta_J) - llv(te$y, te$eta)
  bg <- bootstrap_ll_diff(te$y, plogis(te$eta_J), plogis(te$eta), te$game_pk)
  tw <- pigeon_ci(dv, te$batter, te$pitcher, if (SMOKE) 200 else 2000)
  cat(sprintf("[%s] 2024 joint layer vs champion: %.6f | game [%.6f, %.6f] | twoway [%.6f, %.6f]\n",
              stage, mean(dv), bg[[2]], bg[[3]], tw[1], tw[2]))
  fit <- readRDS(save); st <- summary(fit)$s.table
  print(round(st[order(-st[, "Chi.sq"]), , drop = FALSE][seq_len(min(12, nrow(st))), ], 3))
  if ("type_trans" %in% kept) {
    co <- coef(fit); co <- co[grep("^s\\(trans\\)", names(co))]
    re <- data.table(cell = levels(droplevels(t[split != "test"])$trans), logit = round(as.numeric(co), 3))
    re <- merge(re, t[split != "test", .(n = .N), by = .(cell = as.character(trans))], by = "cell")
    cat("largest transition effects (previous type, current type, count group):\n")
    print(head(re[n >= 1000][order(-abs(logit))], 16))
    fwrite(re, sprintf("output/tables/sequence_joint_trans_%s%s.csv", stage, sfx))
  }
  FIN[[stage]] <- data.table(stage = stage, blocks = paste(kept, collapse = "+"), n_2024 = nrow(te), diff = mean(dv),
                             game_lo = bg[[2]], game_hi = bg[[3]], twoway_lo = tw[1], twoway_hi = tw[2])
  fwrite(rbindlist(FIN), paste0("output/tables/sequence_joint_final", sfx, ".csv"))
  rm(t, te, fit); invisible(gc())
}
cat("Done.\n")
