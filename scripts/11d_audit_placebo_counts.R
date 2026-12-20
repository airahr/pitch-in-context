# 11d_audit_placebo_counts.R
# Audit follow-ups E5 and E6 (2026-12-20), swing stage, frozen spec
# (models/champion/fit_swing_final.rds on models/memfull/tab_swing.rds).
# These are robustness diagnostics of published claims, not spec selection:
# nothing here enters the frozen model.
#
#  E5  pitcher-day placebo. The "within-game learning" reading of the previous-PA
#      swung memory (pnn) assumes the information is the batter's own experience.
#      Alternative: it is the pitcher's state that day (command, stuff), which
#      any batter's swings would reveal. Placebo memory pdn = nearest earlier
#      swung pitch in the same game by the same pitcher to a DIFFERENT batter
#      of the same side (exact mirror of pnn_swung with the batter swapped).
#      (a) offset fit: frozen eta + te(pdn_tun, pdn_sep) -> does it add anything?
#      (b) only if (a) is nonzero: joint refit, how much the pnn terms shrink.
#  E6  candidate-count control. "Nearest pitch" is an order statistic: more
#      earlier pitches -> mechanically closer nearest neighbour, and long PAs
#      (many fouls) differ in other ways. Joint refit of the frozen formula
#      + s(n_prior_swung) + s(n_prior_taken); compare nn chi-sq and log loss.
#
# Fit rows = train + valid (2023), as for the frozen fit; scored on 2024 test
# with game bootstrap and two-way (batter x pitcher) pigeonhole CIs, B = 2000.
# Runtime: memory pass ~10 min, offset fit ~15 min, each joint fit ~40-60 min.
# Cache: models/audit_ci/11d_*.rds. Output: output/tables/audit_placebo_counts.csv,
# audit_placebo_counts_terms.csv.  SMOKE=1: 300 games per year.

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
B     <- if (SMOKE) 200 else 2000
D_FT  <- 28.75
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
dir.create("models/audit_ci", showWarnings = FALSE, recursive = TRUE)
KEY <- c("game_pk", "at_bat_number", "pitch_number")

ll_row <- function(y, p) { eps <- 1e-12; p <- pmin(pmax(p, eps), 1 - eps); -(y * log(p) + (1 - y) * log(1 - p)) }
game_ci <- function(d, g, B, seed = 1) {
  set.seed(seed)
  a <- data.table(d = d, g = g)[, .(s = sum(d), n = .N), by = g]
  st <- replicate(B, { i <- sample(nrow(a), replace = TRUE); sum(a$s[i]) / sum(a$n[i]) })
  quantile(st, c(.025, .975))
}
pigeon_ci <- function(d, bat, pit, B, seed = 1) {
  set.seed(seed)
  bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  nb <- max(bl); np <- max(pl)
  st <- replicate(B, { w <- rpois(nb, 1)[bl] * rpois(np, 1)[pl]; sum(w * d) / sum(w) })
  quantile(st, c(.025, .975))
}
score <- function(name, te, p_new, p_old) {
  d  <- ll_row(te$y, p_new) - ll_row(te$y, p_old)
  cg <- game_ci(d, te$game_pk, B); cp <- pigeon_ci(d, te$batter, te$pitcher, B)
  cat(sprintf("%-28s diff %.7f | game [%.7f, %.7f] | twoway [%.7f, %.7f]\n",
              name, mean(d), cg[1], cg[2], cp[1], cp[2]))
  data.table(comparison = name, n = nrow(te), diff = mean(d), game_lo = cg[1], game_hi = cg[2],
             twoway_lo = cp[1], twoway_hi = cp[2])
}
chisq_tab <- function(fit, model) {
  s <- summary(fit)$s.table
  data.table(model = model, term = rownames(s), edf = s[, "edf"], chisq = s[, "Chi.sq"])
}

# Nearest earlier swung pitch, same game, same pitcher, same batter side,
# DIFFERENT batter. Mirrors add_prev_pa_memory (pnn_swung) with the batter swapped.
add_pitcher_day_memory <- function(d, tau, chunk = 150) {
  old <- intersect(c("has_pdn", "pdn_tun", "pdn_sep"), names(d))
  if (length(old)) d[, (old) := NULL]
  pos <- decision_position(d, tau)
  d[, `:=`(x_dec = pos$x, z_dec = pos$z)]
  setattr(d, "x_dec_tau", tau)
  cur <- d[has_physics == TRUE, .(game_pk, pitcher, stand, batter, ab = at_bat_number, pn = pitch_number,
                                  xd = x_dec, zd = z_dec, px = plate_x, pz = plate_z)]
  prv <- d[has_physics == TRUE & is_swing & !is_bunt,
           .(game_pk, pitcher, stand, pbatter = batter, pab = at_bat_number,
             pxd = x_dec, pzd = z_dec, ppx = plate_x, ppz = plate_z)]
  games  <- unique(cur$game_pk)
  chunks <- split(games, ceiling(seq_along(games) / chunk))
  nn <- rbindlist(lapply(chunks, function(g) {
    pr <- prv[game_pk %in% g][cur[game_pk %in% g], on = .(game_pk, pitcher, stand, pab < ab), nomatch = 0L,
                              allow.cartesian = TRUE,
                              .(game_pk, ab = i.ab, pn = i.pn, other = x.pbatter != i.batter,
                                tun = 12 * sqrt((i.xd - x.pxd)^2 + (i.zd - x.pzd)^2),
                                sep = 12 * sqrt((i.px - x.ppx)^2 + (i.pz - x.ppz)^2))]
    pr <- pr[other == TRUE]
    pr[, dist := sqrt(tun^2 + sep^2)]
    pr[pr[, .I[which.min(dist)], by = .(game_pk, ab, pn)]$V1, .(game_pk, ab, pn, pdn_tun = tun, pdn_sep = sep)]
  }))
  d[nn, on = .(game_pk, at_bat_number = ab, pitch_number = pn), `:=`(pdn_tun = i.pdn_tun, pdn_sep = i.pdn_sep)]
  d[, has_pdn := as.numeric(!is.na(pdn_tun) & has_physics)]
  for (v in c("pdn_tun", "pdn_sep")) {
    med <- median(d[has_pdn == 1, get(v)])
    d[has_pdn == 0 | is.na(get(v)), (v) := med]
  }
  invisible(d)
}

# ---- Part 0: table + new columns -----------------------------------------------------
f_x <- paste0("models/audit_ci/11d_extra", sfx, ".rds")
if (file.exists(f_x)) { cat("Part 0: extra columns cached\n"); ex <- readRDS(f_x) } else {
  cat("==== Part 0: pitcher-day memory and candidate counts ====\n")
  p <- readRDS("data/processed/pitches.rds")
  p <- setalloccol(p)
  if (SMOKE) {
    set.seed(1)
    keep <- p[, .(g = unique(game_pk)), by = game_year][, .(g = sample(g, min(300, .N))), by = game_year]$g
    p <- p[game_pk %in% keep]
  }
  setorder(p, game_pk, at_bat_number, pitch_number)
  p[, tau_row := pmax(t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, vy0, ay), 0)]
  p[is.na(tau_row), tau_row := tau_seq]
  add_pitcher_day_memory(p, p$tau_row)
  p[, sw := as.integer(is_swing & !is_bunt)]
  p[, tk := as.integer(!is_swing & (is_ball | is_called_strike))]
  p[, n_prior_swung := cumsum(shift(sw, fill = 0L)), by = pa_id]
  p[, n_prior_taken := cumsum(shift(tk, fill = 0L)), by = pa_id]
  ex <- p[, c(KEY, "batter", "pitcher", "has_pdn", "pdn_tun", "pdn_sep", "n_prior_swung", "n_prior_taken"), with = FALSE]
  saveRDS(ex, f_x); rm(p); invisible(gc())
}

tab <- readRDS("models/memfull/tab_swing.rds")
drop <- intersect(c("batter", "pitcher", "has_pdn", "pdn_tun", "pdn_sep", "n_prior_swung", "n_prior_taken"), names(tab))
if (length(drop)) tab[, (drop) := NULL]
tab <- merge(tab, ex, by = KEY)
cat("table rows:", nrow(tab), "| pdn coverage:", round(mean(tab$has_pdn), 3),
    "| pnn_swung coverage:", round(mean(tab$has_pnn_swung), 3), "\n")
stopifnot(!anyNA(tab[, .(pdn_tun, pdn_sep, n_prior_swung, n_prior_taken, batter, pitcher)]))
fitrow <- tab$split %in% c("train", "valid")
# frozen-style clamps from the fit rows only
for (v in c("pdn_tun", "pdn_sep")) {
  hi <- quantile(tab[fitrow & has_pdn == 1, get(v)], 0.995)
  tab[get(v) > hi, (v) := hi]
}
for (v in c("n_prior_swung", "n_prior_taken")) {
  hi <- quantile(tab[fitrow, get(v)], 0.995)
  tab[get(v) > hi, (v) := hi]
}
cat("count ranges after clamp: swung 0-", max(tab$n_prior_swung), ", taken 0-", max(tab$n_prior_taken), "\n", sep = "")

fin <- readRDS("models/champion/fit_swing_final.rds")
tab[, eta_fin := as.numeric(predict(fin, newdata = tab, type = "link", discrete = TRUE))]
tr <- tab[fitrow]; te <- tab[split == "test"]
p_fin <- plogis(te$eta_fin)
cat("frozen fit, 2024 test ll:", round(mean(ll_row(te$y, p_fin)), 6), "\n")
res <- list(); terms <- list(chisq_tab(fin, "frozen"))

cached_fit <- function(name, expr) {
  f <- paste0("models/audit_ci/11d_fit_", name, sfx, ".rds")
  if (file.exists(f)) return(readRDS(f))
  cat("fitting", name, "on", nrow(tr), "rows\n"); t0 <- Sys.time()
  fit <- eval(expr)
  cat("  took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min\n")
  saveRDS(fit, f); fit
}

# ---- Part 1: E5 pitcher-day placebo --------------------------------------------------
cat("\n==== E5: pitcher-day placebo memory ====\n")
f_pdn <- cached_fit("pdn_offset", quote(
  bam(y ~ has_pdn + te(pdn_tun, pdn_sep, by = has_pdn, k = c(6, 6)) + offset(eta_fin),
      family = binomial, data = tr, discrete = TRUE, nthreads = 2)))
p_pdn <- as.numeric(predict(f_pdn, newdata = te, type = "response", discrete = TRUE))
r5 <- score("E5 pdn | frozen (offset)", te, p_pdn, p_fin)
res[["e5_offset"]] <- r5
terms[["pdn_offset"]] <- chisq_tab(f_pdn, "pdn offset")
print(summary(f_pdn)$s.table)

if (r5$twoway_hi < 0) {
  cat("placebo is nonzero -> joint refit to see how much pnn shrinks\n")
  f_joint <- cached_fit("pdn_joint", quote(
    bam(update(formula(fin), . ~ . + has_pdn + te(pdn_tun, pdn_sep, by = has_pdn, k = c(6, 6))),
        family = binomial, data = tr, discrete = TRUE, nthreads = 2)))
  p_j <- as.numeric(predict(f_joint, newdata = te, type = "response", discrete = TRUE))
  res[["e5_joint"]] <- score("E5 pdn joint | frozen", te, p_j, p_fin)
  terms[["pdn_joint"]] <- chisq_tab(f_joint, "pdn joint")
} else cat("placebo CI includes 0 -> own-memory reading of pnn stands; joint refit skipped\n")

# ---- Part 2: E6 candidate-count control ----------------------------------------------
cat("\n==== E6: candidate-count control ====\n")
kk <- function(v) min(6, uniqueN(tr[[v]]) - 1)
f_cnt <- cached_fit("counts_joint", quote(
  bam(update(formula(fin), as.formula(sprintf(". ~ . + s(n_prior_swung, k = %d) + s(n_prior_taken, k = %d)",
                                               kk("n_prior_swung"), kk("n_prior_taken")))),
      family = binomial, data = tr, discrete = TRUE, nthreads = 2)))
p_c <- as.numeric(predict(f_cnt, newdata = te, type = "response", discrete = TRUE))
res[["e6_counts"]] <- score("E6 counts joint | frozen", te, p_c, p_fin)
terms[["counts"]] <- chisq_tab(f_cnt, "counts joint")

tt <- rbindlist(terms)
w  <- dcast(tt, term ~ model, value.var = "chisq")
if ("counts joint" %in% names(w)) {
  w[, ratio_counts := `counts joint` / frozen]
  cat("\nnn / pnn terms: chi-sq frozen vs with candidate counts (ratio < 1 = shrank)\n")
  print(w[grepl("^te\\((nn|pnn)_(tun)", term) | grepl("n_prior", term), .(term, frozen = round(frozen, 1),
        counts = round(`counts joint`, 1), ratio = round(ratio_counts, 2))])
  nnr <- w[grepl("^te\\(nn_", term) & !is.na(frozen)]
  cat(sprintf("all nn terms: total chi-sq %.0f -> %.0f (%.1f%%)\n", sum(nnr$frozen), sum(nnr$`counts joint`),
              100 * sum(nnr$`counts joint`) / sum(nnr$frozen)))
}

out <- rbindlist(res)
print(out)
if (!SMOKE) {
  fwrite(out, "output/tables/audit_placebo_counts.csv")
  fwrite(tt,  "output/tables/audit_placebo_counts_terms.csv")
}
cat("Done.\n")
