# 11f_audit_si_null.R
# Audit follow-up E8 (2026-12-20): null simulation for the s_i findings (08f/08g).
# Worry: s_i (per-batter sequence slope), chase rate and swing rate are all
# estimated from the same swings, so correlations among them could be partly
# mechanical. Null world: every batter has the SAME sequence slope. Outcomes
# are regenerated from  plogis(eta_G + b0 + a_i + b1 * sscore_c)  (joint fit's
# population slope and batter intercepts, no slope differences), then the whole
# 08f/08g pipeline is rerun: s_i per year and joint, chase and swing rate from
# the simulated outcomes, the same batter filters, the same correlations.
# The null distribution of each statistic shows (a) the mechanical bias
# (null mean != 0) and (b) whether the observed value is outside it.
#
# Estimator: 08f used bam with two random effects. Here the same penalized
# likelihood is solved directly: variance components fixed at the 08f estimates
# (gam.vcomp), fixed effects from a glm, then a 2-d Newton per batter. Part 1
# checks this against the cached 08f s_i on the real outcomes before any
# simulation is trusted.
# Time stack throughout (as 08f/08g). Runtime ~40 min with 4 cores, B = 400.
# Output: output/tables/audit_si_null.csv.  SMOKE=1: B = 20.

library(data.table)
library(parallel)
source("R/trajectory.R")
source("R/swing_features.R")
source("R/sequence_features.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
B     <- if (SMOKE) 20 else 400
CORES <- 4
MIN_RETEST <- 500
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
KEY <- c("game_pk", "at_bat_number", "pitch_number")

tab <- readRDS("models/sseq/tab_swing.rds")
p <- readRDS("data/processed/pitches.rds"); p <- setalloccol(p)
setorder(p, game_pk, at_bat_number, pitch_number)
add_prev_relation(p, tau_seq)
tab[p[, c(KEY, "pitcher", "tunnel_in", "has_prev"), with = FALSE], on = KEY,
    `:=`(pitcher = i.pitcher, tunnel_in = i.tunnel_in, has_prev = i.has_prev)]
rm(p); invisible(gc())
tab[, sscore_c := sscore - tab[split != "test", mean(sscore)]]
tab[, bi := as.integer(factor(batter))]
bat_ids <- tab[, .(batter = batter[1]), keyby = bi]$batter
nb <- length(bat_ids)
is23 <- tab$split != "test"

fits <- lapply(c(y2023 = "2023", y2024 = "2024", joint = "joint"),
               function(l) readRDS(sprintf("models/sseq/fit_swing_%s.rds", l)))
sds <- lapply(fits, function(f) c(a = f$vcomp$vc["s(batter_f)", "std.dev"],
                                  s = f$vcomp$vc["s(sscore_c,batter_f)", "std.dev"]))
print(do.call(rbind, sds))

# Penalized ML for batter intercepts a_i and slopes s_i, variance components fixed.
fit_fast <- function(y, rows, sd, iters = 12) {
  x <- tab$sscore_c[rows]; e <- tab$eta_G[rows]; g <- tab$bi[rows]; y <- y[rows]
  b <- coef(glm.fit(cbind(1, x), y, offset = e, family = binomial()))
  a <- numeric(nb); s <- numeric(nb)
  pa <- 1 / sd[["a"]]^2; ps <- 1 / sd[["s"]]^2
  sums <- function(v) { o <- numeric(nb); r <- rowsum(v, g); o[as.integer(rownames(r))] <- r[, 1]; o }
  for (k in seq_len(iters)) {
    q <- plogis(e + b[1] + a[g] + (b[2] + s[g]) * x)
    r <- y - q; w <- q * (1 - q)
    ga <- sums(r) - pa * a;      gs <- sums(r * x) - ps * s
    haa <- sums(w) + pa;         has <- sums(w * x);   hss <- sums(w * x^2) + ps
    det <- haa * hss - has^2
    a <- a + (hss * ga - has * gs) / det
    s <- s + (haa * gs - has * ga) / det
  }
  list(b0 = b[1], b1 = b[2], a = a, s = s)
}

counts <- tab[, .(n23 = sum(split != "test"), n24 = sum(split == "test"), N = .N), keyby = bi]
tt <- fread("output/tables/batter_tau_pooled.csv")[, .(batter, tau_bar)]
tau_bar <- tt[match(bat_ids, batter), tau_bar]

# exposure decomposition (08g), independent of the outcomes
expo_T <- function(v, sub) {
  s <- sub[, .(key = get(v), bi, pitcher)]
  pit <- s[, .(S = sum(key), n = .N), by = pitcher]
  pb  <- s[, .(Sbi = sum(key), nbi = .N), by = .(pitcher, bi)]
  pb  <- pit[pb, on = "pitcher"][n > nbi]
  pb[, habit := (S - Sbi) / (n - nbi)]
  b <- pb[, .(Tg = sum(Sbi) / sum(nbi) - weighted.mean(habit, nbi)), keyby = bi]
  o <- rep(NA_real_, nb); o[b$bi] <- b$Tg; o
}
T_ss  <- expo_T("sscore", tab)
T_tun <- expo_T("tunnel_in", tab[has_prev == 1 & !is.na(tunnel_in)])

pc <- function(y, x, Z) cor(resid(lm(y ~ Z)), resid(lm(x ~ Z)))

# every statistic of 08f/08g from one outcome vector
stats <- function(y) {
  f23 <- fit_fast(y, which(is23), sds$y2023)
  f24 <- fit_fast(y, which(!is23), sds$y2024)
  fj  <- fit_fast(y, seq_len(nrow(tab)), sds$joint)
  el  <- counts$n23 >= MIN_RETEST & counts$n24 >= MIN_RETEST
  oz  <- tab$out_zone
  k_ch <- rowsum(y[oz], tab$bi[oz]); n_ch <- rowsum(rep(1, sum(oz)), tab$bi[oz])
  chase <- rep(NA_real_, nb)
  chase[as.integer(rownames(k_ch))] <- qlogis((k_ch[, 1] + 50 * mean(y[oz])) / (n_ch[, 1] + 50))
  swr <- as.numeric(rowsum(y, tab$bi)[, 1]) / counts$N
  m <- counts$n23 + counts$n24 >= 2 * MIN_RETEST & !is.na(tau_bar) & !is.na(chase) & !is.na(T_tun) & !is.na(T_ss)
  s <- fj$s[m]; ch <- chase[m]; sw <- swr[m]; ta <- tau_bar[m]; lN <- log(counts$N[m])
  c(retest_r             = cor(f23$s[el], f24$s[el]),
    r_s_chase            = cor(s, ch),
    r_s_swr              = cor(s, sw),
    r_s_tau              = cor(s, ta),
    pcor_s_chase_tau     = pc(s, ch, cbind(ta, lN)),
    pcor_s_chase_swr_tau = pc(s, ch, cbind(sw, ta, lN)),
    pcor_s_swr_chase_tau = pc(s, sw, cbind(ch, ta, lN)),
    r_s_T_tun            = cor(s, T_tun[m]),
    r_s_T_ss             = cor(s, T_ss[m]),
    sd_s_joint           = sd(s),
    n_mech               = sum(m), n_retest = sum(el))
}

# ---- Part 1: the fast estimator against the cached 08f fits (real outcomes) ----------
cat("\n==== Part 1: estimator check on the real outcomes ====\n")
fj <- fit_fast(tab$y, seq_len(nrow(tab)), sds$joint)
chk <- merge(data.table(batter = bat_ids, s_fast = fj$s, a_fast = fj$a), fits$joint$re, by = "batter")
cat(sprintf("joint fit: cor(s_fast, s_08f) = %.4f, cor(a_fast, a_08f) = %.4f, slope b1 %.3f vs %.3f\n",
            chk[, cor(s_fast, s_i)], chk[, cor(a_fast, a_i)], fj$b1, fits$joint$b1))
stopifnot(chk[, cor(s_fast, s_i)] > 0.97)
obs <- stats(tab$y)
print(round(obs, 4))

# ---- Part 2: null worlds ------------------------------------------------------------
cat("\n==== Part 2:", B, "null worlds (equal slopes) ====\n")
a_null <- fits$joint$re[match(bat_ids, batter), a_i]; a_null[is.na(a_null)] <- 0
p_null <- plogis(tab$eta_G + fits$joint$b0 + a_null[tab$bi] + fits$joint$b1 * tab$sscore_c)
t0 <- Sys.time()
sim <- mclapply(seq_len(B), function(b) { set.seed(10000 + b); stats(as.numeric(runif(length(p_null)) < p_null)) },
                mc.cores = CORES)
ok <- sapply(sim, is.numeric)
if (!all(ok)) cat(sum(!ok), "replicates failed\n")
S <- do.call(rbind, sim[ok])
cat("took", round(as.numeric(difftime(Sys.time(), t0, units = "mins"))), "min,", nrow(S), "replicates\n")

keep <- setdiff(colnames(S), c("n_mech", "n_retest"))
out <- rbindlist(lapply(keep, function(k) {
  v <- S[, k]
  data.table(stat = k, observed = obs[[k]], null_mean = mean(v), null_sd = sd(v),
             null_lo = quantile(v, .025), null_hi = quantile(v, .975),
             z_vs_null = (obs[[k]] - mean(v)) / sd(v),
             p_two_sided = (1 + sum(abs(v - mean(v)) >= abs(obs[[k]] - mean(v)))) / (1 + length(v)))
}))
num <- setdiff(names(out), "stat")
print(copy(out)[, (num) := lapply(.SD, round, 4), .SDcols = num])
cat("\nnull_mean far from 0 = mechanical correlation built into the pipeline;",
    "\nz_vs_null = how far the observed value sits from what the pipeline produces with no real s_i.\n")
if (!SMOKE) fwrite(out, "output/tables/audit_si_null.csv")
cat("Done.\n")
