# 08g: s_i stage 2 - mechanism partials and exposure decomposition (swing).
# Two questions about the 08f batter multipliers s_i:
# (1) Mechanism, done right: raw correlations of s_i with tau and chase are
#     confounded (tau and chase correlate 0.4). Partial correlations + artifact
#     checks (tau-mismatch attenuation, sample size, score variance, prob
#     ceiling), written to a CSV so the chat analysis is reproducible.
# (2) Exposure decomposition (selection bias check): is a batter's s_i related
#     to HOW he is pitched? Exposure E_i = mean sequence intensity faced, in
#     two measures: sscore (model score) and tunnel_in to the previous pitch
#     (geometric, less feedback from the batter's own behaviour; lower = more
#     tunneled). Each decomposes into pitcher habit H_i (leave-one-batter-out
#     mean of the pitchers he faced - quasi-exogenous, set by the schedule)
#     and targeting T_i = E_i - H_i (what pitchers do to HIM specifically).
#     cor(s_i, T_i) != 0 means pitchers already pitch susceptible batters
#     differently - both a finding and a warning for s_i interpretation.
# No bam fits; runs in ~10 min. Input: models/sseq/tab_swing.rds + 08f tables.
# Output: output/tables/si_mechanism.csv, si_exposure.csv

library(data.table)
source("R/trajectory.R")
source("R/swing_features.R")
source("R/sequence_features.R")

tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
KEY <- c("game_pk", "at_bat_number", "pitch_number")
N_PERM <- 2000
set.seed(2023)

tab <- readRDS("models/sseq/tab_swing.rds")
d <- readRDS("data/processed/pitches.rds")
d <- setalloccol(d)
setorder(d, game_pk, at_bat_number, pitch_number)
add_prev_relation(d, tau_seq)
tab[d[, c(KEY, "pitcher", "tunnel_in", "has_prev"), with = FALSE], on = KEY,
    `:=`(pitcher = i.pitcher, tunnel_in = i.tunnel_in, has_prev = i.has_prev)]
rm(d); invisible(gc())

bt <- fread("output/tables/seq_suscept_batters_swing.csv")
ch <- readRDS("models/sseq/chase.rds")
tt <- fread("output/tables/batter_tau_pooled.csv")

# ---- (1) mechanism partials ----
sw <- tab[, .(swr = mean(y), sdss = sd(sscore), ext = mean(abs(plogis(eta_G) - 0.5)),
              N = .N), by = batter]
m <- Reduce(function(a, b) merge(a, b, by = "batter"),
            list(bt, ch[, .(batter, chase_lgt)], tt[, .(batter, tau_bar)], sw))
m <- m[n23 + n24 >= 1000 & !is.na(tau_bar)]
m[, `:=`(logN = log(N), adist = abs(tau_bar - tau_seq))]
cat("mechanism sample:", nrow(m), "batters\n")

pcor <- function(y, x, z) {
  dd <- as.data.frame(m)
  ry <- resid(lm(reformulate(z, y), dd)); rx <- resid(lm(reformulate(z, x), dd))
  ct <- cor.test(ry, rx)
  data.table(y, x, controls = paste(z, collapse = "+"),
             r = unname(ct$estimate), p = ct$p.value, n = nrow(m))
}
rcor <- function(x) {
  ct <- cor.test(m$s_joint, m[[x]])
  data.table(y = "s_joint", x, controls = "",
             r = unname(ct$estimate), p = ct$p.value, n = nrow(m))
}
mech <- rbind(
  rcor("tau_bar"), rcor("chase_lgt"), rcor("swr"), rcor("logN"),
  rcor("sdss"), rcor("ext"), rcor("adist"),
  pcor("s_joint", "tau_bar",   c("chase_lgt", "logN")),
  pcor("s_joint", "chase_lgt", c("tau_bar", "logN")),
  pcor("s_joint", "chase_lgt", c("swr", "tau_bar", "logN")),
  pcor("s_joint", "swr",       c("chase_lgt", "tau_bar", "logN")),
  pcor("s_joint", "adist",     c("tau_bar", "logN")))
fwrite(mech, "output/tables/si_mechanism.csv")
cat("\n==== mechanism (raw then partial) ====\n"); print(mech)

# ---- (2) exposure decomposition, leave-one-batter-out ----
expo_decomp <- function(v, sub) {
  s <- sub[, .(key = get(v), batter, pitcher)]
  pit <- s[, .(S = sum(key), n = .N), by = pitcher]
  pb  <- s[, .(Sbi = sum(key), nbi = .N), by = .(pitcher, batter)]
  pb  <- pit[pb, on = "pitcher"]
  pb[, habit := (S - Sbi) / (n - nbi)]            # leave-one-batter-out
  pb <- pb[n > nbi]                                # pitcher must face others
  b <- pb[, .(E = sum(Sbi) / sum(nbi),             # what he actually saw
              H = weighted.mean(habit, nbi)), by = batter]
  b[, Tgt := E - H]
  b
}
ex_ss  <- expo_decomp("sscore", tab)
ex_tun <- expo_decomp("tunnel_in", tab[has_prev == 1 & !is.na(tunnel_in)])
setnames(ex_ss,  c("E", "H", "Tgt"), paste0(c("E", "H", "T"), "_ss"))
setnames(ex_tun, c("E", "H", "Tgt"), paste0(c("E", "H", "T"), "_tun"))
me <- Reduce(function(a, b) merge(a, b, by = "batter"), list(m, ex_ss, ex_tun))

perm_p <- function(x, y) {
  r0 <- cor(x, y); mean(abs(replicate(N_PERM, cor(x, sample(y)))) >= abs(r0))
}
rows <- list()
for (v in c("E_ss", "H_ss", "T_ss", "E_tun", "H_tun", "T_tun")) {
  rows[[v]] <- data.table(var = v, r_s = cor(me$s_joint, me[[v]]),
                          perm_p = perm_p(me$s_joint, me[[v]]),
                          r_chase = cor(me$chase_lgt, me[[v]]), n = nrow(me))
}
expo <- rbindlist(rows)
fwrite(expo, "output/tables/si_exposure.csv")
cat("\n==== exposure vs s_i (and vs chase for reference) ====\n"); print(expo)
cat("\nE = faced, H = pitcher habit (LOBO), T = targeting residual.",
    "\ntunnel_in: LOWER = more tunneled diet, so negative r means",
    "susceptible batters see MORE tunneling.\n")
cat("Done.\n")
