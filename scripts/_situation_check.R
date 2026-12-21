suppressMessages({library(data.table); library(mgcv)})
source("R/evaluation.R")
K <- c("game_pk","at_bat_number","pitch_number")
tok <- fread("data/processed/nn_probe/pitches.csv", select = c(K,"outs","on1","on2","on3","score_diff","inning","bottom","px","pzn"))
pig <- function(dv, bat, pit, B = 1000) { set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl),1)[bl]*rpois(max(pl),1)[pl]; sum(w*dv)/sum(w) }), c(.025,.975)) }
llv <- function(y, e) log1p(exp(e)) - y*e
for (stage in c("swing","whiff")) {
  t <- merge(fread(sprintf("data/processed/nn_probe/target_%s.csv", stage)), tok, by = K)
  t[, `:=`(outs_f = factor(outs), sd = pmin(pmax(score_diff,-6),6), inn = pmin(inning,10),
           risp = as.integer(on2 == 1 | on3 == 1), empty = as.integer(on1+on2+on3 == 0),
           oz = as.integer(abs(px) > 10 | pzn < 0 | pzn > 1))]
  tr <- t[split != "test"]; te <- t[split == "test"]
  F <- list(
    main = y ~ outs_f + on1 + on2 + on3 + s(sd, k = 6) + s(inn, k = 6) + bottom + offset(eta_champ),
    by_zone = y ~ oz * (outs_f + on1 + on2 + on3 + bottom) + s(sd, by = factor(oz), k = 6) + s(inn, by = factor(oz), k = 6) + offset(eta_champ))
  for (nm in names(F)) {
    fit <- bam(F[[nm]], family = binomial, data = tr, discrete = TRUE)
    dv <- llv(te$y, as.numeric(predict(fit, te, type = "link"))) - llv(te$y, te$eta_champ)
    ci <- pig(dv, te$batter, te$pitcher)
    cat(sprintf("%s | %s: 2024 diff %.7f | twoway [%.7f, %.7f]\n", stage, nm, mean(dv), ci[1], ci[2]))
    if (nm == "by_zone") { print(round(summary(fit)$p.table[, c(1,3)], 3)); print(round(summary(fit)$s.table[, c(1,3)], 1)) }
  }
}
