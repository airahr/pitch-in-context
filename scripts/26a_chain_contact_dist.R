# 26a_chain_contact_dist.R
# What: swap the in-play value of the thin run-value chain (20b) for the stage-4 second-pass form (25a):
#   predict exit speed and launch angle from pre-swing information, then
#   dre ~ te(ev_hat, la_hat) + s(direct prediction), second stage fit on 2023 out-of-fold predictions.
#   Compare the in-play value model and the whole chain on 2024 realized delta_run_exp.
# Why: 25a showed the route through (ev, la) beats the direct mean for xwOBAcon; does it matter for the chain?
# Status: scaffolding (stage 4-5 thin slice). Never use it to choose upstream specs.
# Time: about 30-40 minutes (6 new gaussian bam fits, cached in models/contact_thin/dist_*.rds).
# Output: output/tables/chain_contact_dist{,_deciles}.csv
# ---- everything down to the reward merge is 10a verbatim (cached) ----
library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R")
source("R/swing_features.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
dir.create("models/contact_thin", showWarnings = FALSE, recursive = TRUE)
KEY <- c("game_pk", "at_bat_number", "pitch_number")
CORES <- 4

cache <- function(f, builder) {
  if (file.exists(f)) return(readRDS(f))
  x <- builder(); saveRDS(x, f); x
}

## ---- 데이터 ----------------------------------------------------------------
d <- readRDS("data/processed/pitches.rds")
cv <- readRDS("data/processed/contact_values_2023_2024.rds")

m <- prepare_swing_data(d, stage = "swing", ref_year = 2023)
m <- prepare_swing_features(m)
rm(d); invisible(gc())
cv[, delta_run_exp := NULL]
m <- merge(m, cv, by = KEY, all.x = TRUE)
if (SMOKE) { set.seed(10); m <- m[game_pk %in% sample(unique(game_pk), 300)] }

# 얇은 슬라이스의 분할: 2023 = train, 2024 = score (모델 선택 없음)
m[, tr := game_year == 2023]

# 결과 라벨 (스윙 프레임 기준)
m[, out5 := fcase(is_swing & is_whiff, "whiff",
                  is_swing & is_foul, "foul",
                  is_swing & is_inplay, "inplay",
                  !is_swing & is_called_strike, "cs",
                  default = "ball")]
m[, contacted := is_swing & !is_whiff]

## ---- 단계 5(얇음): 가치표 --------------------------------------------------
# (결과 x 카운트) 평균 dre - dre가 카운트 전이·타석 종료를 이미 가격화한다.
ov <- m[tr == TRUE & !is.na(delta_run_exp),
        .(r = mean(delta_run_exp), n = .N), by = .(out5, balls, strikes)]
fwrite(ov, "output/tables/contact_thin_outcome_values.csv")

# 참고용 V(카운트): 그 카운트에서 타석 끝까지의 dre 누적합 평균
va <- m[!is.na(delta_run_exp)][order(game_pk, at_bat_number, pitch_number)]
va[, cum_before := cumsum(delta_run_exp) - delta_run_exp, by = .(game_pk, at_bat_number)]
va[, fut := rev(cumsum(rev(delta_run_exp))), by = .(game_pk, at_bat_number)]
cnt_v <- va[tr == TRUE, .(V = mean(cum_before), martingale_chk = mean(fut), n = .N),
            by = .(balls, strikes)][order(balls, strikes)]
fwrite(cnt_v, "output/tables/contact_thin_count_values.csv")
cat("V(count) = 0-0 대비 도달 가치; martingale_chk는 0 근처여야 정상:\n"); print(cnt_v)
rm(va); invisible(gc())

## ---- 단계 4 적합 (얇음: baseline 피처만) ------------------------------------
f_thin <- function(resp) as.formula(paste(resp, "~ count_state + pitch_type +
  s(release_speed, k = 10) + te(pfx_x_arm, pfx_z, k = c(6, 6)) +
  te(plate_x, plate_z_norm, k = c(10, 10)) +
  s(batter, bs = 're') + s(pitcher, bs = 're')"))

# 4a. P(파울 | 컨택)
mc <- m[contacted == TRUE]
mc[, y := as.integer(is_foul)]
foul <- cache("models/contact_thin/foul_eta.rds", function() {
  fit_by_group(mc, f_thin("y"), mc$tr, rep(TRUE, nrow(mc)), CORES,
               save_prefix = if (SMOKE) NULL else "models/contact_thin/foul",
               re_vars = c("batter", "pitcher"))
})
mc[, p_foul := plogis(foul)]
ll_f <- mc[tr == FALSE, log_loss(y, pmin(pmax(p_foul, 1e-6), 1 - 1e-6))]
cb <- mc[tr == TRUE, .(p0 = mean(y)), by = count_state]
mc <- merge(mc, cb, by = "count_state", all.x = TRUE)
ll_f0 <- mc[tr == FALSE, log_loss(y, p0)]
cat(sprintf("foul|contact 2024: thin %.5f vs count-only %.5f\n", ll_f, ll_f0))

# 4b. 인플레이 가치: gaussian 두 타깃 (단일 bam, RE 포함)
mi <- m[out5 == "inplay" & !is.na(delta_run_exp)]
fit_val <- function(resp, file) {
  cache(file, function() {
    fit <- bam(f_thin(resp), data = droplevels(mi[tr == TRUE]), discrete = TRUE, nthreads = 2)
    eta <- predict_with_unseen(fit, mi[tr == TRUE], mi, c("batter", "pitcher"), type = "link")
    if (!SMOKE) saveRDS(fit, sub("_eta", "_fit", file))
    eta
  })
}
mi[, v_dre  := fit_val("delta_run_exp", "models/contact_thin/value_dre_eta.rds")]
has_xw <- !is.na(mi$estimated_woba_using_speedangle)
mi2 <- mi[has_xw]
mi2[, v_xw := fit_val("estimated_woba_using_speedangle",
                      "models/contact_thin/value_xw_eta.rds")[has_xw]]

sc <- function(y, p) mean((y - p)^2)
val_rows <- rbindlist(list(
  data.table(target = "delta_run_exp", what = "thin model",
             mse = mi[tr == FALSE, sc(delta_run_exp, v_dre)]),
  data.table(target = "delta_run_exp", what = "train mean",
             mse = mi[tr == FALSE, sc(delta_run_exp, mi[tr == TRUE, mean(delta_run_exp)])]),
  data.table(target = "woba_value (실현)", what = "thin xwOBAcon model",
             mse = mi2[tr == FALSE & !is.na(woba_value), sc(woba_value, v_xw)]),
  data.table(target = "woba_value (실현)", what = "오라클 상한(실제 타구 EV·LA를 본 Savant xwOBAcon)",
             mse = mi2[tr == FALSE & !is.na(woba_value),
                       sc(woba_value, estimated_woba_using_speedangle)]),
  data.table(target = "woba_value (실현)", what = "train mean",
             mse = mi2[tr == FALSE & !is.na(woba_value), sc(woba_value, mi2[tr == TRUE, mean(woba_value, na.rm = TRUE)])])
))
print(val_rows)
fwrite(val_rows, "output/tables/contact_thin_value.csv")

# calibration: dre 모델 십분위
calib <- mi[tr == FALSE][, dec := cut(v_dre, quantile(v_dre, 0:10 / 10), include.lowest = TRUE, labels = FALSE)][
  , .(pred = mean(v_dre), real = mean(delta_run_exp), n = .N), by = dec][order(dec)]
print(calib)
fwrite(calib, "output/tables/contact_thin_value_calib.csv")
fwrite(data.table(what = c("thin", "count-only"), ll_2024 = c(ll_f, ll_f0)),
       "output/tables/contact_thin_foul.csv")

## ---- 반사실 가지 확률 (얇은 whiff|swing 모델) --------------------------------
ms <- m[is_swing == TRUE]
ms[, y := as.integer(is_whiff)]
wh <- cache("models/contact_thin/whiff_eta.rds", function() {
  fit_by_group(ms, f_thin("y"), ms$tr, rep(TRUE, nrow(ms)), CORES,
               re_vars = c("batter", "pitcher"))
})
ms[, p_whiff := plogis(wh)]

## ---- 합성: 투구 기대 run value ----------------------------------------------
# 가지 확률을 전 투구로 확장: 컨택 모델들은 스윙 프레임 피처만 쓰므로 전 행 예측 가능.
# (스윙 안 한 공에 대한 whiff/foul/value는 외삽 - scaffolding 한계)
pred_all <- function(prefix, dat) {
  groups <- sort(unique(dat$hand_group))
  out <- rep(NA_real_, nrow(dat))
  for (g in groups) {
    f <- sprintf("models/contact_thin/%s_%s.rds", prefix, g)
    if (!file.exists(f)) next
    fit <- readRDS(f)
    idx <- which(dat$hand_group == g)
    tr_g <- droplevels(mc[tr == TRUE & hand_group == g])
    out[idx] <- predict_with_unseen(fit, tr_g, dat[idx], c("batter", "pitcher"), type = "link")
    rm(fit); invisible(gc())
  }
  out
}

te24 <- m[tr == FALSE]
if (!SMOKE) {
  te24[, p_foul_all := plogis(pred_all("foul", te24))]
} else te24[, p_foul_all := mean(mc$y)]

# whiff eta는 ms(스윙 행)에서만 캐시됨 - 전 행 확장은 같은 식 재적합이 필요해
# 얇은 슬라이스에서는 스윙 행 값 + 비스윙 행은 (카운트 x 구종) 평균으로 메운다.
te24 <- merge(te24, ms[, c(KEY, "p_whiff"), with = FALSE], by = KEY, all.x = TRUE)
wh_tab <- ms[tr == TRUE, .(pw = mean(y)), by = .(count_state, pitch_type)]
te24 <- merge(te24, wh_tab, by = c("count_state", "pitch_type"), all.x = TRUE)
te24[is.na(p_whiff), p_whiff := pw][is.na(p_whiff), p_whiff := ms[tr == TRUE, mean(y)]]

# 인플레이 가치 전 행: value_dre fit 하나로 예측
if (!SMOKE && file.exists("models/contact_thin/value_dre_fit.rds")) {
  vf <- readRDS("models/contact_thin/value_dre_fit.rds")
  te24[, v_in := predict_with_unseen(vf, droplevels(mi[tr == TRUE]), te24,
                                     c("batter", "pitcher"), type = "link")]
  rm(vf); invisible(gc())
} else te24[, v_in := mi[tr == TRUE, mean(delta_run_exp)]]

## ---- stage 4 second pass: in-play value through predicted (ev, la) ----
raw <- rbindlist(lapply(2023:2024, function(yr) fread(sprintf("data/raw/stats_%d.csv", yr),
         select = c(KEY, "game_type", "launch_speed", "launch_angle"))))[game_type == "R"][, game_type := NULL]
setnames(raw, c("launch_speed", "launch_angle"), c("ev", "la"))
mi <- merge(mi, unique(raw, by = KEY), by = KEY, all.x = TRUE); rm(raw)
mt <- droplevels(mi[tr == TRUE & !is.na(ev) & !is.na(la)])
set.seed(26); g <- unique(mt$game_pk); mt[, fold := fifelse(game_pk %in% sample(g, length(g) %/% 2), 1L, 2L)]
dist <- cache(sprintf("models/contact_thin/dist_preds%s.rds", if (SMOKE) "_smoke" else ""), function() {
  out <- list()
  for (tg in c("ev", "la", "delta_run_exp")) {
    oof <- rep(NA_real_, nrow(mt))
    for (k in 1:2) {
      a <- droplevels(mt[fold != k])
      f <- bam(f_thin(tg), data = a, discrete = TRUE, nthreads = 2)
      oof[mt$fold == k] <- predict_with_unseen(f, a, mt[fold == k], c("batter", "pitcher"), type = "link")
    }
    out[[paste0("oof_", tg)]] <- oof
    if (tg != "delta_run_exp") {
      f <- bam(f_thin(tg), data = mt, discrete = TRUE, nthreads = 2)
      out[[paste0("in_", tg)]]  <- predict_with_unseen(f, mt, mi, c("batter", "pitcher"), type = "link")
      out[[paste0("all_", tg)]] <- predict_with_unseen(f, mt, te24, c("batter", "pitcher"), type = "link")
    }
    cat("fitted", tg, "\n")
  }
  out
})
mt[, `:=`(eh = dist$oof_ev, lh = dist$oof_la, dh = dist$oof_delta_run_exp)]
s2 <- bam(delta_run_exp ~ te(eh, lh, k = c(8, 8)) + s(dh, k = 8), data = mt, discrete = TRUE)
print(summary(s2)$s.table)
mi[, `:=`(eh = dist$in_ev, lh = dist$in_la, dh = v_dre)]
mi[, v_dist := as.numeric(predict(s2, mi))]
r2f <- function(y, p) 1 - mean((y - p)^2) / var(y)
it <- mi[tr == FALSE]
cat(sprintf("in play 2024 (n %d): R2 of ev %.4f | la %.4f | dre direct %.5f | dre through (ev, la) %.5f\n", nrow(it),
    it[!is.na(ev), r2f(ev, eh)], it[!is.na(la), r2f(la, lh)], r2f(it$delta_run_exp, it$v_dre), r2f(it$delta_run_exp, it$v_dist)))
dvi <- (it$delta_run_exp - it$v_dist)^2 - (it$delta_run_exp - it$v_dre)^2
pg <- function(dv, bat, pit, B = 2000) { set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975)) }
ci_i <- pg(dvi, it$batter, it$pitcher)
cat(sprintf("in play 2024 mse, through (ev, la) vs direct: %.6f [twoway %.6f, %.6f]\n", mean(dvi), ci_i[1], ci_i[2]))
dec <- rbind(
  it[, .(model = "direct", dec = cut(v_dre, quantile(v_dre, 0:10 / 10), include.lowest = TRUE, labels = FALSE), p = v_dre, y = delta_run_exp)],
  it[, .(model = "through_ev_la", dec = cut(v_dist, quantile(v_dist, 0:10 / 10), include.lowest = TRUE, labels = FALSE), p = v_dist, y = delta_run_exp)])[
  , .(pred = mean(p), real = mean(y), n = .N), by = .(model, dec)][order(model, dec)]
print(dcast(dec, dec ~ model, value.var = c("pred", "real")))
fwrite(dec, "output/tables/chain_contact_dist_deciles.csv")
te24[, `:=`(eh = dist$all_ev, lh = dist$all_la, dh = v_in)]
te24[, v_in2 := as.numeric(predict(s2, te24))]

# 테이크 가지: P(콜스트|테이크) - 심판 기억 baseline eta (2023+2024 take 표본)
tk <- readRDS("data/processed/take_baseline_ump_eta.rds")
etac <- intersect(c("eta_best", "eta", "eta_ump"), names(tk))[1]
if (is.na(etac)) etac <- setdiff(names(tk), KEY)[1]
te24 <- merge(te24, tk[, c(KEY, etac), with = FALSE], by = KEY, all.x = TRUE)
te24[, p_cs := plogis(get(etac))]
cs_tab <- m[tr == TRUE & !is_swing, .(pc = mean(is_called_strike)), by = count_state]
te24 <- merge(te24, cs_tab, by = "count_state", all.x = TRUE)
te24[is.na(p_cs), p_cs := pc]

# 결과 보상 r(out, count) 머지
for (o in c("whiff", "foul", "cs", "ball")) {
  te24 <- merge(te24, ov[out5 == o, .(balls, strikes, r = r)], by = c("balls", "strikes"),
                all.x = TRUE, suffixes = c("", paste0("_", o)))
  setnames(te24, "r", paste0("r_", o))
}

## ---- current stack: P(swing) and P(whiff | swing) with and without sequence ----
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
ts <- readRDS("models/champion/final_tab_swing_r5.rds")[split == "test"]
sw <- ts[, c(KEY), with = FALSE]
set(sw, j = "ps_old_base", value = plogis(ts$eta_G_old))
set(sw, j = "ps_old_seq",  value = plogis(ts$eta_champ_old))
set(sw, j = "ps_base",     value = plogis(ts$eta_G))
set(sw, j = "ps_seq",      value = plogis(ts$eta_champ))
rm(ts); invisible(gc())
tw <- readRDS("models/champion/final_tab_whiff_r3.rds")[split == "test"]
wf <- tw[, c(KEY), with = FALSE]
set(wf, j = "pw_base", value = plogis(tw$eta_G))
set(wf, j = "pw_seq",  value = plogis(tw$eta_champ))
rm(tw); invisible(gc())
x <- merge(te24, sw, by = KEY)
x <- merge(x, wf, by = KEY, all.x = TRUE)
# rows that were not swung keep the thin fill-in for P(whiff | swing) in both versions
x[is.na(pw_base), pw_base := p_whiff][is.na(pw_seq), pw_seq := p_whiff]
x <- x[!is.na(delta_run_exp) & !is.na(p_cs) & !is.na(v_in) & !is.na(v_in2) & !is.na(p_foul_all)]

chain <- function(psw, pwh, v) {
  psw * (pwh * x$r_whiff + (1 - pwh) * (x$p_foul_all * x$r_foul + (1 - x$p_foul_all) * v)) +
  (1 - psw) * (x$p_cs * x$r_cs + (1 - x$p_cs) * x$r_ball)
}
ev <- list(
  base      = chain(x$ps_base, x$pw_base, x$v_in),
  seq       = chain(x$ps_seq,  x$pw_seq,  x$v_in),
  base_dist = chain(x$ps_base, x$pw_base, x$v_in2),
  seq_dist  = chain(x$ps_seq,  x$pw_seq,  x$v_in2))
yv <- x$delta_run_exp
se <- lapply(ev, function(p) (yv - p)^2)
res <- data.table(what = names(ev), mse = sapply(se, mean), n = nrow(x))
print(res)
cmp <- function(a, b) {
  dv <- se[[a]] - se[[b]]; ci <- pigeon_ci(dv, x$batter, x$pitcher)
  data.table(new = a, old = b, diff = mean(dv), lo = ci[1], hi = ci[2])
}
gains <- rbind(cmp("seq", "base"), cmp("seq_dist", "seq"), cmp("seq_dist", "base_dist"))
print(gains)
cat(sprintf("sd of the in-play value over all 2024 pitches: direct %.4f | through (ev, la) %.4f | correlation %.3f\n",
    sd(x$v_in), sd(x$v_in2), cor(x$v_in, x$v_in2)))
cat(sprintf("sd of expected run value of a pitch: %.4f -> %.4f | sd of the sequence shift: %.4f -> %.4f\n",
    sd(ev$seq), sd(ev$seq_dist), sd(ev$seq - ev$base), sd(ev$seq_dist - ev$base_dist)))
if (!SMOKE) fwrite(merge(res, gains, by.x = "what", by.y = "new", all = TRUE), "output/tables/chain_contact_dist.csv")
cat("\nDone.\n")
