# _fig_decision_boundary.R
# 판단 시점(커밋 거리 28.75ft) 투영 위치에서 본 스윙 결정 경계면이 시즌에
# 따라 어떻게 변하는지, 모델 없이(비닝만) 그린다. 2021~2026 여섯 시즌.
#  - 시즌 x two_strikes별 투영 위치 스윙률 지도 + 50% 등고선
#  - 존 가장자리 signed 거리 띠 곡선과 전이 폭(스윙률 75%->25% 구간, 인치)
#  - 방어 스윙 지표: 플레이트 가장자리 +-2인치 띠 x 2스트라이크 스윙률
# 적합 없음. 몇 분이면 끝난다. 그림 decision_boundary_seasons.png,
# 표 decision_boundary_bands.csv / decision_boundary_summary.csv.

library(data.table)
source("R/trajectory.R")
source("R/swing_data.R")

D_COMMIT <- 28.75
HW <- 17 / 24   # 존 반폭(ft). 시즌 비교에는 고정 정의면 충분하다.

season_files <- c(
  "data/processed/pitches_2021_2022.rds",
  "data/processed/pitches.rds",
  "data/processed/pitches_2025_2026.rds"
)

grab <- function(f) {
  cat("reading", f, "\n")
  d <- readRDS(f)
  m <- prepare_swing_data(d, stage = "swing", ref_year = min(d$game_year))
  rm(d); invisible(gc())
  if (!"y" %in% names(m)) m[, y := as.integer(is_swing)]
  if (!"two_strikes" %in% names(m)) m[, two_strikes := strikes == 2]
  m[, ts := strikes == 2]
  tau_v <- pmax(m$t_plate - time_to_y(PLATE_PLANES[["front"]] + D_COMMIT, m$vy0, m$ay), 0)
  add_projected_location(m, tau_v)
  m[, x_in := fifelse(stand == "R", -proj_x, proj_x) * 12]   # + = 몸쪽, 인치
  m[, zn := proj_z_norm]
  m[, dxo := (abs(proj_x) - HW) * 12]
  m[, dzo := pmax(sz_bot - proj_z, proj_z - sz_top) * 12]
  m[, d_edge := fifelse(dxo > 0 | dzo > 0,
                        sqrt(pmax(dxo, 0)^2 + pmax(dzo, 0)^2),
                        pmax(dxo, dzo))]
  m[, pdxo := (abs(plate_x) - HW) * 12]
  m[, pdzo := pmax(sz_bot - plate_z, plate_z - sz_top) * 12]
  m[, pd_edge := fifelse(pdxo > 0 | pdzo > 0,
                         sqrt(pmax(pdxo, 0)^2 + pmax(pdzo, 0)^2),
                         pmax(pdxo, pdzo))]
  out <- m[!is.na(d_edge) & !is.na(x_in) & !is.na(zn),
           .(game_year, ts, y, x_in, zn, d_edge, pd_edge)]
  rm(m); invisible(gc())
  out
}

tab <- rbindlist(lapply(season_files, grab))
cat("rows:", nrow(tab), "\n")
print(tab[, .N, by = .(game_year, ts)][order(game_year, ts)])

years <- sort(unique(tab$game_year))

## ---- 1. 투영 위치 지도 + 50% 등고선 ----------------------------------------
XB <- seq(-16, 16, 2)          # x_in 2인치 칸
ZB <- seq(-0.4, 1.4, 0.1)      # 존 정규화 높이 칸
MIN_N <- 150

grid_rate <- function(sub) {
  g <- sub[x_in >= min(XB) & x_in <= max(XB) & zn >= min(ZB) & zn <= max(ZB),
           .(r = mean(y), n = .N),
           by = .(xb = cut(x_in, XB, labels = FALSE, include.lowest = TRUE),
                  zb = cut(zn, ZB, labels = FALSE, include.lowest = TRUE))]
  M <- matrix(NA_real_, length(XB) - 1, length(ZB) - 1)
  M[cbind(g$xb, g$zb)] <- fifelse(g$n >= MIN_N, g$r, NA_real_)
  # 등고선용으로 빈 칸을 이웃 평균으로 한 번 메운다(지도 색에는 안 쓴다)
  Mf <- M
  for (i in seq_len(nrow(M))) for (j in seq_len(ncol(M))) if (is.na(M[i, j])) {
    nb <- c(if (i > 1) M[i - 1, j], if (i < nrow(M)) M[i + 1, j],
            if (j > 1) M[i, j - 1], if (j < ncol(M)) M[i, j + 1])
    if (any(!is.na(nb))) Mf[i, j] <- mean(nb, na.rm = TRUE)
  }
  list(M = M, Mf = Mf)
}

xc <- head(XB, -1) + diff(XB) / 2
zc <- head(ZB, -1) + diff(ZB) / 2
pal <- colorRampPalette(c("#f7fbff", "#fee391", "#d7301f"))(64)

cl50 <- function(Mf) contourLines(xc, zc, Mf, levels = 0.5)

png("output/figures/decision_boundary_seasons.png", 1800, 1150, res = 120)
par(mfrow = c(2, 3), family = "AppleGothic", mar = c(4, 4, 3, 1))

draw_map <- function(yr, tsv) {
  gr <- grid_rate(tab[game_year == yr & ts == tsv])
  image(xc, zc, gr$M, zlim = c(0, 1), col = pal,
        xlab = "투영 x (인치, + = 몸쪽)", ylab = "투영 높이 (존 정규화)",
        main = sprintf("%d %s스트라이크: P(스윙)", yr, if (tsv) "2" else "0-1"))
  for (cl in cl50(gr$Mf)) lines(cl$x, cl$y, lwd = 2.5)
  rect(-HW * 12, 0, HW * 12, 1, border = "gray30", lty = 2)
}

draw_overlay <- function(tsv) {
  plot(NA, xlim = range(xc), ylim = range(zc),
       xlab = "투영 x (인치, + = 몸쪽)", ylab = "투영 높이 (존 정규화)",
       main = sprintf("50%% 등고선 겹침 (%s스트라이크)", if (tsv) "2" else "0-1"))
  cols <- c(rep("gray70", length(years) - 2), "#2166ac", "#d7301f")
  names(cols) <- as.character(years)
  for (yr in years) {
    gr <- grid_rate(tab[game_year == yr & ts == tsv])
    for (cl in cl50(gr$Mf)) lines(cl$x, cl$y, lwd = if (yr >= 2025) 2.5 else 1.3,
                                  col = cols[as.character(yr)])
  }
  rect(-HW * 12, 0, HW * 12, 1, border = "gray30", lty = 2)
  legend("topright", legend = years, col = cols, lwd = c(rep(1.3, 4), 2.5, 2.5),
         bty = "n", cex = 0.85)
}

draw_map(2025, TRUE)
draw_map(2026, TRUE)
draw_overlay(TRUE)

## ---- 2. 존 가장자리 띠 곡선 ------------------------------------------------
BB <- seq(-6, 9, 0.5)
bands <- tab[d_edge >= min(BB) & d_edge <= max(BB),
             .(r = mean(y), n = .N),
             by = .(game_year, ts, b = cut(d_edge, BB, labels = FALSE))]
bands <- bands[n >= 200][, bc := BB[b] + 0.25]

draw_bands <- function(tsv) {
  plot(NA, xlim = range(BB), ylim = c(0, 1),
       xlab = "존 가장자리까지 signed 거리 (인치, 투영 기준, +=밖)", ylab = "P(스윙)",
       main = sprintf("경계 전이 곡선 (%s스트라이크)", if (tsv) "2" else "0-1"))
  cols <- c(rep("gray70", length(years) - 2), "#2166ac", "#d7301f")
  names(cols) <- as.character(years)
  for (yr in years) {
    bb <- bands[game_year == yr & ts == tsv][order(bc)]
    lines(bb$bc, bb$r, lwd = if (yr >= 2025) 2.5 else 1.3, col = cols[as.character(yr)])
  }
  abline(v = 0, lty = 2, col = "gray40"); abline(h = 0.5, lty = 3, col = "gray40")
  legend("topright", legend = years, col = cols, lwd = c(rep(1.3, 4), 2.5, 2.5),
         bty = "n", cex = 0.85)
}

cross_at <- function(bb, level) {
  bb <- bb[order(bc)]
  i <- which(bb$r <= level)[1]
  if (is.na(i) || i == 1) return(NA_real_)
  x1 <- bb$bc[i - 1]; x2 <- bb$bc[i]; r1 <- bb$r[i - 1]; r2 <- bb$r[i]
  x1 + (r1 - level) / (r1 - r2) * (x2 - x1)
}

summ <- bands[, {
  bb <- .SD
  c75 <- cross_at(bb, 0.75); c50 <- cross_at(bb, 0.50); c25 <- cross_at(bb, 0.25)
  .(cross75 = c75, cross50 = c50, cross25 = c25, width = c25 - c75)
}, by = .(game_year, ts)]

## ---- 3. 방어 스윙: 플레이트 가장자리 띠 x 2스트라이크 ----------------------
defn <- tab[abs(pd_edge) <= 2 & ts == TRUE,
            .(swing_rate = mean(y), n = .N), by = game_year][order(game_year)]
summ <- merge(summ, defn[, .(game_year, ts = TRUE, edge2in_swing = swing_rate,
                             edge2in_n = n)],
              by = c("game_year", "ts"), all.x = TRUE)

draw_bands(TRUE)
draw_bands(FALSE)

plot(defn$game_year, defn$swing_rate, type = "b", pch = 19, lwd = 2,
     xlab = "시즌", ylab = "스윙률",
     main = "방어 스윙: 플레이트 가장자리 ±2인치 × 2스트라이크",
     ylim = range(defn$swing_rate) + c(-0.01, 0.01))
abline(v = 2025.5, lty = 2, col = "#d7301f")
text(2025.6, max(defn$swing_rate), "ABS", adj = 0, col = "#d7301f")

dev.off()

fwrite(bands[, .(game_year, ts, band_center = bc, n, swing_rate = r)],
       "output/tables/decision_boundary_bands.csv")
fwrite(summ[order(ts, game_year)], "output/tables/decision_boundary_summary.csv")
cat("\n==== 전이 요약 (cross50 = 50% 지점의 가장자리 밖 거리, width = 75->25% 폭, 인치) ====\n")
print(summ[order(ts, game_year)])
cat("\nDone.\n")
