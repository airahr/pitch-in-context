# 07a_redraw_from_tables.R
# Redraws figures from saved surface tables (no model fitting), with every
# figure's panels on shared axes cropped to the cells that have data:
#   final_surfaces_<stage>.png   from output/tables/final_surfaces_<stage>.csv (05c)
#   season_surfaces_<stage>.png  from output/tables/season_surfaces.csv (06b)

library(data.table)
source("R/sequence_features.R")
source("R/sequence_models.R")

for (st in c("swing", "whiff", "take")) {
  f <- sprintf("output/tables/final_surfaces_%s.csv", st)
  if (!file.exists(f)) { cat("missing", f, "\n"); next }
  g <- fread(f)
  plot_surfaces(g, sprintf("output/figures/final_surfaces_%s.png", st), st, SURFS, ncol = 5,
                lim = if (st == "take") 6 else 10)
  cat("redrawn final_surfaces_", st, "\n", sep = "")
}

surf <- fread("output/tables/season_surfaces.csv")
for (st in c("take", "swing", "whiff")) {
  sv <- switch(st, take = c("unn_cstr", "unn_ball", "nn_cstr", "pnn_cstr"),
               swing = c("nn_swung", "nn_cstr", "nn_ball", "pnn_swung"), whiff = c("nn_swung", "prev_whiff"))
  rr <- sort(unique(surf[stage == st, run]))
  gs <- list(); tt <- c()
  for (s in sv) for (rn in rr) {
    gs[[length(gs) + 1]] <- mask_cells(surf[stage == st & run == rn & surface == s])
    tt <- c(tt, paste(st, sub("_final", " (final call)", rn), "|", SURF_LABEL[s]))
  }
  plot_grid_list(gs, tt, sprintf("output/figures/season_surfaces_%s.png", st), ncol = length(rr),
                 lim = if (st == "take") 6 else 10, width = 520, height = 480)
  cat("redrawn season_surfaces_", st, "\n", sep = "")
}
cat("Done.\n")
