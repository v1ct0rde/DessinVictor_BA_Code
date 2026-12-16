# Appendix B (HonestDiD): sensitivity of the H1 event-study effects to violations of parallel trends
# (Rambachan & Roth 2023). Input: honestdid_es_beta.csv / honestdid_es_vcov.csv from 10_honestdid_export.py.
# Pre-periods 2018-2021, reference 2022, post-periods 2023-2025; coefficients in probability units.
#   relative magnitudes: Mbar = 0, 0.25, ..., 2 (post violation <= Mbar x largest consecutive pre-period change)
#   smoothness:          M = 0, 0.0025, ..., 0.02 (change in the slope of the differential trend per year)
#   targets: average 2024-25 effect and each post year
#   breakdown value: largest Mbar / M at which the robust 95% CI still excludes zero (Mbar by bisection, tol. 0.01)
# Outputs: 03_Results/03_Robustness_and_checks/honestdid_ci.csv, 01_Tables/Table_B4_honestdid.csv,
#          02_Figures/Figure_B2_honestdid_rm.png, Figure_B3_honestdid_sd.png
# Run from the repository root (needs R >= 4.3 with HonestDiD, highs, ggplot2):
#   Rscript 02_Code/03_Analysis/11_honestdid.R      (takes about 5 minutes)
suppressPackageStartupMessages({ library(HonestDiD); library(ggplot2) })
set.seed(261216)
RC <- "03_Results/03_Robustness_and_checks"; TAB <- "03_Results/01_Tables"; FIG <- "03_Results/02_Figures"
b <- read.csv(file.path(RC, "honestdid_es_beta.csv"))$beta
V <- as.matrix(read.csv(file.path(RC, "honestdid_es_vcov.csv"), row.names = 1))
nPre <- 4; nPost <- 3
targets <- list("Average 2024-25" = c(0, 0.5, 0.5), "2023" = c(1, 0, 0), "2024" = c(0, 1, 0), "2025" = c(0, 0, 1))
Mbar <- seq(0, 2, by = 0.25); M <- seq(0, 0.02, by = 0.0025)
excludes0 <- function(r) r$lb > 0 | r$ub < 0
rm_ci <- function(mb, l) createSensitivityResults_relativeMagnitudes(betahat = b, sigma = V, numPrePeriods = nPre,
                                                                     numPostPeriods = nPost, Mbarvec = mb, l_vec = l)

ci <- list(); brk <- list()
for (tg in names(targets)) {
  l <- targets[[tg]]
  orig <- constructOriginalCS(betahat = b, sigma = V, numPrePeriods = nPre, numPostPeriods = nPost, l_vec = l)
  rm <- rm_ci(Mbar, l)
  sd <- createSensitivityResults(betahat = b, sigma = V, numPrePeriods = nPre, numPostPeriods = nPost, Mvec = M, l_vec = l)
  ci[[tg]] <- rbind(data.frame(target = tg, restriction = "original", value = NA, lb = orig$lb, ub = orig$ub),
                    data.frame(target = tg, restriction = "relative magnitudes", value = rm$Mbar, lb = rm$lb, ub = rm$ub),
                    data.frame(target = tg, restriction = "smoothness", value = sd$M, lb = sd$lb, ub = sd$ub))
  ok <- excludes0(rm)
  if (!ok[1]) bd_rm <- 0 else if (all(ok)) bd_rm <- NA else {
    lo <- rm$Mbar[max(which(cumprod(ok) == 1))]; hi <- lo + 0.25
    while (hi - lo > 0.01) { mid <- (lo + hi) / 2; if (excludes0(rm_ci(mid, l))) lo <- mid else hi <- mid }
    bd_rm <- lo
  }
  okM <- excludes0(sd)
  bd_sd <- if (!okM[1]) 0 else sd$M[max(which(cumprod(okM) == 1))]
  brk[[tg]] <- data.frame(target = tg, breakdown_Mbar = round(bd_rm, 2), breakdown_M = bd_sd)
}
ci <- do.call(rbind, ci); brk <- do.call(rbind, brk)
write.csv(ci, file.path(RC, "honestdid_ci.csv"), row.names = FALSE)

# formatted table: average 2024-25 effect, CI in pp, plus breakdown values for all targets
fmt <- function(lb, ub) sprintf("[%.1f, %.1f]", 100 * lb, 100 * ub)
a <- ci[ci$target == "Average 2024-25", ]
tab <- data.frame(Restriction = c("Original (no restriction)", paste0("Relative magnitudes, Mbar = ", a$value[a$restriction == "relative magnitudes"]),
                                  paste0("Smoothness, M = ", a$value[a$restriction == "smoothness"])),
                  `Robust 95% CI (pp)` = fmt(a$lb, a$ub), check.names = FALSE)
write.csv(tab, file.path(TAB, "Table_B4_honestdid.csv"), row.names = FALSE)
write.csv(brk, file.path(TAB, "Table_B4_honestdid_breakdown.csv"), row.names = FALSE)

# figures in thesis style (Times New Roman, 16 x 9 cm, 300 dpi)
font <- "Times New Roman"; main <- "#1f5fa8"; grey <- "#7a7a7a"; ink <- "black"
theme_set(theme_classic(base_size = 11, base_family = font) +
  theme(axis.text = element_text(size = 10.5, colour = ink), axis.title = element_text(size = 11, colour = ink),
        axis.line = element_line(colour = ink, linewidth = 0.3), axis.ticks = element_line(colour = ink, linewidth = 0.3),
        panel.grid.major.y = element_line(colour = "#e3e3e3", linewidth = 0.3), panel.grid.minor = element_blank(),
        legend.position = "none", plot.background = element_rect(fill = "white", colour = NA),
        plot.margin = margin(6, 8, 4, 4)))
pp_lab <- function(v) ifelse(v == 0, "0", sprintf("%+g", v))
sens_plot <- function(kind, xlab, step, bd, fmt_x) {
  o <- a[a$restriction == "original", ]; d <- a[a$restriction == kind, ]
  x0 <- -step
  ggplot(d, aes(value)) +
    geom_hline(yintercept = 0, colour = grey, linetype = "longdash", linewidth = 0.5) +
    geom_vline(xintercept = bd, colour = ink, linetype = "dashed", linewidth = 0.35) +
    annotate("text", x = bd, y = Inf, label = paste0("Breakdown = ", fmt_x(bd)), hjust = -0.05, vjust = 1.4,
             family = font, size = 9 / .pt, colour = ink) +
    geom_errorbar(aes(ymin = 100 * lb, ymax = 100 * ub), width = step * 0.3, colour = main, linewidth = 0.5) +
    annotate("errorbar", x = x0, ymin = 100 * o$lb, ymax = 100 * o$ub, width = step * 0.3, colour = grey, linewidth = 0.5) +
    scale_x_continuous(breaks = c(x0, d$value), labels = c("Original", fmt_x(d$value))) +
    scale_y_continuous(labels = pp_lab) +
    labs(x = xlab, y = "Robust 95% CI, average\n2024–25 effect (pp)")
}
bdA <- brk[brk$target == "Average 2024-25", ]
p1 <- sens_plot("relative magnitudes", expression(bar(M)), 0.25, bdA$breakdown_Mbar, function(v) format(v, nsmall = 2))
p2 <- sens_plot("smoothness", "M (pp per year²)", 0.0025, bdA$breakdown_M, function(v) format(100 * v, nsmall = 2))
ggsave(file.path(FIG, "Figure_B2_honestdid_rm.png"), p1, width = 16, height = 9, units = "cm", dpi = 300, bg = "white")
ggsave(file.path(FIG, "Figure_B3_honestdid_sd.png"), p2, width = 16, height = 9, units = "cm", dpi = 300, bg = "white")
print(brk, row.names = FALSE)
