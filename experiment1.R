################################################################################
## Big Data Analytics (STATS 5016) - Project: Stochastic Optimization
## Experiment 1: Run the 7 Optimizers on the Synthetic Dataset (n = 1,000)
################################################################################

# ==============================================================================
# 1. SETUP & DATA PREPARATION
# ==============================================================================
# Load custom optimizer implementations (gd, sgd, msgd, nagsgd, adagrad,
# rmsprop, adam) and objective/gradient functions (lmf, lmgrad)
source("optimizers.r")
source("cost.r")

library(ggplot2)
library(grid)
library(gtable)

# Set seed early so any stochastic steps (e.g., mini-batch sampling) are reproducible
set.seed(42)

# Load synthetic dataset (expected columns: covariate, y)
simulated_data <- read.csv("simulated_data.csv", header = TRUE)

# Standardize predictor to zero mean and unit variance for numerical stability
# and comparable step sizes across parameters
simulated_data$covariate <- as.numeric(scale(simulated_data$covariate))

ndata  <- nrow(simulated_data)
npars  <- 2 # Intercept (theta_0) + 1 covariate (theta_1)
X      <- cbind(rep(1, times = ndata), simulated_data$covariate)
y      <- simulated_data$y
theta0 <- c(7, -8) # Shared starting point across all optimizers

# Analytical / reference OLS fit via base R lm() for comparison
lm_out <- lm(y ~ covariate, data = simulated_data)
summary(lm_out)
lm_out$coefficients


# ==============================================================================
# 2. RUN OPTIMIZATION ALGORITHMS
# ==============================================================================
# Note: All stochastic/adaptive methods use mini-batch size nsubsamples = 100
# (10% of ndata = 1,000) over niters = 100 iterations.

# 2.1 Full-batch Gradient Descent (GD)
gd_out <- gd(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.28, niters = 100
)

# 2.2 Stochastic Gradient Descent (SGD)
sgd_out <- sgd(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.085, niters = 100, nsubsamples = 100
)

# 2.3 Momentum SGD (MSGD) with momentum factor b = 0.27
msgd_out <- msgd(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.105, niters = 100, nsubsamples = 100,
  b = 0.27, m0 = rep(0, npars)
)

# 2.4 Nesterov Accelerated Gradient SGD (NAGSGD) with momentum factor b = 0.58
nagsgd_out <- nagsgd(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.155, niters = 100, nsubsamples = 100,
  b = 0.58, m0 = rep(0, npars)
)

# 2.5 AdaGrad with cumulative squared-gradient accumulator G0
adagrad_out <- adagrad(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 1.5, niters = 100, nsubsamples = 100,
  epsilon = 1e-8, G0 = rep(0, npars)
)

# 2.6 RMSProp with exponential decay rate c = 0.999 on squared gradients
rmsprop_out <- rmsprop(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.054, niters = 100, nsubsamples = 100,
  c = 0.999, epsilon = 1e-8, v0 = rep(0, npars)
)

# 2.7 Adam combining first-moment (b = 0.554) and second-moment (c = 0.999) estimates
adam_out <- adam(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.45, niters = 100, nsubsamples = 100,
  b = 0.554, c = 0.999, epsilon = 1e-8,
  m0 = rep(0, npars), v0 = rep(0, npars)
)


# ==============================================================================
# 3. EXPORT TABLES & ITERATION SUMMARY
# ==============================================================================
# Truncate (rather than round) numbers to 4 decimal places for compact table reporting
trunc4 <- function(x) trunc(x * 1e4) / 1e4

# Save design matrix X without headers/row names for downstream inspection
write.table(
  X,
  file = "design_matrix_1.csv",
  row.names = FALSE, col.names = FALSE, sep = ","
)

# Compare final parameter vectors (rows = theta_0, theta_1; cols = methods)
theta_estimates <- cbind(
  LM      = as.vector(lm_out$coefficients),
  GD      = as.vector(tail(gd_out$theta, n = 1)),
  SGD     = as.vector(tail(sgd_out$theta, n = 1)),
  MSGD    = as.vector(tail(msgd_out$theta, n = 1)),
  NAGSGD  = as.vector(tail(nagsgd_out$theta, n = 1)),
  AdaGrad = as.vector(tail(adagrad_out$theta, n = 1)),
  RMSProp = as.vector(tail(rmsprop_out$theta, n = 1)),
  ADAM    = as.vector(tail(adam_out$theta, n = 1))
)
write.table(
  theta_estimates,
  file = "parameter_estimates_1.csv",
  row.names = FALSE, col.names = TRUE, sep = ",", quote = FALSE
)

# Save final objective values after all 100 iterations
final_cost_values <- cbind(
  GD      = tail(gd_out$cost, n = 1),
  SGD     = tail(sgd_out$cost, n = 1),
  MSGD    = tail(msgd_out$cost, n = 1),
  NAGSGD  = tail(nagsgd_out$cost, n = 1),
  AdaGrad = tail(adagrad_out$cost, n = 1),
  RMSProp = tail(rmsprop_out$cost, n = 1),
  ADAM    = tail(adam_out$cost, n = 1)
)
write.table(
  final_cost_values,
  file = "final_cost_1.csv",
  row.names = FALSE, col.names = TRUE, sep = ",", quote = FALSE
)

# Tabulate cost at every 10 iterations up to iteration 70 (matching plot x-axis range)
iters_idx <- seq(10, 70, by = 10)
cost_iters_1 <- data.frame(
  Iter    = iters_idx,
  GD      = trunc4(as.numeric(gd_out$cost)[iters_idx]),
  SGD     = trunc4(as.numeric(sgd_out$cost)[iters_idx]),
  MSGD    = trunc4(as.numeric(msgd_out$cost)[iters_idx]),
  NAGSGD  = trunc4(as.numeric(nagsgd_out$cost)[iters_idx]),
  AdaGrad = trunc4(as.numeric(adagrad_out$cost)[iters_idx]),
  RMSProp = trunc4(as.numeric(rmsprop_out$cost)[iters_idx]),
  Adam    = trunc4(as.numeric(adam_out$cost)[iters_idx])
)
print(cost_iters_1, row.names = FALSE)
write.table(
  cost_iters_1,
  file = "cost_iterations_1.csv",
  row.names = FALSE, col.names = TRUE, sep = ",", quote = FALSE
)


# ==============================================================================
# 4. PLOTTING & SIDE-BY-SIDE (1x2) PDF EXPORT
# ==============================================================================
# Shared theme across panels
grid_theme <- theme_bw(base_size = 20) +
  theme(
    plot.title = element_text(size = 25, face = "bold", hjust = 0.5, margin = margin(b = 4)),
    axis.title.x = element_text(size = 21, face = "bold", margin = margin(t = 4)),
    axis.title.y = element_text(size = 21, face = "bold", margin = margin(r = 4)),
    axis.text = element_text(size = 17, face = "bold", color = "black"),
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.box = "horizontal",
    legend.title = element_text(size = 19, face = "bold", margin = margin(r = 12)),
    legend.text = element_text(size = 17.5, face = "bold", margin = margin(r = 12)),
    legend.key.width = unit(1.5, "lines"),
    legend.key.height = unit(1.1, "lines"),
    legend.spacing.x = unit(0.55, "lines"),
    legend.margin = margin(2, 0, 0, 0),
    legend.box.margin = margin(0, 0, 0, 0),
    plot.margin = margin(2, 12, 2, 10)
  )

# Header block text placed above the two panels in the exported PDF
params_heading <- "Parameter setting"
params_values  <- paste0(
  "GD: a=0.28  |  SGD: a=0.085  |  MSGD: a=0.105, b=0.27  |  NAGSGD: a=0.155, b=0.58\n",
  "AdaGrad: a=1.5  |  RMSProp: a=0.054, c=0.999  |  Adam: a=0.45, b=0.554, c=0.999"
)

# Helper to pull out the legend grob so it can be centered once across both panels
extract_legend <- function(gg) {
  g <- ggplotGrob(gg)
  idx <- which(sapply(g$grobs, function(x) x$name) == "guide-box")
  g$grobs[[idx]]
}

# Left panel: Cost trajectory over iterations (zoomed to first 75 iterations and cost <= 80)
p_cost_1 <- ggplot() +
  geom_path(data = data.frame(iter = seq_along(gd_out$cost), cost = as.numeric(gd_out$cost)), aes(x = iter, y = cost, color = "red"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(sgd_out$cost), cost = as.numeric(sgd_out$cost)), aes(x = iter, y = cost, color = "cyan"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(msgd_out$cost), cost = as.numeric(msgd_out$cost)), aes(x = iter, y = cost, color = "blue"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(nagsgd_out$cost), cost = as.numeric(nagsgd_out$cost)), aes(x = iter, y = cost, color = "orange"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(adagrad_out$cost), cost = as.numeric(adagrad_out$cost)), aes(x = iter, y = cost, color = "purple"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(rmsprop_out$cost), cost = as.numeric(rmsprop_out$cost)), aes(x = iter, y = cost, color = "brown"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(adam_out$cost), cost = as.numeric(adam_out$cost)), aes(x = iter, y = cost, color = "green"), linewidth = 1.4) +
  scale_x_continuous(limits = c(0, 75), breaks = seq(0, 75, by = 15)) +
  scale_y_continuous(limits = c(0, 80), breaks = seq(0, 80, by = 10)) +
  labs(title = "Experiment 1: Cost functions", x = "Iterations", y = "Cost") +
  # scale_color_identity() uses literal color names while still generating a legend via guide = "legend"
  scale_color_identity(
    name = "Optimizer",
    breaks = c("red", "cyan", "blue", "orange", "purple", "brown", "green"),
    labels = c("GD", "SGD", "MSGD", "NAGSGD", "AdaGrad", "RMSProp", "Adam"),
    guide = "legend"
  ) +
  grid_theme +
  theme(legend.position = "none")

leg_grob_1 <- extract_legend(
  p_cost_1 + theme(legend.position = "bottom") + guides(color = guide_legend(nrow = 1))
)

# Right panel: Parameter path in (theta_1, theta_0) space; black dot marks OLS optimum
p_phase_1 <- ggplot() +
  geom_path(data = as.data.frame(gd_out$theta), aes(x = gd_out$theta[, 2], y = gd_out$theta[, 1], color = "red"), linewidth = 1.4) +
  geom_path(data = as.data.frame(sgd_out$theta), aes(x = sgd_out$theta[, 2], y = sgd_out$theta[, 1], color = "cyan"), linewidth = 1.4) +
  geom_path(data = as.data.frame(msgd_out$theta), aes(x = msgd_out$theta[, 2], y = msgd_out$theta[, 1], color = "blue"), linewidth = 1.4) +
  geom_path(data = as.data.frame(nagsgd_out$theta), aes(x = nagsgd_out$theta[, 2], y = nagsgd_out$theta[, 1], color = "orange"), linewidth = 1.4) +
  geom_path(data = as.data.frame(adagrad_out$theta), aes(x = adagrad_out$theta[, 2], y = adagrad_out$theta[, 1], color = "purple"), linewidth = 1.4) +
  geom_path(data = as.data.frame(rmsprop_out$theta), aes(x = rmsprop_out$theta[, 2], y = rmsprop_out$theta[, 1], color = "brown"), linewidth = 1.4) +
  geom_path(data = as.data.frame(adam_out$theta), aes(x = adam_out$theta[, 2], y = adam_out$theta[, 1], color = "green"), linewidth = 1.4) +
  geom_point(aes(x = lm_out$coefficients[2], y = lm_out$coefficients[1]), size = 4.2, colour = "black") +
  labs(
    title = bquote(bold("Phase plot of " * theta[0] * " vs " * theta[1])),
    x = bquote(bold(theta[1])),
    y = bquote(bold(theta[0]))
  ) +
  scale_color_identity(
    name = "Optimizer",
    breaks = c("red", "cyan", "blue", "orange", "purple", "brown", "green"),
    labels = c("GD", "SGD", "MSGD", "NAGSGD", "AdaGrad", "RMSProp", "Adam"),
    guide = "none"
  ) +
  grid_theme +
  theme(legend.position = "none")

# Assemble 5-row grid layout into PDF
pdf(file = "exp1_overview_1x2.pdf", height = 7.5, width = 14.5)
grid.newpage()
pushViewport(viewport(layout = grid.layout(
  nrow = 5, ncol = 2,
  heights = unit(
    c(2.1, 3.1, 0.015, 1, 2.3),
    c("lines", "lines", "npc", "null", "lines")
  )
)))

# Row 1: Heading
grid.text(
  params_heading,
  vp = viewport(layout.pos.row = 1, layout.pos.col = 1:2, y = unit(0.55, "npc")),
  gp = gpar(fontsize = 25, fontface = "bold", col = "black")
)

# Row 2: Parameter values
grid.text(
  params_values,
  vp = viewport(layout.pos.row = 2, layout.pos.col = 1:2, y = unit(0.50, "npc")),
  gp = gpar(fontsize = 17.5, fontface = "bold", col = "grey20")
)

# Row 4: Side-by-side panels
print(p_cost_1 + theme(plot.margin = margin(6, 12, 2, 10)),  vp = viewport(layout.pos.row = 4, layout.pos.col = 1))
print(p_phase_1 + theme(plot.margin = margin(6, 12, 2, 10)), vp = viewport(layout.pos.row = 4, layout.pos.col = 2))

# Row 5: Centered legend at bottom
pushViewport(viewport(layout.pos.row = 5, layout.pos.col = 1:2))
grid.draw(leg_grob_1)
popViewport()

dev.off()