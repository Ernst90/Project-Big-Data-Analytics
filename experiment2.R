################################################################################
## Big Data Analytics (STATS 5016) - Project: Stochastic Optimization
## Experiment 2: Run the 7 Optimizers on the Weather Dataset (n = 96,453)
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

# Set seed early so any stochastic mini-batch sampling is reproducible
set.seed(42)

# Load weather dataset and keep target + 5 candidate covariates in fixed order
weather <- read.csv("weather_data.csv", header = TRUE)
weather <- weather[, c(
  "apparent_temperature", "temperature", "humidity",
  "wind_speed", "wind_bearing", "pressure"
)]

# Standardize covariates (columns 2 to 6) to zero mean and unit variance for
# numerical stability and comparable step sizes; leave target y unscaled
weather[, 2:6] <- scale(weather[, 2:6])

ndata  <- nrow(weather)
npars  <- 6 # Intercept (col 1) + 5 standardized weather covariates (cols 2..6)
X      <- as.matrix(cbind(rep(1, ndata), weather[, 2:6]))
y      <- weather$apparent_temperature
theta0 <- c(-5, -3, 4, 1, 10, -9) # Shared starting parameter vector

# Mini-batch size (~1% of n = 96,453 observations) used by stochastic/adaptive methods
nsubsamples_default <- 1000

# Analytical OLS reference fit via base R lm() on the standardized covariates
lm_out <- lm(y ~ ., data = as.data.frame(X[, 2:6]))
summary(lm_out)
lm_out$coefficients


# ==============================================================================
# 2. RUN OPTIMIZATION ALGORITHMS
# ==============================================================================
# Note: Full-batch GD uses all ndata observations per step (70 iterations due to
# full-dataset gradient cost), while stochastic/adaptive optimizers run for 200
# iterations with mini-batches of size nsubsamples_default = 1,000.

# 2.1 Full-batch Gradient Descent (GD)
gd_out <- gd(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.6, niters = 70
)

# 2.2 Stochastic Gradient Descent (SGD)
sgd_out <- sgd(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.5, niters = 200, nsubsamples = nsubsamples_default
)

# 2.3 Momentum SGD (MSGD) with momentum coefficient b = 0.75
msgd_out <- msgd(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.26, niters = 200, nsubsamples = nsubsamples_default,
  b = 0.75, m0 = rep(0, npars)
)

# 2.4 Nesterov Accelerated Gradient SGD (NAGSGD) with momentum coefficient b = 0.6
nagsgd_out <- nagsgd(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.5, niters = 200, nsubsamples = nsubsamples_default,
  b = 0.6, m0 = rep(0, npars)
)

# 2.5 AdaGrad with cumulative squared-gradient accumulator G0
adagrad_out <- adagrad(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 2.6, niters = 200, nsubsamples = nsubsamples_default,
  epsilon = 1e-8, G0 = rep(0, npars)
)

# 2.6 RMSProp with exponentially decaying squared-gradient average (c = 0.999)
rmsprop_out <- rmsprop(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.208, niters = 200, nsubsamples = nsubsamples_default,
  c = 0.999, epsilon = 1e-8, v0 = rep(0, npars)
)

# 2.7 Adam combining first-moment (b = 0.6) and second-moment (c = 0.999) estimates
adam_out <- adam(
  f = lmf, grad = lmgrad,
  y = y, X = X,
  theta0 = theta0, npars = npars, ndata = ndata,
  a = 0.45, niters = 200, nsubsamples = nsubsamples_default,
  b = 0.6, c = 0.999, epsilon = 1e-8,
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
  file = "design_matrix_2.csv",
  row.names = FALSE, col.names = FALSE, sep = ","
)

# Compare final parameter vectors across OLS (lm) and all 7 optimizers
theta_estimates <- cbind(
  LM      = as.vector(lm_out$coefficients),
  GD      = as.vector(tail(gd_out$theta, n = 1)),
  SGD     = as.vector(tail(sgd_out$theta, n = 1)),
  MSGD    = as.vector(tail(msgd_out$theta, n = 1)),
  NAGSGD  = as.vector(tail(nagsgd_out$theta, n = 1)),
  AdaGrad = as.vector(tail(adagrad_out$theta, n = 1)),
  RMSProp = as.vector(tail(rmsprop_out$theta, n = 1)),
  Adam    = as.vector(tail(adam_out$theta, n = 1))
)
write.table(
  theta_estimates,
  file = "parameter_estimates_2.csv",
  row.names = FALSE, col.names = TRUE, sep = ",", quote = FALSE
)

# Save final objective (cost) values at each optimizer's last iteration
final_cost_values <- cbind(
  GD      = tail(gd_out$cost, n = 1),
  SGD     = tail(sgd_out$cost, n = 1),
  MSGD    = tail(msgd_out$cost, n = 1),
  NAGSGD  = tail(nagsgd_out$cost, n = 1),
  AdaGrad = tail(adagrad_out$cost, n = 1),
  RMSProp = tail(rmsprop_out$cost, n = 1),
  Adam    = as.vector(tail(adam_out$cost, n = 1))
)
write.table(
  final_cost_values,
  file = "final_cost_2.csv",
  row.names = FALSE, col.names = TRUE, sep = ",", quote = FALSE
)

# Tabulate cost every 10 iterations over iterations 10..70 (matching GD's run length)
iters_idx <- seq(10, 70, by = 10)
cost_iters_2 <- data.frame(
  Iter    = iters_idx,
  GD      = trunc4(as.numeric(gd_out$cost)[iters_idx]),
  SGD     = trunc4(as.numeric(sgd_out$cost)[iters_idx]),
  MSGD    = trunc4(as.numeric(msgd_out$cost)[iters_idx]),
  NAGSGD  = trunc4(as.numeric(nagsgd_out$cost)[iters_idx]),
  AdaGrad = trunc4(as.numeric(adagrad_out$cost)[iters_idx]),
  RMSProp = trunc4(as.numeric(rmsprop_out$cost)[iters_idx]),
  Adam    = trunc4(as.numeric(adam_out$cost)[iters_idx])
)
print(cost_iters_2, row.names = FALSE)
write.table(
  cost_iters_2,
  file = "cost_iterations_2.csv",
  row.names = FALSE, col.names = TRUE, sep = ",", quote = FALSE
)


# ==============================================================================
# 4. PLOTTING & 2x2 PDF EXPORT
# ==============================================================================
# Shared theme across all panels in the 2x2 grid
grid_theme <- theme_bw(base_size = 20) +
  theme(
    plot.title = element_text(size = 25, face = "bold", hjust = 0.5, margin = margin(b = 5)),
    axis.title.x = element_text(size = 21, face = "bold", margin = margin(t = 5)),
    axis.title.y = element_text(size = 21, face = "bold", margin = margin(r = 5)),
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
    plot.margin = margin(3, 12, 2, 10)
  )

# Summary parameter header placed above the 2x2 panels in the exported PDF
params_heading <- "Parameter setting"
params_values  <- paste0(
  "GD: a=0.6  |  SGD: a=0.5  |  MSGD: a=0.26, b=0.75  |  NAGSGD: a=0.5, b=0.6\n",
  "AdaGrad: a=2.6  |  RMSProp: a=0.208, c=0.999  |  Adam: a=0.45, b=0.6, c=0.999"
)

# Extract legend grob once so it can be centered across both columns at the bottom
extract_legend <- function(gg) {
  g <- ggplotGrob(gg)
  idx <- which(sapply(g$grobs, function(x) x$name) == "guide-box")
  g$grobs[[idx]]
}

# Top-left panel: Cost trajectory across iterations (x up to 75, y up to 350)
p_cost <- ggplot() +
  geom_path(data = data.frame(iter = seq_along(gd_out$cost), cost = as.numeric(gd_out$cost)), aes(x = iter, y = cost, color = "red"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(sgd_out$cost), cost = as.numeric(sgd_out$cost)), aes(x = iter, y = cost, color = "cyan"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(msgd_out$cost), cost = as.numeric(msgd_out$cost)), aes(x = iter, y = cost, color = "blue"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(nagsgd_out$cost), cost = as.numeric(nagsgd_out$cost)), aes(x = iter, y = cost, color = "orange"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(adagrad_out$cost), cost = as.numeric(adagrad_out$cost)), aes(x = iter, y = cost, color = "purple"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(rmsprop_out$cost), cost = as.numeric(rmsprop_out$cost)), aes(x = iter, y = cost, color = "brown"), linewidth = 1.4) +
  geom_path(data = data.frame(iter = seq_along(adam_out$cost), cost = as.numeric(adam_out$cost)), aes(x = iter, y = cost, color = "green"), linewidth = 1.4) +
  scale_x_continuous(limits = c(0, 75), breaks = seq(0, 75, by = 15)) +
  scale_y_continuous(limits = c(0, 350), breaks = seq(0, 350, by = 50)) +
  labs(title = "Experiment 2: Cost functions", x = "Iterations", y = "Cost") +
  # scale_color_identity() maps explicit color strings while keeping a single-row legend
  scale_color_identity(
    name = "Optimizer",
    breaks = c("red", "cyan", "blue", "orange", "purple", "brown", "green"),
    labels = c("GD", "SGD", "MSGD", "NAGSGD", "AdaGrad", "RMSProp", "Adam"),
    guide = "legend"
  ) +
  grid_theme +
  theme(legend.position = "none")

leg_grob <- extract_legend(
  p_cost + theme(legend.position = "bottom") + guides(color = guide_legend(nrow = 1))
)

# Helper to build 2D phase projections: ix, iy index columns of theta (and lm coefficients),
# while t1, t2 set the subscript labels in the title and axes (black dot = OLS optimum)
make_phase2 <- function(ix, iy, t1, t2) {
  ggplot() +
    geom_path(data = as.data.frame(gd_out$theta), aes(x = gd_out$theta[, ix], y = gd_out$theta[, iy], color = "red"), linewidth = 1.4) +
    geom_path(data = as.data.frame(sgd_out$theta), aes(x = sgd_out$theta[, ix], y = sgd_out$theta[, iy], color = "cyan"), linewidth = 1.4) +
    geom_path(data = as.data.frame(msgd_out$theta), aes(x = msgd_out$theta[, ix], y = msgd_out$theta[, iy], color = "blue"), linewidth = 1.4) +
    geom_path(data = as.data.frame(nagsgd_out$theta), aes(x = nagsgd_out$theta[, ix], y = nagsgd_out$theta[, iy], color = "orange"), linewidth = 1.4) +
    geom_path(data = as.data.frame(adagrad_out$theta), aes(x = adagrad_out$theta[, ix], y = adagrad_out$theta[, iy], color = "purple"), linewidth = 1.4) +
    geom_path(data = as.data.frame(rmsprop_out$theta), aes(x = rmsprop_out$theta[, ix], y = rmsprop_out$theta[, iy], color = "brown"), linewidth = 1.4) +
    geom_path(data = as.data.frame(adam_out$theta), aes(x = adam_out$theta[, ix], y = adam_out$theta[, iy], color = "green"), linewidth = 1.4) +
    geom_point(aes(x = lm_out$coefficients[ix], y = lm_out$coefficients[iy]), size = 4.2, colour = "black") +
    labs(
      title = bquote(bold("Phase plot: " * theta[.(t1)] * " vs " * theta[.(t2)])),
      x = bquote(bold(theta[.(t2)])),
      y = bquote(bold(theta[.(t1)]))
    ) +
    scale_color_identity(
      name = "Optimizer",
      breaks = c("red", "cyan", "blue", "orange", "purple", "brown", "green"),
      labels = c("GD", "SGD", "MSGD", "NAGSGD", "AdaGrad", "RMSProp", "Adam"),
      guide = "none"
    ) +
    grid_theme +
    theme(legend.position = "none")
}

# Three covariate phase projections (columns 2..5 correspond to covariates 1..4)
p_12 <- make_phase2(3, 2, 1, 2)
p_23 <- make_phase2(4, 3, 2, 3)
p_34 <- make_phase2(5, 4, 3, 4)

# Assemble row grid (header, params, thin spacers, two plot rows, shared legend)
pdf(file = "exp2_overview_2x2.pdf", height = 12.5, width = 14.5)
grid.newpage()
pushViewport(viewport(layout = grid.layout(
  nrow = 7, ncol = 2,
  heights = unit(
    c(2.1, 3.3, 0.015, 1, 0.015, 1, 2.3),
    c("lines", "lines", "npc", "null", "npc", "null", "lines")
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

# Row 4 & Row 6: 2x2 panels with thin spacer rows (Rows 3 and 5)
print(p_cost, vp = viewport(layout.pos.row = 4, layout.pos.col = 1))
print(p_12,   vp = viewport(layout.pos.row = 4, layout.pos.col = 2))
print(p_23,   vp = viewport(layout.pos.row = 6, layout.pos.col = 1))
print(p_34,   vp = viewport(layout.pos.row = 6, layout.pos.col = 2))

# Row 7: Centered legend at bottom
pushViewport(viewport(layout.pos.row = 7, layout.pos.col = 1:2))
grid.draw(leg_grob)
popViewport()

dev.off()