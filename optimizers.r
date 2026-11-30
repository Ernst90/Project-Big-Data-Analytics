################################################################################
## Big Data Analytics (STATS 5016) - Project: Stochastic Optimization
## Definition of the Stochastic Optimizers given cost function f and its gradient
################################################################################

# ==============================================================================
# Algorithm 1: GD
# ==============================================================================
gd <- function(f, grad, y, X, theta0, npars, ndata, a, niters) {
  theta <- matrix(NA_real_, nrow = niters, ncol = npars)
  cost <- numeric(niters)
  
  theta[1, ] <- theta0
  cost[1] <- f(y, X, theta0, ndata)
  
  for (i in 2:niters) {
    g <- grad(y, X, theta[i - 1, ], ndata)
    theta[i, ] <- theta[i - 1, ] - a * g
    cost[i] <- f(y, X, theta[i, ], ndata)
  }
  
  list(theta = theta, cost = cost)
}

# ==============================================================================
# Algorithm 2: SGD
# ==============================================================================
sgd <- function(f, grad, y, X, theta0, npars, ndata, a, niters, nsubsamples) {
  theta <- matrix(NA_real_, nrow = niters, ncol = npars)
  cost <- numeric(niters)
  
  theta[1, ] <- theta0
  cost[1] <- f(y, X, theta0, ndata)
  
  for (i in 2:niters) {
    idx <- sample.int(ndata, size = nsubsamples, replace = TRUE)
    X_sub <- X[idx, , drop = FALSE]
    y_sub <- y[idx]
    
    g <- grad(y_sub, X_sub, theta[i - 1, ], nsubsamples)
    theta[i, ] <- theta[i - 1, ] - a * g
    cost[i] <- f(y_sub, X_sub, theta[i, ], nsubsamples)
  }
  
  list(theta = theta, cost = cost)
}

# ==============================================================================
# Algorithm 3: MSGD
# ==============================================================================
msgd <- function(f, grad, y, X, theta0, npars, ndata, a, niters, nsubsamples, b, m0) {
  theta <- matrix(NA_real_, nrow = niters, ncol = npars)
  cost <- numeric(niters)
  m <- m0
  
  theta[1, ] <- theta0
  cost[1] <- f(y, X, theta0, ndata)
  
  for (i in 2:niters) {
    idx <- sample.int(ndata, size = nsubsamples, replace = TRUE)
    X_sub <- X[idx, , drop = FALSE]
    y_sub <- y[idx]
    
    g <- grad(y_sub, X_sub, theta[i - 1, ], nsubsamples)
    m <- b * m + (1 - b) * g
    theta[i, ] <- theta[i - 1, ] - a * m
    cost[i] <- f(y_sub, X_sub, theta[i, ], nsubsamples)
  }
  
  list(theta = theta, cost = cost)
}

# ==============================================================================
# Algorithm 4: NAGSGD
# ==============================================================================
nagsgd <- function(f, grad, y, X, theta0, npars, ndata, a, niters, nsubsamples, b, m0) {
  theta <- matrix(NA_real_, nrow = niters, ncol = npars)
  cost <- numeric(niters)
  m <- m0
  
  theta[1, ] <- theta0
  cost[1] <- f(y, X, theta0, ndata)
  
  for (i in 2:niters) {
    idx <- sample.int(ndata, size = nsubsamples, replace = TRUE)
    X_sub <- X[idx, , drop = FALSE]
    y_sub <- y[idx]
    
    lookahead_theta <- theta[i - 1, ] - a * b * m
    g <- grad(y_sub, X_sub, lookahead_theta, nsubsamples)
    m <- b * m + (1 - b) * g
    theta[i, ] <- theta[i - 1, ] - a * m
    cost[i] <- f(y_sub, X_sub, theta[i, ], nsubsamples)
  }
  
  list(theta = theta, cost = cost)
}

# ==============================================================================
# Algorithm 5: AdaGrad 
# ==============================================================================
adagrad <- function(f, grad, y, X, theta0, npars, ndata, a, niters, nsubsamples, epsilon, G0) {
  theta <- matrix(NA_real_, nrow = niters, ncol = npars)
  cost <- numeric(niters)
  G <- G0
  
  theta[1, ] <- theta0
  cost[1] <- f(y, X, theta0, ndata)
  
  for (i in 2:niters) {
    idx <- sample.int(ndata, size = nsubsamples, replace = TRUE)
    X_sub <- X[idx, , drop = FALSE]
    y_sub <- y[idx]
    
    g <- grad(y_sub, X_sub, theta[i - 1, ], nsubsamples)
    G <- G + g^2
    theta[i, ] <- theta[i - 1, ] - a * g / sqrt(G + epsilon)
    cost[i] <- f(y_sub, X_sub, theta[i, ], nsubsamples)
  }
  
  list(theta = theta, cost = cost)
}

# ==============================================================================
# Algorithm 6: RMSProp 
# ==============================================================================
rmsprop <- function(f, grad, y, X, theta0, npars, ndata, a, niters, nsubsamples, c, epsilon, v0) {
  theta <- matrix(NA_real_, nrow = niters, ncol = npars)
  cost <- numeric(niters)
  v <- v0
  
  theta[1, ] <- theta0
  cost[1] <- f(y, X, theta0, ndata)
  
  for (i in 2:niters) {
    idx <- sample.int(ndata, size = nsubsamples, replace = TRUE)
    X_sub <- X[idx, , drop = FALSE]
    y_sub <- y[idx]
    
    g <- grad(y_sub, X_sub, theta[i - 1, ], nsubsamples)
    v <- c * v + (1 - c) * g^2
    theta[i, ] <- theta[i - 1, ] - a * g / sqrt(v + epsilon)
    cost[i] <- f(y_sub, X_sub, theta[i, ], nsubsamples)
  }
  
  list(theta = theta, cost = cost)
}

# ==============================================================================
# Algorithm 7: Adam 
# ==============================================================================
adam <- function(f, grad, y, X, theta0, npars, ndata, a, niters, nsubsamples, b, c, epsilon, m0, v0) {
  theta <- matrix(NA_real_, nrow = niters, ncol = npars)
  cost <- numeric(niters)
  m <- m0
  v <- v0
  
  theta[1, ] <- theta0
  cost[1] <- f(y, X, theta0, ndata)
  
  for (i in 2:niters) {
    t_step <- i - 1
    idx <- sample.int(ndata, size = nsubsamples, replace = TRUE)
    X_sub <- X[idx, , drop = FALSE]
    y_sub <- y[idx]
    
    g <- grad(y_sub, X_sub, theta[i - 1, ], nsubsamples)
    m <- b * m + (1 - b) * g
    v <- c * v + (1 - c) * g^2
    
    m_hat <- m / (1 - b^t_step)
    v_hat <- v / (1 - c^t_step)
    
    theta[i, ] <- theta[i - 1, ] - a * m_hat / (sqrt(v_hat) + epsilon)
    cost[i] <- f(y_sub, X_sub, theta[i, ], nsubsamples)
  }
  
  list(theta = theta, cost = cost)
}
