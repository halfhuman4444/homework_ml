from __future__ import annotations
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.base import BaseEstimator, RegressorMixin
s0_default: float = 1
p_default: float = 0.5

batch_size_default: int = 1

alpha_default: float = 0.1
eps_default: float = 1e-8

mu_default = 1e-2

tolerance_default: float = 1e-3
max_iter_default: int = 1000


class BaseDescent:
    def __init__(self):
        self.w = None

    def step(self, X: np.ndarray, y: np.ndarray, iteration: int) -> np.ndarray:
        """
        Descent step
        :param iteration: iteration number
        :param X: objects' features
        :param y: objects' targets
        :return: difference between weights

        """
        return self.update_weights(self.calc_gradient(X, y), iteration)

    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        raise NotImplementedError('GradientDescent update_weights function not implemented')

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError('GradientDescent calc_gradient function not implemented')


class GradientDescent(BaseDescent):
    def __init__(self, w0: np.ndarray, lambda_: float, s0: float = s0_default, p: float = p_default):
        super().__init__()
        self.eta = lambda k: lambda_ * (s0 / (s0 + k)) ** p
        self.w = np.copy(w0)

    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        weight_diff = -self.eta(iteration) * gradient
        self.w += weight_diff
        return weight_diff

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        grad = 2 / X.shape[0] * (X.T.dot(X.dot(self.w) - y))
        return grad






class StochasticDescent(BaseDescent):
    def __init__(self, w0: np.ndarray, lambda_: float, s0: float = s0_default, p: float = p_default,
                 batch_size: int = batch_size_default):
        super().__init__()
        self.eta = lambda k: lambda_ * (s0 / (s0 + k)) ** p
        self.batch_size = batch_size
        self.w = np.copy(w0)

    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        weight_diff = -self.eta(iteration) * gradient
        self.w += weight_diff
        return weight_diff

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        indices = np.random.choice(X.shape[0], self.batch_size, replace=False)
        X_batch = X[indices]
        y_batch = y[indices]
        grad = 2 / X_batch.shape[0] * (X_batch.T.dot(X_batch.dot(self.w) - y_batch))
        return grad


class MomentumDescent(BaseDescent):
    def __init__(self, w0: np.ndarray, lambda_: float, s0: float = s0_default, p: float = p_default, alpha: float = alpha_default):
        super().__init__()
        self.h_k = 0
        self.eta = lambda k: lambda_ * (s0 / (s0 + k)) ** p
        self.alpha = alpha
        self.w = np.copy(w0)

    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        self.h_k = self.alpha * self.h_k + self.eta(iteration) * gradient
        weight_diff = -self.h_k
        self.w += weight_diff
        return weight_diff

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        grad = 2 / X.shape[0] * (X.T.dot(X.dot(self.w) - y))
        return grad


class Adagrad(BaseDescent):
    def __init__(self, w0: np.ndarray, lambda_: float, s0: float = s0_default, p: float = p_default, eps: float = eps_default):
        super().__init__()
        self.h_k = 0
        self.eta = lambda k: lambda_ * (s0 / (s0 + k)) ** p
        self.G = np.zeros_like(w0)
        self.eps = eps
        self.w = np.copy(w0)
    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        self.G = self.G + (gradient ** 2)
        weight_diff = -self.eta(iteration) / np.sqrt(self.G + self.eps) * gradient
        self.w += weight_diff
        return weight_diff

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        grad = 2 / X.shape[0] * (X.T.dot(X.dot(self.w) - y))
        return grad


class GradientDescentReg(GradientDescent):
    """
    Full gradient descent with regularization class
    """

    def __init__(self, w0: np.ndarray, lambda_: float, mu: float = mu_default, s0: float = s0_default,
                 p: float = p_default):
        """
        :param mu: l2 coefficient
        """
        super().__init__(w0=w0, lambda_=lambda_, s0=s0, p=p)
        self.mu = mu

    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        return super().update_weights(gradient, iteration)

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        l2 = self.w
        return super().calc_gradient(X, y) + l2 * self.mu


class StochasticDescentReg(StochasticDescent):
    """
    Stochastic gradient descent with regularization class
    """

    def __init__(self, w0: np.ndarray, lambda_: float, mu: float = mu_default, s0: float = s0_default,
                 p: float = p_default, batch_size: int = batch_size_default):
        """
        :param mu: l2 coefficient
        """
        super().__init__(w0=w0, lambda_=lambda_, s0=s0, p=p, batch_size=batch_size)
        self.mu = mu

    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        return super().update_weights(gradient, iteration)

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        l2 = self.w
        return super().calc_gradient(X, y) + l2 * self.mu


class MomentumDescentReg(MomentumDescent):
    """
    Momentum gradient descent with regularization class
    """

    def __init__(self, w0: np.ndarray, lambda_: float, alpha: float = alpha_default, mu: float = mu_default,
                 s0: float = s0_default, p: float = p_default):
        """
        :param mu: l2 coefficient
        """
        super().__init__(w0=w0, lambda_=lambda_, alpha=alpha, s0=s0, p=p)
        self.mu = mu

    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        return super().update_weights(gradient, iteration)

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        l2 = self.w
        return super().calc_gradient(X, y) + l2 * self.mu


class AdagradReg(Adagrad):
    """
    Adaptive gradient algorithm with regularization class
    """

    def __init__(self, w0: np.ndarray, lambda_: float, eps: float = eps_default, mu: float = mu_default,
                 s0: float = s0_default, p: float = p_default):
        """
        :param mu: l2 coefficient
        """
        super().__init__(w0=w0, lambda_=lambda_, eps=eps, s0=s0, p=p)
        self.mu = mu

    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        return super().update_weights(gradient, iteration)

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        l2 = self.w
        return super().calc_gradient(X, y) + l2 * self.mu


class LinearRegression(BaseEstimator, RegressorMixin):
    """
    Linear regression class
    """

    def __init__(self, descent, tolerance: float = tolerance_default, max_iter: int = max_iter_default):
        """
        :param descent: Descent class
        :param tolerance: float stopping criterion for square of euclidean norm of weight difference
        :param max_iter: int stopping criterion for iterations
        """
        self.descent = descent
        self.tolerance = tolerance
        self.max_iter = max_iter
        self.loss_history = []
        self.is_fitted_ = False
        self.w = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegression:
        """
        Getting objects, fitting descent weights
        :param X: objects' features
        :param y: objects' target
        :return: self
        """
        self.descent.w = np.zeros(X.shape[1])
        for iter in range(self.max_iter):
            weight_diff = self.descent.step(X, y, iter)
            self.calc_loss(X, y)
            if np.linalg.norm(weight_diff)**2 < self.tolerance:
                break

        self.w = self.descent.w
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Getting objects, predicting targets
        :param X: objects' features
        :return: predicted targets
        """
        y_predicted = X @ self.descent.w

        return y_predicted

    def calc_loss(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Getting objects, calculating loss
        :param X: objects' features
        :param y: objects' target
        """
        y_predicted = self.predict(X)
        score = mean_squared_error(y, y_predicted)
        self.loss_history.append(score)


###########################################################
####################### BONUS TASK ########################
###########################################################


class StochasticAverageGradient(BaseDescent):
    """
    Stochastic average gradient class (BONUS TASK)
    """

    def __init__(self, w0: np.ndarray, lambda_: float, x_shape: int, s0: float = s0_default, p: float = p_default):
        """
        :param w0: weight initialization
        :param lambda_: learning rate parameter (float)
        :param s0: learning rate parameter (float)
        :param p: learning rate parameter (float)
        """
        super().__init__()
        self.eta = lambda k: lambda_ * (s0 / (s0 + k)) ** p
        self.w = np.copy(w0)
        self.v = np.zeros((x_shape, w0.shape[0]))
        self.d = 0

    def update_weights(self, gradient: np.ndarray, iteration: int) -> np.ndarray:
        """
        Changing weights with respect to gradient
        :param iteration: iteration number
        :param gradient: gradient
        :return: weight difference: np.ndarray
        """
        # TODO: implement updating weights function
        raise NotImplementedError('GradientDescent update_weights function not implemented')

    def calc_gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Getting objects, calculating gradient at point w
        :param X: objects' features
        :param y: objects' targets
        :return: gradient: np.ndarray
        """
        # TODO: implement calculating gradient function
        raise NotImplementedError('GradientDescent calc_gradient function not implemented')

###########################################################
####################### BONUS TASK ########################
###########################################################
