# Copyright (c) Microsoft Corporation and contributors.
# Licensed under the MIT License.

from typing import TypeVar

import numpy as np
from ot.lowrank import lowrank_sinkhorn
from sklearn.base import BaseEstimator
from sklearn.utils import check_array, check_scalar

from graspologic.types import AdjacencyMatrix

Self = TypeVar("Self", bound="OptimalTransport")


class OptimalTransport(BaseEstimator):
    """
    Finds the low-rank optimal transport mapping between two distributions.

    This method solves the entropic regularized optimal transport problem and returns
    a low-rank approximation of the optimal coupling matrix. The method is a wrapper
    for the `ot.lowrank.lowrank_sinkhorn` function from the `POT: Python Optimal
    Transport` library [1]_.

    This implementation assumes that the cost matrix is the squared Euclidean
    distance between the points in the two distributions.

    Parameters
    ----------
    rank : int
        Rank of the low-rank approximation of the transport matrix.

    regularizer : float, default=0.1
        Strength of the entropic regularization. Corresponds to `reg` in
        `ot.lowrank_sinkhorn`.

    tol : float, default=1e-4
        Tolerance for the stopping criterion of the Sinkhorn algorithm.

    max_iter : int, default=1000
        Maximum number of iterations for the Sinkhorn algorithm.

    Attributes
    ----------
    plan_ : tuple of arrays
        The low-rank factors of the transport matrix. A tuple `(Q, R, g)` such
        that the transport matrix is `Q @ np.diag(g) @ R.T`.

    References
    ----------
    .. [1] Flamary, R., Courty, N., Gramfort, A., Alaya, M. Z., Bois, A.,
           de VilBases, F. V., & a. (2021). POT: Python Optimal Transport.
           Journal of Machine Learning Research, 22(78), 1-8.
    """

    def __init__(
        self,
        rank: int,
        regularizer: float = 0.1,
        tol: float = 1e-4,
        max_iter: int = 1000,
    ):
        check_scalar(rank, "rank", int, min_val=1)
        check_scalar(
            regularizer, "regularizer", (int, float), min_val=0
        )
        check_scalar(
            tol, "tol", (int, float), min_val=0
        )
        check_scalar(
            max_iter, "max_iter", int, min_val=1
        )
        self.rank = rank
        self.regularizer = regularizer
        self.tol = tol
        self.max_iter = max_iter

    def fit(self: Self, X: AdjacencyMatrix, Y: AdjacencyMatrix) -> Self:
        """
        Computes the optimal transport plan between two datasets.

        The cost matrix is computed as the matrix of squared Euclidean distances
        between the points in `X` and `Y`.

        Parameters
        ----------
        X : np.ndarray, shape (n, d)
            The first dataset of `n` vectors of dimension `d`.

        Y : np.ndarray, shape (m, d)
            The second dataset of `m` vectors of dimension `d`.

        Returns
        -------
        self : returns an instance of self
        """
        X = check_array(X)
        Y = check_array(Y)

        n_samples_X = X.shape[0]
        n_samples_Y = Y.shape[0]

        mu = np.ones(n_samples_X) / n_samples_X
        nu = np.ones(n_samples_Y) / n_samples_Y

        Q, R, g = lowrank_sinkhorn(
            X,
            Y,
            a=mu,
            b=nu,
            reg=self.regularizer,
            rank=self.rank,
            numItermax=self.max_iter,
            stopThr=self.tol,
        )
        self.plan_ = (Q, R, g)
        return self

    @property
    def transportation_plan_(self) -> AdjacencyMatrix:
        """
        The full transportation plan, reconstructed from the low-rank factors.
        """
        Q, R, g = self.plan_
        return Q @ np.diag(1/g) @ R.T

    def fit_transform(self, X: AdjacencyMatrix, Y: AdjacencyMatrix) -> AdjacencyMatrix:
        """
        Computes the optimal transport plan and applies it to the first dataset `X`.

        The transportation is performed by barycentric mapping. The transported
        dataset `X_transported` is given by `n * transportation_plan_ @ Y`, where `n`
        is the number of samples in `X`.

        Parameters
        ----------
        X : np.ndarray, shape (n, d)
            The first dataset of `n` vectors of dimension `d`.

        Y : np.ndarray, shape (m, d)
            The second dataset of `m` vectors of dimension `d`.

        Returns
        -------
        X_transported : np.ndarray, shape (n, d)
            The first dataset of vectors, transported to the space of the second.
        """
        self.fit(X, Y)
        Q, R, g = self.plan_
        transported = Q @ (np.diag(1/g) @ (R.T @ Y))
        return X.shape[0] * transported
