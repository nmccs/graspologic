# Copyright (c) Microsoft Corporation and contributors.
# Licensed under the MIT License.

import numpy as np
import pytest
from numpy.testing import assert_allclose

from graspologic.align.optimal_transport import OptimalTransport


class TestOptimalTransport:
    def test_fit_transform(self) -> None:
        X = np.array([[1, 2], [3, 4]])
        Y = np.array([[5, 6], [7, 8]])
        rank = 2

        ot = OptimalTransport(rank=rank)
        X_transported = ot.fit_transform(X, Y)
        plan = ot.transportation_plan_

        # check that the plan has the correct marginals
        assert_allclose(
            np.sum(plan, axis=1), np.ones(X.shape[0]) / X.shape[0], atol=1e-3
        )
        assert_allclose(
            np.sum(plan, axis=0), np.ones(Y.shape[0]) / Y.shape[0], atol=1e-3
        )

        # check that the transformed points are the correct shape
        assert X_transported.shape == (X.shape[0], Y.shape[1])

        # check the rank of the reconstructed plan
        assert np.linalg.matrix_rank(plan, tol=1e-3) <= rank

    def test_identity_transform(self) -> None:
        X = np.random.rand(10, 3)
        rank = 10
        ot = OptimalTransport(
            rank=rank, regularizer=1e-4, tol=1e-6
        )  # low regularization for a sharper plan
        X_transported = ot.fit_transform(X, X)
        assert_allclose(X, X_transported, atol=0.5)

    def test_invalid_inputs(self) -> None:
        X = np.random.rand(10, 3)
        Y = np.random.rand(5, 2)
        # check_array should raise a ValueError if the second dimensions of the inputs are different
        with pytest.raises(ValueError):
            OptimalTransport(rank=2).fit(X, Y)

    def test_invalid_params(self) -> None:
        with pytest.raises(ValueError):
            OptimalTransport(rank=1, regularizer=-1)

        with pytest.raises(ValueError):
            OptimalTransport(rank=1, tol=-1)

        with pytest.raises(ValueError):
            OptimalTransport(rank=1, max_iter=0)

        with pytest.raises(ValueError):
            OptimalTransport(rank=0)

        with pytest.raises(TypeError):
            OptimalTransport(rank=1, regularizer="a")
