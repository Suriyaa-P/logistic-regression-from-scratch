import pytest
import numpy as np
from logistic_regression_from_scratch import ActivationFunction

@pytest.fixture
def activation():
    # Setup
    print("\n[FIXTURE SETUP] Creating fresh Activation instance")
    actv = ActivationFunction()

    # Handover to Test
    yield actv

    # Teardown
    print("\n[FIXTURE TEARDOWN]")


class TestActivationFunction:
    def test_sigmoid_zero(self,activation):
        print("Running Activation Test 1: test_sigmoid_zero")
        assert activation.sigmoid(0)

    def test_sigmoid_large_values(self,activation):
        print("Running Activation Test 2: test_sigmoid_large_values")
        assert activation.sigmoid(80) == pytest.approx(1.0)
        assert activation.sigmoid(-80) == pytest.approx(0.0)
        assert not np.isnan(activation.sigmoid(1000))

    def test_sigmoid_array(self,activation):
        print("Running Activation Test 3: test_sigmoid_array")
        z = np.array([800,0,-800])
        res = activation.sigmoid(z)
        assert res.shape == z.shape
        assert np.all((res >= 0.0) & (res <= 1))
    