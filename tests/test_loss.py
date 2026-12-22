import pytest
import numpy as np 
from logistic_regression_from_scratch import ErrorFunction

@pytest.fixture
def loss():
    print(f"\n[SETUP] Creating a fresh instance for ErrorFunction (loss)")
    err = ErrorFunction()
    yield err
    print(f"\n[TEARDOWN] Clearing all the instances...")

class TestErrorFunction:
    def test_perfect_BinaryCrossEntropy(self,loss):
        print("Running Test 1: test_perfect_BinaryCrossEntropy")
        y,y_hat = np.zeros(3) , np.zeros(3)
        assert loss.BinaryCrossEntropy(y,y_hat) == pytest.approx(np.zeros(3), abs=1e-7)

    def test_unknown_BinaryCrossEntropy(self,loss):
        print("Running Test 2: test_unknown_BinaryCrossEntropy")
        y,y_hat = np.array([1,0,1]) , np.array([0.9,0.0,0.5])
        assert loss.BinaryCrossEntropy(y,y_hat) == pytest.approx(np.array([1.05360516e-01,9.99200722e-16,6.93147181e-01]),abs=1e-7)

    def test_low_BinaryCrossEntropy(self,loss):
        print("Running Test 3: test_low_BinaryCrossEntropy")
        y,y_hat = np.array([1,0,1]) , np.array([0.1,0.9,0.0])
        assert loss.BinaryCrossEntropy(y,y_hat) == pytest.approx(np.array([ 2.30258509,2.30258509,34.53877639]),abs=1e-7)

    def test_perfect_Cost(self,loss):
        print("Running Test 4: test_perfect_Cost")
        y,y_hat,m = np.zeros(3) , np.zeros(3) , 3
        assert loss.Cost(y,y_hat,m) == pytest.approx(0.0,abs=1e-7)

    def test_loss_Cost(self,loss):
        print("Running Test 5: test_loss_Cost")
        y,y_hat = np.array([1,0,1]) , np.array([0.1,0.8,0.5])
        m = 3
        assert loss.Cost(y,y_hat,m) == pytest.approx(1.535056728662697,abs=1e-7)