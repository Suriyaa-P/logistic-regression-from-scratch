import numpy as np 
from logistic_regression_from_scratch import ActivationFunction

class LogisticRegression:
    def __init__(self,n_inputs,weights=None,bias=None):
        self.weights = np.zeros((n_inputs,1),dtype=np.float64) if weights is None else weights
        self.bias = 0.0 if bias is None else bias

    def forward_pass(self,X):
        return np.dot(self.weights.T,X) + self.bias

    def predict_proba(self,X):
        act_fn = ActivationFunction()
        return act_fn.sigmoid(self.forward_pass(X))

    def backprop(self,X,Y,Y_hat):
        m = X.shape[1]
        dz = Y_hat - Y
        dw = (1.0 / m) * np.dot(X,dz.T)
        db = float((1.0 / m) * np.sum(dz))
        return dw,db

    def update_rule(self,dw,db,lr):
        self.weights = self.weights - lr * dw
        self.bias = self.bias - lr * db

    def parameters(self):
        return (self.weights,self.bias)

    def predict(self,X,threshold=0.5):
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)
    