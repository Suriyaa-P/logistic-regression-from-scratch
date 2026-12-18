import numpy as np 

class ErrorFunction:
    def __init__(self):
        self.__eps = 1e-15

    def BinaryCrossEntropy(self,y,y_hat):
        y_hat = np.clip(y_hat,self.__eps,1.0 - self.__eps)
        return -(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

    def Cost(self,y,y_hat,m):
        loss = self.BinaryCrossEntropy(y,y_hat)
        return float(np.sum(loss) / m)