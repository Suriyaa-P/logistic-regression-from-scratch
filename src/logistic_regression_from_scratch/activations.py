import numpy as np 

class ActivationFunction:
    def sigmoid(self,z:np.ndarray): 
        z = np.clip(z,-500,500)
        return 1 / (1 + np.exp(-z))