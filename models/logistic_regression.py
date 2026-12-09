import numpy as np

def sigmoid(z): 
	z = np.clip(z, -60, 60)
	return 1 / (1 + np.exp(-z)) #formula 3

def train(X, Y, regularization=0.01, learning_rate=0.1, iterations=600):

	#formula 1
	mean = X.mean(axis=0)
	scale = X.std(axis=0)
	scale[scale == 0] = 1
	X = (X-mean) / scale

	weights = np.zeros(X.shape[1])
	bias = 0.0
	for step in range(iterations):
		probabilities = sigmoid(X @ weights + bias) # Xw + b, formula 2
		error = probabilities - Y
		gradient = X.T @ error / len(Y) + regularization * weights 
		weights -= learning_rate * gradient 
		bias -= learning_rate * error.mean() 
	return {"mean": mean, "scale": scale, "weights": weights, "bias": bias}

def predict_probability(X, model):
	X = (X - model["mean"]) / model["scale"] #formula 1
	home = sigmoid(X @ model["weights"] + model["bias"]) #formula 2
	return np.column_stack([1 - home, home]) #[away%, home%] #formula 7


def predict(X, model):
	return np.argmax(predict_probability(X, model), axis=1) #formula 8