import numpy as np


'''
	Args:
		z: scalar or array of log odds.
	Returns:
		sigmoid values between 0 and 1.
'''
def sigmoid(z): 
	z = np.clip(z, -60, 60)
	return 1 / (1 + np.exp(-z)) 


'''
	Args:
		X: array of training feature vectors.
		Y: array of actual outcomes.
		regularization: L2 regularization coefficient.
		learning_rate: step size used during gradient descent.
		iterations: number of gradient descent iterations.
	Returns:
		model: dictionary containing the mean, scale, weights and bias.
'''
def train(X, Y, regularization=0.01, learning_rate=0.1, iterations=600):

	#formula 1
	mean = X.mean(axis=0)
	scale = X.std(axis=0)
	scale[scale == 0] = 1
	X = (X-mean) / scale

	weights = np.zeros(X.shape[1])
	bias = 0.0
	for step in range(iterations):
		probabilities = sigmoid(X @ weights + bias) 
		error = probabilities - Y
		gradient = X.T @ error / len(Y) + regularization * weights 
		weights -= learning_rate * gradient 
		bias -= learning_rate * error.mean() 
	return {"mean": mean, "scale": scale, "weights": weights, "bias": bias}


'''
	Args:
		X: array of game feature vectors.
		model: trained logistic regression model.
	Returns:
		probabilities: array containing the away and home win probabilities of each game.
'''
def predict_probability(X, model):
	X = (X - model["mean"]) / model["scale"] 
	home = sigmoid(X @ model["weights"] + model["bias"]) 
	return np.column_stack([1 - home, home]) 

'''
	Args:
		X: array of game feature vectors.
		model: trained logistic regression model.
	Returns:
		predictions: predicted outcomes (0 = away, 1 = home).
'''
def predict(X, model):
	return np.argmax(predict_probability(X, model), axis=1) 