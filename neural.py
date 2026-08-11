import numpy as np
import pandas as pd

np.random.seed(0)

# Classfication Model  
class Layer:
    def __init__(self, x_size, neurons):

        # Creates a 2d array with random floats near 0
        self.weights = np.random.randn(x_size, neurons) * 0.01        

        # 1d array filled with 0s
        self.biases = np.zeros(neurons)                             

    # Calculate the z = inputs * weights + biases
    def forward(self, x):
        self.inputs = x
        self.outputs = np.dot(self.inputs, self.weights) + self.biases

    # Backpropagation, adjusting weights and biases of the original layer object 
    def backward(self, dvalues, rate):
        dvalues_w = np.outer(self.inputs, dvalues)

        # For the previous layer
        self.dinputs = np.dot(dvalues, self.weights.T)
        
        self.biases -= dvalues * rate
        self.weights -= dvalues_w * rate

# Using ReLU
class Activation:
    def forward(self, z):
        self.inputs = z
        self.outputs = np.maximum(0, z)

    def backward(self, dih):
        self.dvalues = dih.copy()
        self.dvalues[self.inputs <= 0] = 0

class Softmax:
    def forward(self, z):
        self.outputs = np.exp(z) / np.sum(np.exp(z))

    # Uses the cross categorical entropy function
    def calculateLoss(self, label):
        self.label = label
        self.loss = -np.log(self.outputs[label])

    def backward(self):
        self.dvalues = self.outputs.copy()
        self.dvalues[self.label] -= 1

# "In the beginning" ahh 
test = pd.read_csv('mnist_test.csv')
train = pd.read_csv('mnist_train.csv')

train_y = train["label"].values 
train_x = train.drop(columns="label").values / 255.0
train_x_size = len(train_x)

learning_rate = 0.01

layers = [Layer(784, 16), Layer(16, 16), Layer(16, 10)]
activations = [Activation() for _ in range(len(layers) - 1)]
softmax = Softmax()

for epoch in range(5):
    loss = 0
    correct_predictions = 0

    for i in range(train_x_size):
        x = train_x[i]
        y = train_y[i]

        # Forward Pass
        for j in range(len(layers) - 1):
            layers[j].forward(x)
            activations[j].forward(layers[j].outputs)
            x = activations[j].outputs

        layers[-1].forward(activations[-1].outputs)
        softmax.forward(layers[-1].outputs)

        # Huge Loss gng
        softmax.calculateLoss(y)
        loss += softmax.loss

        # Accuracy
        if np.argmax(softmax.outputs) == y:
            correct_predictions += 1

        # Backward pass
        softmax.backward()
        layers[-1].backward(softmax.dvalues, learning_rate)
        dinputs = layers[-1].dinputs
        for j in reversed(range(len(layers) - 1)):
            activations[j].backward(dinputs)
            layers[j].backward(activations[j].dvalues, learning_rate)
            dinputs = layers[j].dinputs

    avg_loss = loss / train_x_size
    accuracy = correct_predictions / train_x_size
    print(f"Accuracy: {accuracy}, Huge Loss gng: {avg_loss}")
print("\n------------------------------------------------------\n")

# Time to test
test_x = test.drop(columns="label").values / 255.0
test_y = test["label"].values 

def predict(x):
    inputs = x
    
    for i in range(len(layers) - 1):
        layers[i].forward(inputs)
        activations[i].forward(layers[i].outputs)
        inputs = activations[i].outputs

    layers[-1].forward(inputs)
    softmax.forward(layers[-1].outputs)

    prediction = np.argmax(softmax.outputs)
    return prediction

for i in range(20):
    x = test_x[i]
    y = test_y[i]
    some_value = predict(x)
    print(f"Label: {y}, Prediction: {some_value}, {'Correct' if some_value == y else 'Wrong'}")