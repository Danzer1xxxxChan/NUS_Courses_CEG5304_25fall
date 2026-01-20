# Validation Code
import numpy as np

def relu(x):
    output = np.maximum(0, x)
    return output
def sigmoid(x):
    output = 1 / (1 + np.exp(-x))
    return output
def linear_layer_forward(X, weights, bias):
    """
    X: input data of shape (n_samples, n_features)
    weights: weight matrix of shape (n_features, n_outputs)
    bias: bias vector of shape (n_outputs,)
    returns: output of shape (n_samples, n_outputs)
    """
    output = np.dot(X, weights) + bias
    return output
def mlp_forward(X, weights_list, bias_list, activation='sigmoid'):
    """
    X: input data of shape (n_samples, n_features)
    weights_list: list of weight matrices for each layer
    bias_list: list of bias vectors for each layer
    activation: 'sigmoid' or 'relu'
    returns: output of the MLP

    Steps:
    1. start with input X
    2.for each hiddden layer(except last):
        a. linear layer
        b. activation
    3. for last layer:
        linear transformation only
    """
    if activation == 'sigmoid':
        act_func = sigmoid
    elif activation == 'relu':
        act_func = relu
    else:
        raise ValueError("Activation must be 'sigmoid' or 'relu'")
    
    #initialize input to current layer
    current_input = None
    #set current input to X
    current_input = X

    #forward through hidden layers
    for i in range(len(weights_list) - 1):
        #linear layer
        current_input = linear_layer_forward(current_input, weights_list[i], bias_list[i])
        #activation
        current_input = act_func(current_input)
    
    #forward last layer without activation
    output = linear_layer_forward(current_input, weights_list[-1], bias_list[-1])
    return output

def mlp_backward(X, y, weights_list, bias_list, activation='relu'):
    """
    X: input data of shape (n_samples, n_features)
    y: true labels of shape (n_samples, n_outputs)
    weights_list: list of weight matrices for each layer
    bias_list: list of bias vectors for each layer
    activation: 'sigmoid' or 'relu'
    returns: weight_gradients, bias_gradients
    """
    n_samples = X.shape[0]

    # Forward pass to store activations
    if activation == 'relu':
        act_func = relu
    elif activation == 'sigmoid':
        act_func = sigmoid
    else:
        raise ValueError("Activation must be 'sigmoid' or 'relu'")
    activations = [X]
    current_input = X
    for i in range(len(weights_list) - 1):
        current_input = linear_layer_forward(current_input, weights_list[i], bias_list[i])
        current_input = act_func(current_input)
        activations.append(current_input)
    output = linear_layer_forward(current_input, weights_list[-1], bias_list[-1])
    activations.append(output)

    #TODO Backward pass to compute gradients
    weight_gradients = []
    bias_gradients = []
    dL_dA = (2 / n_samples) * (activations[-1] - y)  # MSE loss gradient
    for i in reversed(range(len(weights_list))):
        A_prev = activations[i]
        W = weights_list[i]

        # Gradient w.r.t. weights and bias
        dL_dW = np.dot(A_prev.T, dL_dA)
        dL_db = np.sum(dL_dA, axis=0)

        weight_gradients.insert(0, dL_dW)
        bias_gradients.insert(0, dL_db)

        if i > 0:  # If not the first layer
            # Backpropagate through activation
            if activation == 'relu':
                dA_prev = np.dot(dL_dA, W.T)
                dL_dA = dA_prev * (A_prev > 0)
            elif activation == 'sigmoid':
                dA_prev = np.dot(dL_dA, W.T)
                sig = sigmoid(A_prev)
                dL_dA = dA_prev * sig * (1 - sig)
    


    return weight_gradients, bias_gradients

# Test activation functions
print("Testing activation functions...")
x_test = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
relu_output = relu(x_test)
sigmoid_output = sigmoid(x_test)
print(f"ReLU output: {relu_output}")
print(f"Sigmoid output: {sigmoid_output}")
print("✓ Activation functions test passed!")

# Test linear layer
print("\nTesting linear layer...")
np.random.seed(42)
X_test = np.random.randn(5, 4)
weights_test = np.random.randn(4, 3)
bias_test = np.random.randn(3)
linear_output = linear_layer_forward(X_test, weights_test, bias_test)
print(f"Linear layer output shape: {linear_output.shape}")
assert linear_output.shape == (5, 3), "Linear layer output shape incorrect!"
print("✓ Linear layer test passed!")

# Test MLP forward pass
print("\nTesting MLP forward pass...")
np.random.seed(42)
n_samples, n_features = 10, 4
X = np.random.randn(n_samples, n_features)

# Create a 2-layer MLP: 4 -> 8 -> 1
weights_list = [
    np.random.randn(4, 8) * 0.1,
    np.random.randn(8, 1) * 0.1
]
bias_list = [
    np.zeros(8),
    np.zeros(1)
]

output_relu = mlp_forward(X, weights_list, bias_list, activation='relu')
output_sigmoid = mlp_forward(X, weights_list, bias_list, activation='sigmoid')
print(f"MLP output shape (ReLU): {output_relu.shape}")
print(f"MLP output shape (Sigmoid): {output_sigmoid.shape}")
assert output_relu.shape == (n_samples, 1), "MLP output shape incorrect!"
print("✓ MLP forward pass test passed!")

# Test backward pass
print("\nTesting MLP backward pass...")
y = np.random.randn(n_samples, 1)
w_grads, b_grads = mlp_backward(X, y, weights_list, bias_list, activation='relu')
print(f"Weight gradients shapes: {[g.shape for g in w_grads]}")
print(f"Bias gradients shapes: {[g.shape for g in b_grads]}")
assert len(w_grads) == len(weights_list), "Number of weight gradients doesn't match!"
assert len(b_grads) == len(bias_list), "Number of bias gradients doesn't match!"
print("✓ MLP backward pass test passed!")

