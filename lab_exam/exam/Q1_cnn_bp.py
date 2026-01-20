import numpy as np

# ----- A tiny CNN wrapper (provided) -----
class SimpleCNN:
    def __init__(self, kernel_shape, stride=1, seed=42):
        rng = np.random.default_rng(seed)
        self.kernel = rng.normal(0.0, 0.01, size=kernel_shape)
        self.stride = stride

    def forward(self, X):
        self.X = X
        self.out = conv_forward(X, self.kernel, self.stride)
        return self.out

    def backward(self, d_out):
        dX, dW = conv_backward(d_out, self.X, self.kernel, self.stride)
        self.dW = dW
        return dX
def conv_forward(X, kernel, stride):
    """
    A simple 2D convolution forward pass (no padding).
    Args: 
        X: np.ndarray Input image of shape (H, W)
        kernel: np.ndarray Convolution kernel of shape (f, f)
        stride: int Stride for the convolution
    Returns:
        out: Output feature map after convolution shape (H_out, W_out)
    """
    H, W = X.shape
    f, _ = kernel.shape
    H_out = (H - f) // stride + 1
    W_out = (W - f) // stride + 1
    out = np.zeros((H_out, W_out))

    for i in range(H_out):
        for j in range(W_out):
            h_start = i * stride
            w_start = j * stride
            out[i, j] = np.sum(X[h_start:h_start+f, w_start:w_start+f] * kernel)
    return out
def conv_backward(d_out, X, kernel, stride):
    """
    A simple 2D convolution backward pass (no padding
    Args:
        d_out: np.ndarray Upstream gradient of shape (H_out, W_out)
        X: np.ndarray Input image of shape (H, W)
        kernel: np.ndarray Convolution kernel of shape (f, f)
        stride: int Stride for the convolution
    Returns:
        dX: Gradient w.r.t. input X, shape (H, W)
        dW: Gradient w.r.t. kernel, shape (f, f)
    """
    H, W = X.shape
    f, _ = kernel.shape
    H_out, W_out = d_out.shape

    dX = np.zeros_like(X)
    dW = np.zeros_like(kernel)

    for i in range(H_out):
        for j in range(W_out):
            h_start = i * stride
            w_start = j * stride

            # Gradient w.r.t. input X
            dX[h_start:h_start+f, w_start:w_start+f] += kernel * d_out[i, j]

            # Gradient w.r.t. kernel
            dW += X[h_start:h_start+f, w_start:w_start+f] * d_out[i, j]

    return dX, dW

# ----- Numerical gradient checking (provided) -----
def numerical_gradient(cnn, X, d_out, param='kernel', epsilon=1e-5):
    """
    Finite-difference gradient of sum(out * d_out) w.r.t. `param`.
    param in {'kernel', 'input'}.
    """
    param_matrix = cnn.kernel if param == 'kernel' else X
    num_grad = np.zeros_like(param_matrix)
    it = np.nditer(param_matrix, flags=['multi_index'], op_flags=['readwrite'])

    while not it.finished:
        idx = it.multi_index
        original_value = param_matrix[idx]

        param_matrix[idx] = original_value + epsilon
        plus = conv_forward(X if param == 'kernel' else param_matrix, cnn.kernel if param == 'kernel' else cnn.kernel, cnn.stride)
        plus_loss = np.sum(plus * d_out)

        param_matrix[idx] = original_value - epsilon
        minus = conv_forward(X if param == 'kernel' else param_matrix, cnn.kernel if param == 'kernel' else cnn.kernel, cnn.stride)
        minus_loss = np.sum(minus * d_out)

        num_grad[idx] = (plus_loss - minus_loss) / (2 * epsilon)
        param_matrix[idx] = original_value
        it.iternext()
    return num_grad

# ========== (c) Testing script and PRESNT YOUR OUTPUT ==========
if __name__ == "__main__":
    np.random.seed(0)

    X = np.array([
        [ 1,  2,  3,  4,  5],
        [ 6,  7,  8,  9, 10],
        [11, 12, 13, 14, 15],
        [16, 17, 18, 19, 20],
        [21, 22, 23, 24, 25]
    ], dtype=float)

    kernel_shape = (3, 3)
    stride = 2

    cnn = SimpleCNN(kernel_shape, stride)
    out = cnn.forward(X)

    d_out = np.array([
        [1, 2],
        [3, 4]
    ], dtype=float)

    # Backward (uses your implementation)
    dX = cnn.backward(d_out)

    # Numerical checks (provided)
    num_grad_kernel = numerical_gradient(cnn, X, d_out, param='kernel')
    num_grad_input  = numerical_gradient(cnn, X, d_out, param='input')

    # Compare (after you implement forward/backward)
    print("Analytical dW:\n", cnn.dW)
    print("Numerical dW:\n", num_grad_kernel)

    rel_err_dw = np.abs(cnn.dW - num_grad_kernel) / (np.maximum(np.abs(cnn.dW), np.abs(num_grad_kernel)) + 1e-8)
    print("Max relative error dW:", np.max(rel_err_dw))

    print("\nAnalytical dX:\n", dX)
    print("Numerical dX:\n", num_grad_input)

    rel_err_dx = np.abs(dX - num_grad_input) / (np.maximum(np.abs(dX), np.abs(num_grad_input)) + 1e-8)
    print("Max relative error dX:", np.max(rel_err_dx))

