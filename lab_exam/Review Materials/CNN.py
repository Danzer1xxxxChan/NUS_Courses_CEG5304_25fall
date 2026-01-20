# ========== GPT numpy ==========
import numpy as np

# ------------------------------
# Utility functions
# ------------------------------
def softmax(x):
    exp = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp / np.sum(exp, axis=1, keepdims=True)

def cross_entropy_loss(pred, y_true):
    n = y_true.shape[0]
    log_likelihood = -np.log(pred[range(n), y_true] + 1e-9)
    return np.sum(log_likelihood) / n

def accuracy(pred, y_true):
    return np.mean(np.argmax(pred, axis=1) == y_true)

# ------------------------------
# Layers
# ------------------------------
class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, lr=0.01):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.lr = lr
        # Xavier init
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * np.sqrt(1. / (in_channels * kernel_size * kernel_size))
        self.b = np.zeros((out_channels, 1))
        
    def forward(self, x):
        self.x = x
        batch_size, in_c, in_h, in_w = x.shape
        k = self.kernel_size
        out_h, out_w = in_h - k + 1, in_w - k + 1
        out = np.zeros((batch_size, self.out_channels, out_h, out_w))
        for i in range(out_h):
            for j in range(out_w):
                region = x[:, :, i:i+k, j:j+k]
                out[:, :, i, j] = np.tensordot(region, self.W, axes=([1,2,3], [1,2,3])) + self.b.T
        return out
    
    def backward(self, d_out):
        x = self.x
        batch_size, in_c, in_h, in_w = x.shape
        k = self.kernel_size
        d_x = np.zeros_like(x)
        d_W = np.zeros_like(self.W)
        d_b = np.zeros_like(self.b)
        _, _, out_h, out_w = d_out.shape
        
        for i in range(out_h):
            for j in range(out_w):
                region = x[:, :, i:i+k, j:j+k]
                for n in range(batch_size):
                    d_W += d_out[n, :, i, j][:, None, None, None] * region[n]
                for oc in range(self.out_channels):
                    d_x[:, :, i:i+k, j:j+k] += d_out[:, oc, i, j][:, None, None, None] * self.W[oc]
        d_b = np.sum(d_out, axis=(0,2,3)).reshape(self.out_channels, 1)
        
        # Gradient descent update
        self.W -= self.lr * d_W / batch_size
        self.b -= self.lr * d_b / batch_size
        
        return d_x

class ReLU:
    def forward(self, x):
        self.mask = (x > 0)
        return x * self.mask
    
    def backward(self, d_out):
        return d_out * self.mask

class MaxPool2x2:
    def forward(self, x):
        self.x = x
        batch, ch, h, w = x.shape
        out = np.zeros((batch, ch, h//2, w//2))
        self.mask = np.zeros_like(x)
        for i in range(0, h, 2):
            for j in range(0, w, 2):
                region = x[:, :, i:i+2, j:j+2]
                max_vals = np.max(region, axis=(2,3), keepdims=True)
                self.mask[:, :, i:i+2, j:j+2] = (region == max_vals)
                out[:, :, i//2, j//2] = max_vals.squeeze(-1).squeeze(-1)
        return out
    
    def backward(self, d_out):
        d_x = np.zeros_like(self.x)
        batch, ch, h, w = self.x.shape
        for i in range(0, h, 2):
            for j in range(0, w, 2):
                d_x[:, :, i:i+2, j:j+2] = d_out[:, :, i//2, j//2][:, :, None, None] * self.mask[:, :, i:i+2, j:j+2]
        return d_x

class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)
    
    def backward(self, d_out):
        return d_out.reshape(self.shape)

class FullyConnected:
    def __init__(self, in_features, out_features, lr=0.01):
        self.W = np.random.randn(in_features, out_features) * np.sqrt(2. / in_features)
        self.b = np.zeros((1, out_features))
        self.lr = lr
        
    def forward(self, x):
        self.x = x
        return x @ self.W + self.b
    
    def backward(self, d_out):
        d_x = d_out @ self.W.T
        d_W = self.x.T @ d_out
        d_b = np.sum(d_out, axis=0, keepdims=True)
        self.W -= self.lr * d_W / self.x.shape[0]
        self.b -= self.lr * d_b / self.x.shape[0]
        return d_x

# ------------------------------
# Model
# ------------------------------
class SimpleCNN:
    def __init__(self, lr=0.01):
        self.conv = Conv2D(1, 8, 3, lr)
        self.relu = ReLU()
        self.pool = MaxPool2x2()
        self.flat = Flatten()
        self.fc = FullyConnected(8*13*13, 10, lr)
    
    def forward(self, x):
        out = self.conv.forward(x)
        out = self.relu.forward(out)
        out = self.pool.forward(out)
        out = self.flat.forward(out)
        out = self.fc.forward(out)
        self.out = softmax(out)
        return self.out
    
    def backward(self, y_true):
        batch_size = y_true.shape[0]
        d_out = self.out
        d_out[range(batch_size), y_true] -= 1
        d_out /= batch_size
        d = self.fc.backward(d_out)
        d = self.flat.backward(d)
        d = self.pool.backward(d)
        d = self.relu.backward(d)
        d = self.conv.backward(d)

# ------------------------------
# Example usage (dummy data)
# ------------------------------
if __name__ == "__main__":
    np.random.seed(0)
    cnn = SimpleCNN(lr=0.01)
    x = np.random.randn(4, 1, 28, 28)  # batch=4
    y = np.random.randint(0, 10, 4)

    for epoch in range(3):
        out = cnn.forward(x)
        loss = cross_entropy_loss(out, y)
        acc = accuracy(out, y)
        cnn.backward(y)
        print(f"Epoch {epoch+1}: loss={loss:.4f}, acc={acc:.2f}")


#GPT torch
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------
# CNN 模型定义
# ------------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 与 NumPy 版本对应：Conv2D(1, 8, 3)
        self.conv = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 8*(13*13) = 1352
        self.fc = nn.Linear(8 * 13 * 13, 10)
    
    def forward(self, x):
        x = self.conv(x)
        x = F.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.fc(x)
        out = F.softmax(x, dim=1)
        return out

# ------------------------------
# 训练示例
# ------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    model = SimpleCNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(4, 1, 28, 28)  # batch_size=4
    y = torch.randint(0, 10, (4,)) # 随机标签

    for epoch in range(3):
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        
        pred = out.argmax(dim=1)
        acc = (pred == y).float().mean()
        print(f"Epoch {epoch+1}: loss={loss.item():.4f}, acc={acc.item():.2f}")




# ========== Deep ML ==========
import numpy as np

def train_simple_cnn_with_backprop(X, y, epochs, learning_rate, kernel_size=3, num_filters=1):
    '''
    Trains a simple CNN with one convolutional layer, ReLU activation, flattening, and a dense layer with softmax output using backpropagation.

    Assumes X has shape (n_samples, height, width) for grayscale images and y is one-hot encoded with shape (n_samples, num_classes).

    Parameters:
    X : np.ndarray, input data
    y : np.ndarray, one-hot encoded labels
    epochs : int, number of training epochs
    learning_rate : float, learning rate for weight updates
    kernel_size : int, size of the square convolutional kernel
    num_filters : int, number of filters in the convolutional layer

    Returns:
    W_conv, b_conv, W_dense, b_dense : Trained weights and biases for the convolutional and dense layers
    '''
    n_samples, height, width = X.shape
    num_classes = y.shape[1]

    # Initialize weights and biases
    W_conv = np.random.randn(kernel_size, kernel_size, num_filters) * 0.01
    b_conv = np.zeros(num_filters)
    output_height = height - kernel_size + 1
    output_width = width - kernel_size + 1
    flattened_size = output_height * output_width * num_filters
    W_dense = np.random.randn(flattened_size, num_classes) * 0.01
    b_dense = np.zeros(num_classes)

    for epoch in range(epochs):
        for i in range(n_samples):  # Stochastic Gradient Descent with batch size 1
            # Forward pass
            # Convolutional layer
            Z_conv = np.zeros((output_height, output_width, num_filters))
            for k in range(num_filters):
                for p in range(output_height):
                    for q in range(output_width):
                        Z_conv[p, q, k] = np.sum(X[i, p:p+kernel_size, q:q+kernel_size] * W_conv[:, :, k]) + b_conv[k]
            A_conv = np.maximum(Z_conv, 0)  # ReLU activation
            A_flat = A_conv.flatten()  # Flatten the output

            # Dense layer
            Z_dense = np.dot(A_flat, W_dense) + b_dense
            exp_Z_dense = np.exp(Z_dense - np.max(Z_dense))  # Numerical stability for softmax
            A_dense = exp_Z_dense / np.sum(exp_Z_dense)

            # Backpropagation
            # Loss gradient for cross-entropy with softmax
            dZ_dense = A_dense - y[i]

            # Dense layer gradients
            dW_dense = np.outer(A_flat, dZ_dense)
            db_dense = dZ_dense
            dA_flat = np.dot(dZ_dense, W_dense.T)

            # Reshape and backprop through ReLU
            dA_conv = dA_flat.reshape(A_conv.shape)
            dZ_conv = dA_conv * (A_conv > 0).astype(float)

            # Convolutional layer gradients
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros(num_filters)
            for k in range(num_filters):
                db_conv[k] = np.sum(dZ_conv[:, :, k])
                for ii in range(kernel_size):
                    for jj in range(kernel_size):
                   
                        dW_conv[ii, jj, k] = np.sum(dZ_conv[:, :, k] * X[i, ii:ii+output_height, jj:jj+output_width])

            
# Update weights and biases
            W_conv -= learning_rate * dW_conv
            b_conv -= learning_rate * db_conv
            W_dense -= learning_rate * dW_dense
            b_dense -= learning_rate * db_dense

    return W_conv, b_conv, W_dense, b_dense


#中文注释

def train_simple_cnn_with_backprop(X, y, epochs, learning_rate, kernel_size=3, num_filters=1):
    '''
    训练一个最简版 CNN，只用 NumPy 实现前向传播 + 反向传播 + SGD。

    网络结构：
        输入（灰度图） → 卷积层（Conv + ReLU） → 展平（Flatten）
        → 全连接层（Dense + Softmax） → 交叉熵损失（CrossEntropy）

    参数:
        X : np.ndarray, 输入图像，形状 (n_samples, height, width)
        y : np.ndarray, 独热编码标签，形状 (n_samples, num_classes)
        epochs : int, 训练轮数
        learning_rate : float, 学习率
        kernel_size : int, 卷积核大小（方形）
        num_filters : int, 卷积层滤波器数量（默认1）

    返回:
        W_conv, b_conv, W_dense, b_dense : 训练后的卷积层和全连接层权重与偏置
    '''

    n_samples, height, width = X.shape
    num_classes = y.shape[1]

    # ========== 初始化参数 ==========
    # 卷积层权重 (kernel_size, kernel_size, num_filters)
    W_conv = np.random.randn(kernel_size, kernel_size, num_filters) * 0.01
    # 卷积层偏置 (每个filter一个偏置)
    b_conv = np.zeros(num_filters)

    # 计算卷积输出的高宽（不使用padding）
    output_height = height - kernel_size + 1
    output_width = width - kernel_size + 1
    # Flatten 后的长度
    flattened_size = output_height * output_width * num_filters

    # 全连接层权重与偏置
    W_dense = np.random.randn(flattened_size, num_classes) * 0.01
    b_dense = np.zeros(num_classes)

    # ========== 训练循环 ==========
    for epoch in range(epochs):
        for i in range(n_samples):  # 使用纯SGD（batch size = 1）

            # ----- 前向传播 -----

            # (1) 卷积层计算
            Z_conv = np.zeros((output_height, output_width, num_filters))
            for k in range(num_filters):                  # 对每个filter做卷积
                for p in range(output_height):            # 输出的每个行位置
                    for q in range(output_width):         # 输出的每个列位置
                        # 在输入图像上滑动窗口并计算加权和 + 偏置
                        Z_conv[p, q, k] = np.sum(
                            X[i, p:p+kernel_size, q:q+kernel_size] * W_conv[:, :, k]
                        ) + b_conv[k]

            # (2) ReLU 激活函数
            A_conv = np.maximum(Z_conv, 0)

            # (3) Flatten 展平
            A_flat = A_conv.flatten()

            # (4) 全连接层 + Softmax
            Z_dense = np.dot(A_flat, W_dense) + b_dense

            # 数值稳定的 softmax 实现
            exp_Z_dense = np.exp(Z_dense - np.max(Z_dense))
            A_dense = exp_Z_dense / np.sum(exp_Z_dense)

            # ----- 反向传播 -----

            # (1) softmax + 交叉熵的梯度
            dZ_dense = A_dense - y[i]  # shape: (num_classes,)

            # (2) Dense 层梯度
            dW_dense = np.outer(A_flat, dZ_dense)  # (flattened_size, num_classes)
            db_dense = dZ_dense                    # (num_classes,)
            dA_flat = np.dot(dZ_dense, W_dense.T)  # 传回 flatten 输入

            # (3) ReLU 反向传播
            dA_conv = dA_flat.reshape(A_conv.shape)           # 还原卷积层形状
            dZ_conv = dA_conv * (A_conv > 0).astype(float)    # ReLU 导数（>0 时传递梯度）

            # (4) 卷积层梯度
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros(num_filters)

            for k in range(num_filters):
                # 偏置梯度：对每个filter的梯度求和
                db_conv[k] = np.sum(dZ_conv[:, :, k])

                # 权重梯度：滑动输入窗口，与对应梯度相乘求和
                for ii in range(kernel_size):
                    for jj in range(kernel_size):
                        # 注意这里 X[i, ii:ii+output_height, jj:jj+output_width]
                        # 是“输入区域与输出梯度”的卷积对应关系
                        dW_conv[ii, jj, k] = np.sum(
                            dZ_conv[:, :, k] * X[i, ii:ii+output_height, jj:jj+output_width]
                        )

            # ----- 更新参数 (SGD) -----
            W_conv -= learning_rate * dW_conv
            b_conv -= learning_rate * db_conv
            W_dense -= learning_rate * dW_dense
            b_dense -= learning_rate * db_dense

    # 返回训练后的权重与偏置
    return W_conv, b_conv, W_dense, b_dense


