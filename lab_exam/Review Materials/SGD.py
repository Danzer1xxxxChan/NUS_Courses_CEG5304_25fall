import numpy as np

def sgd(params, grads, lr=0.01):
    """
    使用随机梯度下降（SGD）更新参数。
    
    参数：
        params: list[np.ndarray]
            待更新的参数列表，例如 [W1, b1, W2, b2]
        grads: list[np.ndarray]
            对应的梯度列表，例如 [dW1, db1, dW2, db2]
        lr: float
            学习率（learning rate）
    """
    for i in range(len(params)):
        params[i] -= lr * grads[i]

# 示例用法
if __name__ == "__main__":
    # 模拟参数
    W = np.array([[1.0, -1.0], [0.5, 2.0]])
    b = np.array([0.0, 0.0])

    # 模拟梯度
    dW = np.array([[0.1, -0.2], [0.05, 0.3]])
    db = np.array([0.01, -0.02])

    # 打包参数
    params = [W, b]
    grads = [dW, db]

    # 更新前
    print("Before update:", W, b, sep="\n")

    # 更新
    sgd(params, grads, lr=0.1)

    # 更新后
    print("After update:", W, b, sep="\n")

# 线性回归示例
import matplotlib.pyplot as plt

# 生成模拟数据
np.random.seed(0)
x_train = 2 * np.random.rand(100)
y_train = 4 + 3 * x_train + np.random.randn(100)
x_test = 2 * np.random.rand(50)
y_test = 4 + 3 * x_test + np.random.randn(50)

w = np.random.randn()
b = np.random.randn()
lr = 0.1
epochs = 1000

def compute_loss(y_true, y_pred):#MSE
    return np.mean((y_true - y_pred) ** 2)

def compute_gradients(x, y, w, b):
    y_pred = w * x + b
    dw = -2 * np.mean(x * (y - y_pred))
    db = -2 * np.mean(y - y_pred)
    return dw, db

for epoch in range(epochs):
    idx = np.random.randint(0, len(x_train))
    x_sample = x_train[idx]
    y_sample = y_train[idx]

    dw, db = compute_gradients(x_sample, y_sample, w, b)
    w -= lr * dw
    b -= lr * db
    if epoch % 100 == 0:
        y_pred = w * x_train + b
        loss = compute_loss(y_train, y_pred)
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

y_test_pred = w * x_test + b
test_loss = compute_loss(y_test, y_test_pred)
print(f"Test Loss: {test_loss:.4f}")



#implementation using pytorch
import torch
# 线性回归示例（使用PyTorch）
torch.manual_seed(0)
x_train_t = torch.rand(100) * 2
y_train_t = 4 + 3 * x_train_t + torch.randn(100)
x_test_t = torch.rand(50) * 2
y_test_t = 4 + 3 * x_test_t + torch.randn(50)
w_t = torch.randn(1, requires_grad=True)
b_t = torch.randn(1, requires_grad=True)
lr_t = 0.1
epochs_t = 1000

def compute_loss_t(y_true, y_pred):#MSE
    return torch.mean((y_true - y_pred) ** 2)   

for epoch in range(epochs_t):
    idx = torch.randint(0, len(x_train_t), (1,)).item()
    x_sample_t = x_train_t[idx:idx+1]
    y_sample_t = y_train_t[idx:idx+1]
    y_pred_t = w_t * x_sample_t + b_t
    loss_t = compute_loss_t(y_sample_t, y_pred_t)
    loss_t.backward()
    with torch.no_grad():
        w_t -= lr_t * w_t.grad
        b_t -= lr_t * b_t.grad
        w_t.grad.zero_()
        b_t.grad.zero_()
    if epoch % 100 == 0:
        y_pred_full_t = w_t * x_train_t + b_t
        loss_full_t = compute_loss_t(y_train_t, y_pred_full_t)
        print(f"[PyTorch] Epoch {epoch}, Loss: {loss_full_t.item():.4f}")

y_test_pred_t = w_t * x_test_t + b_t
test_loss_t = compute_loss_t(y_test_t, y_test_pred_t)
print(f"[PyTorch] Test Loss: {test_loss_t.item():.4f}")
