# ========== Deep ML ==========
#numpy
import numpy as np

def to_categorical(x, n_col=None):
    """
    Convert a 1-D array of class labels to a one-hot encoded 2-D array.
    
    Parameters:
        x: np.ndarray of shape (m,)
            Array of class labels (integers from 0 to n_col-1)
        n_col: int, optional
            Number of classes. If None, it will be inferred from x.
    
    Returns:
        np.ndarray of shape (m, n_col)
            One-hot encoded representation of x.
    """
    x = np.asarray(x).flatten()
    if n_col is None:
        n_col = np.max(x) + 1
    one_hot = np.zeros((x.shape[0], n_col))
    one_hot[np.arange(x.shape[0]), x] = 1
    return one_hot

#torch
import torch
from typing import Optional
import torch.nn.functional as F

def to_categorical(x: torch.Tensor, n_col: Optional[int] = None) -> torch.Tensor:
    """
    Convert a 1-D tensor of class labels to a one-hot encoded 2-D tensor.

    Parameters:
        x: torch.Tensor of shape (m,)
            Array of class labels (integers from 0 to n_col-1)
        n_col: int, optional
            Number of classes. If None, it will be inferred from x.

    Returns:
        torch.Tensor of shape (m, n_col)
            One-hot encoded representation of x.
    """
    x = x.flatten()
    if n_col is None:
        n_col = x.max().item() + 1
    one_hot = torch.zeros(x.shape[0], n_col, dtype=torch.float32)
    one_hot[torch.arange(x.shape[0]), x] = 1
    return one_hot


def to_categorical(x: torch.Tensor, n_col: Optional[int] = None) -> torch.Tensor:
    """
    Perform one-hot encoding on a 1D integer tensor `x`. If `n_col` is not provided, infer it from the max value in `x`.
    """
    # Hint: You can use torch.nn.functional.one_hot
    if n_col is None:
        n_col = x.max().item() + 1
    return F.one_hot(x, num_classes=n_col).float()



# ========== Smooth one-hot encoding ==========
#numpy
def smooth_one_hot(x, n_col=None, smoothing=0.1):
    """
    Convert integer class labels to smooth one-hot encoded vectors.
    
    Parameters:
        x: np.ndarray of shape (m,)
            Array of class labels (integers).
        n_col: int, optional
            Number of classes. If None, inferred from x.
        smoothing: float, optional (default=0.1)
            Smoothing factor between 0 and 1.
    
    Returns:
        np.ndarray of shape (m, n_col)
            Smooth one-hot encoded representation of x.
    """
    x = np.asarray(x).flatten()
    if n_col is None:
        n_col = np.max(x) + 1
    
    one_hot = np.zeros((x.shape[0], n_col))
    one_hot[np.arange(x.shape[0]), x] = 1
    
    smooth = one_hot * (1 - smoothing) + (smoothing / n_col)
    return smooth
#torch
def smooth_one_hot(x: torch.Tensor, n_col: Optional[int] = None, smoothing: float = 0.1) -> torch.Tensor:
    """
    Convert integer class labels to smooth one-hot encoded vectors (label smoothing).
    
    Parameters:
        x: torch.Tensor of shape (m,)
            Tensor of integer class labels.
        n_col: int, optional
            Number of classes. If None, inferred from x.
        smoothing: float, optional (default=0.1)
            Smoothing factor between 0 and 1.
    
    Returns:
        torch.Tensor of shape (m, n_col)
            Smooth one-hot encoded representation of x.
    """
    if n_col is None:
        n_col = x.max().item() + 1

    one_hot = F.one_hot(x, num_classes=n_col).float()
    smooth = one_hot * (1 - smoothing) + (smoothing / n_col)
    return smooth

# ========== Cross Entropy with Smooth One-Hot ==========
#numpy
def cross_entropy_with_smooth_one_hot(logits, targets, smoothing=0.1):
    """
    Compute cross-entropy loss using smooth one-hot labels.

    Parameters:
        logits: np.ndarray of shape (batch, num_classes)
            Raw model outputs before softmax.
        targets: np.ndarray of shape (batch,) — integer labels.
        smoothing: float, optional
            Label smoothing factor.

    Returns:
        float — mean cross entropy loss.
    """
    n_classes = logits.shape[1]
    smooth_labels = smooth_one_hot(targets, n_classes, smoothing)
    log_probs = logits - np.log(np.sum(np.exp(logits), axis=1, keepdims=True))
    loss = -np.sum(smooth_labels * log_probs, axis=1).mean()
    return loss

#torch
#在 PyTorch 中，nn.CrossEntropyLoss 默认要求输入是 logits，标签是 整数类别索引，不支持 “平滑后的 soft label”。因此我们要自己实现一个 支持 smooth one-hot（soft label） 的交叉熵函数。
def cross_entropy_with_smooth_one_hot(logits, targets, smoothing=0.1):
    """
    Cross-entropy loss with label smoothing (PyTorch version).

    Parameters:
        logits: torch.Tensor of shape (batch, num_classes)
            Model outputs before softmax.
        targets: torch.Tensor of shape (batch,)
            Ground truth integer class indices.
        smoothing: float
            Label smoothing factor.

    Returns:
        torch.Tensor — scalar loss.
    """
    num_classes = logits.size(1)
    with torch.no_grad():
        smooth_labels = F.one_hot(targets, num_classes).float()
        smooth_labels = smooth_labels * (1 - smoothing) + smoothing / num_classes

    log_probs = F.log_softmax(logits, dim=1)
    loss = -(smooth_labels * log_probs).sum(dim=1).mean()
    return loss