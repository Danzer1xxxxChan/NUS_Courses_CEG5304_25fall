import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import copy

#TODO:Implement MixUp function
def mixup(X, Y, alpha=0.8):
    n=X.shape[0]
    lambda_ = np.random.beta(alpha, alpha,n)
    indices = np.random.permutation(n)

    X_mixup = copy.deepcopy(X)
    Y_mixup = copy.deepcopy(Y)
    for i in range(n):
        j = indices[i]
        X_mixup[i] = lambda_[i] * X[i] + (1 - lambda_[i]) * X[j]
        Y_mixup[i] = lambda_[i] * Y[i] + (1 - lambda_[i]) * Y[j]
    return X_mixup, Y_mixup

#TODO:Implement CutMix function
def cutmix(X, Y, alpha=0.8):
    n = X.shape[0]
    lambda_ = np.random.beta(alpha, alpha,n)
    indices = np.random.permutation(n)
    X_cutmix = copy.deepcopy(X)
    Y_cutmix = copy.deepcopy(Y)

    x_min, y_min = X.min(axis=0)
    x_max, y_max = X.max(axis=0)
    
    center_x = np.random.uniform(x_min, x_max, n)
    center_y = np.random.uniform(y_min, y_max, n)
    #lambda sqrt
    lambda_ = np.sqrt(1 - lambda_)

    #batch compute the size of the box
    box_w= (x_max - x_min) * lambda_
    box_h= (y_max - y_min) * lambda_

    #batch compute the boundries
    x1 = np.clip((center_x - box_w / 2).astype(int), 0, X.shape[1]-1)
    y1 = np.clip((center_y - box_h / 2).astype(int), 0, X.shape[1]-1)
    x2 = np.clip((center_x + box_w / 2).astype(int), 0, X.shape[1]-1)
    y2 = np.clip((center_y + box_h / 2).astype(int), 0, X.shape[1]-1)

    #compute mask and apply replacement and batch replace the selected points
    for i in range(n):
        j = indices[i]
        mask_x = (X[i, 0] >= x1[i]) & (X[i, 0] <= x2[i])
        mask_y = (X[i, 1] >= y1[i]) & (X[i, 1] <= y2[i])
        mask = mask_x & mask_y
        X_cutmix[i, mask] = X[j, mask]
        Y_cutmix[i] = lambda_[i] * Y[i] + (1 - lambda_[i]) * Y[j]

    return X_cutmix, Y_cutmix


# Generate 2D data with 4 cluster centers
def generate_data(n_samples=500, std=0.8):
    centers = [(-2, -2), (2, -2), (-2, 2), (2, 2)]
    X, Y = make_blobs(n_samples=n_samples, centers=centers, cluster_std=std, random_state=42)
    return X, Y

# Generate Data
X, Y = generate_data()

X_mixup, Y_mixup = mixup(X, Y)
X_cutmix, Y_cutmix = cutmix(X, Y)

fig, ax = plt.subplots(1, 3, figsize=(15, 5))

# Raw Data Visualisation
ax[0].scatter(X[:, 0], X[:, 1], c=Y, cmap='coolwarm', alpha=0.8)
ax[0].set_title("Original Data")

# MixUp Visualisation
ax[1].scatter(X_mixup[:, 0], X_mixup[:, 1], c=Y_mixup, cmap='coolwarm', alpha=0.8)
ax[1].set_title("MixUp Data")

# CutMix Visualisation
ax[2].scatter(X_cutmix[:, 0], X_cutmix[:, 1], c=Y_cutmix, cmap='coolwarm', alpha=0.8)
ax[2].set_title("CutMix Data")

plt.show()