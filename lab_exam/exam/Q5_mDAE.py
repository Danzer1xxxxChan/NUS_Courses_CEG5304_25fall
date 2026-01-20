import torchvision, torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

def fit_mdae(X_train, p, lambda_reg):
    """
    use the closed-form solution to train a marginalized Denoising Autoencoder (mDAE).
    
    Parameters:
        X_train (np.array): Training data of shape (N, D).
        p (float): Corruption probability (between 0 and 1).
        lambda_reg (float): L2 regularization parameter.
        
    Returns:
    W(np.array): Weight matrix of shape (D, D).
    q(np.array): Corruption probability vector of shape (D,).
    """
    X_train = X_train.T
    D, N = X_train.shape
    D_plus_1 = D + 1

    #TODO: Implement mDAE using formulas
    mu = np.mean(X_train, axis=1, keepdims=True)
    X_centered = X_train - mu
    Sigma = np.cov(X_centered)
    Sigma_inv = np.linalg.inv(Sigma + lambda_reg * np.eye(D))
    W = Sigma_inv @ X_centered
    q = (1 - p) * np.mean(X_centered ** 2, axis=1)


    #END TODO
    W = np.eye(D_plus_1)  # Placeholder
    q = np.ones(D_plus_1)  # Placeholder
    print(f"Training completed. W shape: {W.shape}, q shape: {q.shape}")
    return W, q

def reconstruct_mdae(X_clean, W, q):
    """
    Reconstruct input data X using the trained mDAE parameters W and q.
    
    Parameters:
        X_clean (np.array): Input data of shape (N_test, D).
        W (np.array): Weight matrix of shape (D+1, D+1).
        q (np.array): Corruption probability vector of shape (D+1,).
    Returns:
        X_recon (np.array): Reconstructed data of shape (N_test, D).
    """
    X = X_clean.T
    D, N_test = X.shape

    #TODO: Implement reconstruction formula
    X_recon = np.zeros_like(X)
    for i in range(N_test):
        x = X[:, i]
        x_corrupted = x * np.random.binomial(1, 1 - q[:-1], size=x.shape)
        x_corrupted_aug = np.concatenate(([1], x_corrupted))
        x_recon_aug = W @ x_corrupted_aug
        X_recon[:, i] = x_recon_aug[1:]

    X_recon = X_recon.T
    return X_recon


# --- Helper Function (No changes needed) ---
def visualize_results(X_orig, X_recon, p, n_images=10):
    """
    Visualizes original, randomly corrupted, and reconstructed images.
    """
    plt.figure(figsize=(n_images * 2, 4))
    
    # Select random image indices
    indices = np.random.choice(len(X_orig), n_images, replace=False)
    
    for i, idx in enumerate(indices):
        orig_img = X_orig[idx]
        recon_img = X_recon[idx]
        
        # Create one random corruption for visualization
        corruption_mask = np.random.binomial(1, 1-p, size=orig_img.shape)
        corrupted_img = orig_img * corruption_mask
        
        # 1. Original
        ax = plt.subplot(3, n_images, i + 1)
        ax.imshow(orig_img.reshape(28, 28), cmap='gray')
        ax.set_title("Original")
        ax.axis('off')
        
        # 2. Corrupted (for show)
        ax = plt.subplot(3, n_images, i + 1 + n_images)
        ax.imshow(corrupted_img.reshape(28, 28), cmap='gray')
        ax.set_title(f"Corrupted")
        ax.axis('off')
        
        # 3. mDAE Reconstructed
        ax = plt.subplot(3, n_images, i + 1 + 2 * n_images)
        ax.imshow(recon_img.reshape(28, 28), cmap='gray')
        ax.set_title("mDAE Reconstructed")
        ax.axis('off')
        
    plt.tight_layout()
    plt.show()

def dataset_to_numpy(dataset, batch_size=256):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    xs = []
    ys = []
    for batch in loader:
        # batch can be (x, y) or just x depending on your dataset
        if isinstance(batch, (list, tuple)):
            x, y = batch
            xs.append(x)
            ys.append(y)
        else:
            x = batch
            xs.append(x)

    X = torch.cat(xs, dim=0).cpu().numpy()
    X = X.reshape(len(X), -1)
    if ys:  # we actually had labels
        y = torch.cat(ys, dim=0).cpu().numpy()
        return X, y
    else:
        return X

mnist = torchvision.datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=torchvision.transforms.ToTensor()
)

X, y = dataset_to_numpy(mnist, batch_size=512)

def evaluate_results(X_orig, X_recon, p):
    """
    Evaluates reconstruction quality using pixel-level L2 distance.
    
    Parameters:
    X_orig (np.array): Original test data, shape (N, D).
    X_recon (np.array): Reconstructed test data, shape (N, D).
    p (float): Corruption probability used during training.
    """
    # Calculate pixel-level L2 distance for each sample
    l2_distances = np.sqrt(np.sum((X_orig - X_recon) ** 2, axis=1))
    
    # Calculate mean L2 distance
    mean_l2 = np.mean(l2_distances)
    
    print("\n" + "="*60)
    print("Reconstruction Evaluation (Pixel-level L2 Distance)")
    print("="*60)
    print(f"\nMean L2 Distance: {mean_l2:.6f}")
    print(f"Std L2 Distance:  {np.std(l2_distances):.6f}")
    print(f"Min L2 Distance:  {np.min(l2_distances):.6f}")
    print(f"Max L2 Distance:  {np.max(l2_distances):.6f}")
    print("="*60 + "\n")


# --- Main Program (No changes needed) ---
if __name__ == "__main__":
    
    # --- 1. Load and Prepare Data ---
    print("[Main] Loading MNIST data...")
    
    # Normalize pixels from [0, 255] to [0, 1]
    X = X / 255.0
    
    # Use a subset for faster training
    N_TRAIN = 10000
    X_train = X[:N_TRAIN]
    
    # Use a subset for testing
    N_TEST = 100
    X_test = X[N_TRAIN : N_TRAIN + N_TEST]
    
    print(f"[Main] Data loaded. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # --- 2. Set Parameters and Train ---

    CORRUPTION_PROB = 0.25  # (p)
    REGULARIZATION = 1e-5   # (λ)
    
    W_mdae, q_vec = fit_mdae(X_train, p=CORRUPTION_PROB, lambda_reg=REGULARIZATION)
    
    # --- 3. Reconstruct Images ---
    print("[Main] Reconstructing test images...")
    X_reconstructed = reconstruct_mdae(X_test, W_mdae, q_vec)
    
    
    # --- 4. Visualize ---
    print("[Main] Displaying results...")
    if not np.all(X_reconstructed == X_test): # Don't show if functions aren't implemented
        visualize_results(X_test, X_reconstructed, p=CORRUPTION_PROB, n_images=10)
    else:
        print("\n[Main] Functions not implemented. Skipping visualization.")
    
    
    # --- 5. Evaluate Results (Text-based metrics) ---
    print("[Main] Evaluating reconstruction quality...")
    if not np.allclose(X_reconstructed, X_test, atol=1e-6):  # Check if functions are implemented
        # Text-based evaluation
        evaluate_results(X_test, X_reconstructed, p=CORRUPTION_PROB)
    else:
        print("\n[Main] Warning: Reconstruction is identical to input.")
        print("[Main] Functions may not be implemented correctly.")
        print("[Main] Skipping evaluation.")

