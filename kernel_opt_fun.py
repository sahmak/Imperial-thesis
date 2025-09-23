import torch
import gpytorch
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

def to_tensor(x):
    return torch.tensor(x, dtype=torch.float32)

# Custom MAPE calculation to handle small true values
def custom_mape(y_true, y_pred, epsilon=1e-3):
    import numpy as np
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100

def percentage_small_values(y_true, threshold=1e-3):
    import numpy as np
    small_value_count = np.sum(np.abs(y_true) < threshold)
    return (small_value_count / len(y_true)) * 100

def Sobol_sequence(lbd, ubd, power_no=13):
    """
    Create 2^power_no of inputs for sampling based on the lists
    of lbd (lower bound) and ubd (upper bound).
    """
    from scipy.stats import qmc
    sampler = qmc.Sobol(d = len(lbd), scramble = False)
    inputs = sampler.random_base2(m = power_no)
    inputs = qmc.scale(inputs, lbd, ubd)
    return inputs

def kernel_to_str(kernel):
    if isinstance(kernel, gpytorch.kernels.AdditiveKernel):
        return ' + '.join([kernel_to_str(k) for k in kernel.kernels])
    elif isinstance(kernel, gpytorch.kernels.ProductKernel):
        return ' * '.join([kernel_to_str(k) for k in kernel.kernels])
    else:
        return kernel.__class__.__name__

class MultiOutputGP(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, kernel, num_outputs=3):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), num_tasks=num_outputs
        )
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.ScaleKernel(kernel), 
            num_tasks=num_outputs, 
            rank=1
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)

def find_best_kernel(X, Y, input_dim=3, num_outputs=3, max_iterations=5):
    """
    Greedy tree search for multi-output kernel optimization following Liza's methodology.
    Y should be shape (n_samples, n_outputs) for 3 KPIs
    """
    # Convert to tensors
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    X_train = to_tensor(X_train)
    X_test = to_tensor(X_test)
    Y_train = to_tensor(Y_train)
    Y_test = to_tensor(Y_test)
    
    # Base kernels (like Liza's)
    base_kernels = [
        gpytorch.kernels.RBFKernel(),
        gpytorch.kernels.LinearKernel(),
        gpytorch.kernels.RQKernel(),
        gpytorch.kernels.PeriodicKernel()
    ]
    
    best_kernels_per_iteration = []
    
    for iteration in range(max_iterations):
        print(f"\n=== Iteration {iteration + 1} ===")
        best_mae = float('inf')
        best_kernel = None
        
        # Greedy approach: start from base kernels or previous best
        if iteration == 0:
            candidates = base_kernels
        else:
            candidates = [best_kernels_per_iteration[-1][0]]
        
        # Generate new kernel combinations
        new_kernels = []
        for candidate in candidates:
            for base_k in base_kernels:
                # Addition
                new_kernels.append(candidate + base_k)
                # Multiplication  
                new_kernels.append(candidate * base_k)
        
        # Test each kernel combination
        for kernel in new_kernels:
            try:
                # Multi-output likelihood
                likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=num_outputs)
                model = MultiOutputGP(X_train, Y_train, likelihood, kernel, num_outputs)
                
                # Quick training
                model.train()
                likelihood.train()
                optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
                mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
                
                for i in range(20):  # Quick optimization
                    optimizer.zero_grad()
                    output = model(X_train)
                    loss = -mll(output, Y_train)
                    loss.backward()
                    optimizer.step()
                
                # Evaluate
                model.eval()
                likelihood.eval()
                with torch.no_grad():
                    preds = model(X_test)
                    mean_preds = preds.mean.cpu().numpy()
                
                # Calculate average MAE across all outputs
                mae = np.mean([mean_absolute_error(Y_test[:, i], mean_preds[:, i]) 
                              for i in range(num_outputs)])
                
                print(f"Kernel: {kernel_to_str(kernel)}, MAE: {mae:.4f}")
                
                if mae < best_mae:
                    best_mae = mae
                    best_kernel = kernel
                    
            except Exception as e:
                print(f"Failed for kernel {kernel_to_str(kernel)}: {e}")
                continue
        
        if best_kernel is not None:
            best_kernels_per_iteration.append((best_kernel, best_mae))
            print(f"Best this iteration: {kernel_to_str(best_kernel)}, MAE: {best_mae:.4f}")
        else:
            print("No valid kernels found this iteration")
            break
    
    # Return the overall best kernel
    if best_kernels_per_iteration:
        final_best_kernel, final_best_mae = min(best_kernels_per_iteration, key=lambda x: x[1])
        return final_best_kernel, final_best_mae
    else:
        return base_kernels[0], float('inf')  # Fallback

def evaluate_metrics(Y_true, Y_pred):
    from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score
    """
    Evaluate classification metrics given the true and predicted labels.
    """
    cm = confusion_matrix(Y_true, Y_pred)
    print(cm)
    accuracy = accuracy_score(Y_true, Y_pred)
    recall = recall_score(Y_true, Y_pred, average='weighted')
    precision = precision_score(Y_true, Y_pred, average='weighted')
    f1 = f1_score(Y_true, Y_pred, average='weighted')
    
    metrics = {
        'Confusion Matrix': cm,
        'Accuracy': accuracy,
        'Recall': recall,
        'Precision': precision,
        'F1 Score': f1
    }
    return metrics

def save_pkl(data, save_name):
    """
    Saves .pkl file from of data in folder: tmp/
    """
    import pickle
    with open(save_name, 'wb') as handle:
        pickle.dump(data, handle, protocol = pickle.HIGHEST_PROTOCOL)
    print(f'File saved at: {save_name}')
    return None

def load_pkl(file_name):
    """
    Loads .pkl file from path: file_name
    """
    import pickle
    with open(file_name, 'rb') as handle:
        data = pickle.load(handle)
    print(f'Data loaded: {file_name}')
    return data