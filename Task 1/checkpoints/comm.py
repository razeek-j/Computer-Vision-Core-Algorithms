import torch  # Import the main PyTorch library for deep learning.
import torch.nn as nn  # Import the neural network modules (layers, loss).
import torch.optim as optim  # Import optimizers like Adam to update weights.
from torch.utils.data import DataLoader, TensorDataset  # Import tools to handle data batching.
import pandas as pd  # Import Pandas to read the CSV files.
import time  # Import time to track how long training takes.
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # Import metrics for grading.

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")  # Automatically pick the fastest hardware (GPU or CPU).

def get_data(path, shuffle=False):
    df = pd.read_csv(path, header=None)  # Read the CSV file without a header row.
    x = torch.tensor(df.iloc[:, 1:].values / 255.0, dtype=torch.float32).view(-1, 1, 28, 28)  # Load pixels, normalize to 0-1, and reshape to 28x28 images.
    y = torch.tensor(df.iloc[:, 0].values, dtype=torch.long)  # Extract the first column as the integer labels.
    return DataLoader(TensorDataset(x, y), batch_size=64, shuffle=shuffle)  # Wrap data in a loader to handle batching and shuffling.

class Net(nn.Module):
    def __init__(self, n_conv=2, n_dense=2):
        super().__init__()  # Initialize the parent PyTorch module.
        layers, c = [], 1  # Start an empty list for layers and set input channels to 1.
        for i in range(n_conv):  # Loop to create the requested number of convolutional layers.
            c_out = min(32 * (2**i), 128)  # Calculate output channels, doubling depth each layer.
            layers += [nn.Conv2d(c, c_out, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2)]  # Stack a Conv layer, ReLU activation, and MaxPool.
            c = c_out  # Update input channels for the next layer.
        self.feat = nn.Sequential(*layers)  # Pack these layers into a sequential feature extractor.
        
        final_img_size = 28 // (2 ** n_conv)  # Calculate the image size after repeated pooling halves it.
        layers, f_in = [nn.Flatten()], c * final_img_size * final_img_size  # Start classifier with Flatten and calc input inputs.
        for i in range(n_dense):  # Loop to create the requested number of dense layers.
            f_out = 10 if i == n_dense - 1 else max(128 // (2**i), 32)  # Final output must be 10, otherwise shrink hidden layers.
            layers += [nn.Linear(f_in, f_out)] + ([nn.ReLU()] if i < n_dense - 1 else [])  # Add Linear layer and ReLU (except for output).
            f_in = f_out  # Update input size for the next layer.
        self.clf = nn.Sequential(*layers)  # Pack these layers into the sequential classifier.

    def forward(self, x): return self.clf(self.feat(x))  # Pass input through feature extractor then classifier.

def train_eval(model, tr_load, te_load, epochs=5, verbose=True):
    opt, criterion = optim.Adam(model.parameters(), lr=0.001), nn.CrossEntropyLoss()  # Set up Adam optimizer and Cross Entropy loss.
    t0 = time.time()  # Start the timer.
    
    for e in range(epochs):  # Loop through the dataset for the specified number of epochs.
        model.train()  # Switch model to training mode (enables gradients).
        for x, y in tr_load:  # Iterate through batches of training data.
            opt.zero_grad(); criterion(model(x.to(DEVICE)), y.to(DEVICE)).backward(); opt.step()  # Reset grads, calc loss, backprop, update weights.
            
    model.eval()  # Switch model to evaluation mode (stops updating weights).
    preds, true = [], []  # Create lists to store predictions and actual labels.
    with torch.no_grad():  # Disable gradient calculation to save memory/speed.
        for x, y in te_load:  # Iterate through the test data.
            preds += model(x.to(DEVICE)).argmax(1).tolist()  # Predict class with highest score and add to list.
            true += y.tolist()  # Add actual labels to list.
            
    acc = accuracy_score(true, preds) * 100  # Calculate the overall accuracy percentage.
    mac = f1_score(true, preds, average='macro') * 100  # Calculate the average F1 score across classes.
    wtd = f1_score(true, preds, average='weighted') * 100  # Calculate F1 score weighted by class size.
    
    if verbose:  # If verbose mode is on, print detailed reports.
        print(f"Time: {time.time()-t0:.1f}s | Acc: {acc:.2f}%")  # Print time taken and accuracy.
        print(confusion_matrix(true, preds))  # Print the confusion matrix.
        print(classification_report(true, preds))  # Print the full classification report.
        torch.save(model.state_dict(), 'mnist_cnn.pth')  # Save the trained model weights to a file.
    
    return acc, mac, wtd, time.time()-t0  # Return metrics for the variation script.

if __name__ == "__main__":
    print(f"Running Baseline on {DEVICE}...")  # Print which hardware is being used.
    train_eval(Net(2, 2).to(DEVICE), get_data('mnist_train.csv', True), get_data('mnist_test.csv'), 5)  # Run the baseline training loop.