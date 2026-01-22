import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import time
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

def get_data(path, shuffle=False):
    df = pd.read_csv(path, header=None)
    x = torch.tensor(df.iloc[:, 1:].values / 255.0, dtype=torch.float32).view(-1, 1, 28, 28)
    y = torch.tensor(df.iloc[:, 0].values, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=64, shuffle=shuffle)

class Net(nn.Module):
    def __init__(self, n_conv=2, n_dense=2):
        super().__init__()
        layers, c = [], 1
        for i in range(n_conv):
            c_out = min(32 * (2**i), 128)
            layers += [nn.Conv2d(c, c_out, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2)]
            c = c_out
        self.feat = nn.Sequential(*layers)
        
        final_img_size = 28 // (2 ** n_conv)
        layers, f_in = [nn.Flatten()], c * final_img_size * final_img_size
        for i in range(n_dense):
            f_out = 10 if i == n_dense - 1 else max(128 // (2**i), 32)
            layers += [nn.Linear(f_in, f_out)] + ([nn.ReLU()] if i < n_dense - 1 else [])
            f_in = f_out
        self.clf = nn.Sequential(*layers)

    def forward(self, x): return self.clf(self.feat(x))

def train_eval(model, tr_load, te_load, epochs=5, verbose=True):
    opt, criterion = optim.Adam(model.parameters(), lr=0.001), nn.CrossEntropyLoss()
    t0 = time.time()
    
    for e in range(epochs):
        model.train()
        for x, y in tr_load:
            opt.zero_grad(); criterion(model(x.to(DEVICE)), y.to(DEVICE)).backward(); opt.step()
            
    model.eval()
    preds, true = [], []
    with torch.no_grad():
        for x, y in te_load:
            preds += model(x.to(DEVICE)).argmax(1).tolist()
            true += y.tolist()
            
    acc = accuracy_score(true, preds) * 100
    mac = f1_score(true, preds, average='macro') * 100
    wtd = f1_score(true, preds, average='weighted') * 100
    
    if verbose:
        print(f"Time: {time.time()-t0:.1f}s | Acc: {acc:.2f}%")
        print(confusion_matrix(true, preds))
        print(classification_report(true, preds))
        torch.save(model.state_dict(), 'mnist_cnn.pth')
    
    return acc, mac, wtd, time.time()-t0

if __name__ == "__main__":
    print(f"Running Baseline on {DEVICE}...")
    train_eval(Net(2, 2).to(DEVICE), get_data('mnist_train.csv', True), get_data('mnist_test.csv'), 5)