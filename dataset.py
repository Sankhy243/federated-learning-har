import os
import zipfile
import urllib.request
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
DATA_DIR = "./data"

class HARDataset(Dataset):
    def __init__(self, data_x, data_y):
        self.x = torch.tensor(data_x, dtype=torch.float32)
        self.y = torch.tensor(data_y, dtype=torch.long) - 1 # Classes are 1-6, shift to 0-5

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def download_and_extract():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    zip_path = os.path.join(DATA_DIR, "UCI_HAR.zip")
    
    if not os.path.exists(zip_path):
        print("Downloading UCI HAR dataset...")
        urllib.request.urlretrieve(DATA_URL, zip_path)
        print("Download complete.")
        
    extract_dir = os.path.join(DATA_DIR, "UCI HAR Dataset")
    if not os.path.exists(extract_dir):
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        print("Extraction complete.")
    
    return extract_dir

def load_har_data(extract_dir, train=True):
    folder = "train" if train else "test"
    
    # Load raw inertial signals (using Total Acceleration and Gyroscope)
    signals = [
        "total_acc_x_", "total_acc_y_", "total_acc_z_",
        "body_gyro_x_", "body_gyro_y_", "body_gyro_z_"
    ]
    
    loaded_signals = []
    for signal in signals:
        filename = os.path.join(extract_dir, folder, "Inertial Signals", f"{signal}{folder}.txt")
        # Load from text file, lines contain space-separated floats
        with open(filename, 'r') as f:
            data = [list(map(float, line.strip().split())) for line in f]
        loaded_signals.append(data)
    
    # Shape: (Num_samples, Num_signals, Sequence_length) -> (Num_samples, Sequence_length, Num_signals)
    X = np.transpose(np.array(loaded_signals), (1, 2, 0))
    
    # Load labels   
    y_path = os.path.join(extract_dir, folder, f"y_{folder}.txt")
    with open(y_path, 'r') as f:
        y = [int(line.strip()) for line in f]
        
    return X, np.array(y)

def get_dataloaders(num_clients=10, batch_size=32):
    extract_dir = download_and_extract()
    
    X_train, y_train = load_har_data(extract_dir, train=True)
    X_test, y_test = load_har_data(extract_dir, train=False)
    
    full_train_dataset = HARDataset(X_train, y_train)
    test_dataset = HARDataset(X_test, y_test)
    
    # Split train data among clients
    split_size = len(full_train_dataset) // num_clients
    splits = [split_size] * num_clients
    splits[-1] += len(full_train_dataset) - sum(splits) # Add remainder to last client
    
    client_datasets = random_split(full_train_dataset, splits)
    
    client_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=True) for ds in client_datasets]
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return client_loaders, test_loader