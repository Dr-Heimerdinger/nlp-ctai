import torch
import numpy as np

class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.0, verbose=False, path="checkpoint.pth"):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.path = path
        self.counter = 0
        self.best_loss = np.inf
        self.early_stop = False

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
            if self.verbose:
                print(f"Validation loss reduced, model saved to {self.path}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"Validation loss increased ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, model):
        torch.save(model.state_dict(), self.path)

    def load_checkpoint(self, model):
        model.load_state_dict(torch.load(self.path))
