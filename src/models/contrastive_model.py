import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel
from sklearn.metrics import cohen_kappa_score
import numpy as np
import os, gc

from utils.contrastive_loss import SupConLoss
from utils.tools import EarlyStopping
from data.load_dataset import load_data
from data.custom_dataset import EssayDataset
from models.run import load_tokenizer

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def free_cuda_mem():
    gc.collect()
    try:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except:
        pass


class ModernBERT_Contrastive(nn.Module):
    def __init__(self, model_id="answerdotai/ModernBERT-base", embedding_dim=768, proj_dim=128):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        self.projection_head = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Linear(256, proj_dim)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        projected = self.projection_head(cls_embedding)
        return nn.functional.normalize(projected, dim=-1)


def run(model_id="answerdotai/ModernBERT-base", num_epochs=10, batch_size=16, lr=5e-5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data & tokenizer
    X_train, y_train, X_val, y_val, X_test, y_test, _ = load_data()
    tokenizer = load_tokenizer(model_id)

    train_loader = DataLoader(EssayDataset(X_train, y_train, tokenizer), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(EssayDataset(X_val, y_val, tokenizer), batch_size=batch_size)
    test_loader = DataLoader(EssayDataset(X_test, y_test, tokenizer), batch_size=batch_size)

    # Model, loss, optimizer
    model = ModernBERT_Contrastive(model_id).to(device)
    criterion = SupConLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    stopper = EarlyStopping(patience=3, verbose=True, path="modernbert_contrastive.pth")

    for epoch in range(num_epochs):
        free_cuda_mem()
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            embeddings = model(input_ids, attention_mask)
            loss = criterion(embeddings, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                embeddings = model(input_ids, attention_mask)
                loss = criterion(embeddings, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        stopper(avg_val_loss, model)
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        if stopper.early_stop:
            print("Early stopping triggered.")
            break

    # Load best model
    model.load_state_dict(torch.load("modernbert_contrastive.pth"))
    model.eval()

    free_cuda_mem()
    return model, train_loader, test_loader

def evaluate(model, train_loader, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # embedding
    model.eval()
    train_embeddings, train_labels = [], []
    with torch.no_grad():
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            emb = model(input_ids, attention_mask)
            train_embeddings.append(emb.cpu())
            train_labels.append(labels.cpu())

    train_embeddings = torch.cat(train_embeddings)
    train_labels = torch.cat(train_labels)

    centers = {}
    for label in torch.unique(train_labels):
        mask = train_labels == label
        centers[label.item()] = train_embeddings[mask].mean(dim=0)

    test_embeddings, test_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            emb = model(input_ids, attention_mask)
            test_embeddings.append(emb.cpu())
            test_labels.append(labels.cpu())

    test_embeddings = torch.cat(test_embeddings)
    test_labels = torch.cat(test_labels)

    preds = []
    for emb in test_embeddings:
        sims = {label: torch.cosine_similarity(emb.unsqueeze(0), center.unsqueeze(0)).item()
                for label, center in centers.items()}
        preds.append(max(sims, key=sims.get))

    # QWK
    qwk = cohen_kappa_score(test_labels.numpy(), np.array(preds), weights="quadratic")
    print(f"QWK: {qwk:.4f}")
    return qwk


# ======================== MAIN ======================== #
if __name__ == "__main__":
    model, train_loader, test_loader = run()
    qwk_score = evaluate(model, train_loader, test_loader)
