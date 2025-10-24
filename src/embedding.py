import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from project.src.data.load_dataset import load_data
from contrastive_loss import SupConLoss_SoftLabel
# Load data
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F

train_data, train_label, val_data, val_label, test_data, test_label = load_data()

def embedding_modernbert(texts, model_name="answerdotai/ModernBERT-base", chunk_size=1024):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    embeddings = []
    for text in texts.tolist():
        words = text.split()
        chunks = [' '.join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
        chunk_vectors = []
        for chunk in chunks:
            inputs = tokenizer(chunk, return_tensors="pt", truncation=True, padding=True, max_length=chunk_size).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                # mean-pooling
                last_hidden = outputs.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
                pooled = torch.sum(last_hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            chunk_vectors.append(pooled.squeeze(0).cpu())
        essay_embed = torch.stack(chunk_vectors, dim=0).mean(dim=0)
        embeddings.append(essay_embed)
    return torch.stack(embeddings)


print("Encoding embeddings:")
test_embeddings = embedding_modernbert(test_data)
train_embeddings = embedding_modernbert(train_data)
val_embeddings = embedding_modernbert(val_data)
torch.save(train_embeddings, "train_embeddings.pt")
torch.save(val_embeddings, "val_embeddings.pt")
torch.save(test_embeddings, "test_embeddings.pt")
print("Done encoding.")
print("Train Embeddings:", train_embeddings.shape)
print("Val Embeddings:", val_embeddings.shape)
print("Test Embeddings:", test_embeddings.shape)


class BiLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1, contrastive_weight=0.2):
        super(BiLSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, output_size)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.contrastive_loss = SupConLoss_SoftLabel()
        self.ce_loss = nn.CrossEntropyLoss()
        self.contrastive_weight = contrastive_weight

    def forward(self, x):
        h0 = torch.zeros(2, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(2, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x.unsqueeze(1), (h0, c0))
        out = out[:, -1, :]
        logits = self.fc(out)
        return logits, out

def training_model(embeddings, labels, batch_size=64, num_epochs=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Convert to TensorDataset
    dataset = TensorDataset(embeddings, torch.tensor(labels.values, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    input_size = embeddings.size(1)
    hidden_size = 128
    output_size = 6 
    model = BiLSTMModel(input_size, hidden_size, output_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(num_epochs):
        model.train()
        total_loss, ce_total, con_total = 0, 0, 0
        for batch_embeddings, batch_labels in loader:
            batch_embeddings, batch_labels = batch_embeddings.to(device), batch_labels.to(device)

            optimizer.zero_grad()
            logits, features = model(batch_embeddings)

            # CrossEntropy
            ce_loss = model.ce_loss(logits, batch_labels.long())

            # Contrastive
            norm_features = F.normalize(features, dim=1)
            con_loss = model.contrastive_loss(norm_features, batch_labels)

            # sum 2 loss
            loss = ce_loss + model.contrastive_weight * con_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            ce_total += ce_loss.item()
            con_total += con_loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}] | Total: {total_loss/len(loader):.4f} | CE: {ce_total/len(loader):.4f} | Contrastive: {con_total/len(loader):.4f}")

    print("Done")
    return model

# trained_model = training_model(train_embeddings, train_label)
# print("Done.")
