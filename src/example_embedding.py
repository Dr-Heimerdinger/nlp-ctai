import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from project.src.data.load_dataset import load_data
from transformers import EarlyStoppingCallback
from kan.KANLayer import *
from contrastive_loss import SupConLoss_SoftLabel
import os, gc, torch

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def free_cuda_mem():
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except:
        pass


train_data, train_label, val_data, val_label, test_data, test_label = load_data()
train_label = [int(l) - 1 for l in train_label]
val_label = [int(l) - 1 for l in val_label]
test_label = [int(l) - 1 for l in test_label]

tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
bert = AutoModel.from_pretrained("answerdotai/ModernBERT-base")

# frozen ModernBERT
for param in bert.parameters():
    param.requires_grad = False

class BiLSTM_Model(nn.Module):
    def __init__(self, bert_model, hidden_dim=256, num_labels=6):
        super().__init__()
    
        self.bert = bert_model  # ModernBERT freeze
        self.lstm = nn.LSTM(
            input_size=self.bert.config.hidden_size,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )
        self.contrastive_loss_fn = SupConLoss_SoftLabel(temperature=0.07, sigma=1.0)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, num_labels)
        )
        self.dropout = nn.Dropout(0.2)
        #self.fc = nn.Linear(hidden_dim * 2, num_labels)
        self.fc = nn.Sequential(
                    KANLayer(hidden_dim * 2, num_labels)
                )

    def forward(self, input_ids, attention_mask, labels = None):
        with torch.no_grad(): 
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            sequence_output = outputs.last_hidden_state  # (batch, seq_len, hidden)

        lstm_out, _ = self.lstm(sequence_output)
        attn_weights = self.attention(lstm_out)  # (B, L, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)
        pooled_output = torch.sum(attn_weights * lstm_out, dim=1)  # (B, 2H)
        contrastive_loss = self.contrastive_loss_fn(pooled_output, labels)

        # Classification head
        logits = self.classifier(pooled_output)

        loss = None

        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels) + contrastive_loss
            return {"loss": loss, "logits": logits}
        else:
            return {"logits": logits}


class EssayDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=1024):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }

model_id = "answerdotai/ModernBERT-base"
num_labels = 6

tokenizer = AutoTokenizer.from_pretrained(model_id)
# model = AutoModelForSequenceClassification.from_pretrained(
#     model_id, num_labels=num_labels, ignore_mismatched_sizes=True
# )
model = BiLSTM_Model(bert_model=bert, hidden_dim=256, num_labels=6)

train_dataset = EssayDataset(train_data, train_label, tokenizer)
val_dataset = EssayDataset(val_data, val_label, tokenizer)
test_dataset = EssayDataset(test_data, test_label, tokenizer)

#metric
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    score = f1_score(labels, preds, average="weighted")
    return {"f1": score}

# 6. Training arguments
training_args = TrainingArguments(
    output_dir="ModernBERT-domain-classifier",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=8,
    learning_rate=5e-5,
    num_train_epochs=30,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    bf16=torch.cuda.is_available(), 
    optim="adamw_torch_fused",
    logging_dir="./logs",
    logging_strategy="steps",
    logging_steps=100,
    report_to="none",  
    torch_compile=False
)

free_cuda_mem()
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)
trainer.train()
#eval
test_results = trainer.evaluate(test_dataset)
print("Test Results:", test_results)
trainer.save_model("ModernBERT-finetuned")
