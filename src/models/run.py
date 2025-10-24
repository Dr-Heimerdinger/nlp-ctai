import torch
import torch.nn as nn
from models.load_model import load_model, load_tokenizer
from data.load_dataset import load_data
from data.custom_dataset import EssayDataset
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback, DataCollatorWithPadding
from metrics.qwk import compute_metrics
from transformers import AdamW, get_linear_schedule_with_warmup
import os, gc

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
    
def run(model_id, num_labels=6):
    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test, class_weights = load_data()

    # Load tokenizer and model
    tokenizer = load_tokenizer(model_id)
    model = load_model(model_id, num_labels=num_labels)

    # Create datasets
    train_dataset = EssayDataset(X_train, y_train, tokenizer)
    val_dataset = EssayDataset(X_val, y_val, tokenizer)
    test_dataset = EssayDataset(X_test, y_test, tokenizer)

    #padding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    class_weights = class_weights.float().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    # Training arguments
    training_args = TrainingArguments(
        output_dir="model_output",
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        learning_rate=5e-5,
        num_train_epochs=200,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        bf16=torch.cuda.is_available(),
        report_to="none",
        metric_for_best_model="eval_quadratic_weighted_kappa"
    )
    optimizer = AdamW(model.parameters(), lr=training_args.learning_rate)
    total_steps = len(train_dataset) * training_args.num_train_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=5,
        num_training_steps=total_steps
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, scheduler),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # Train
    free_cuda_mem()
    trainer.train()
    trainer.save_model("finetuned_model")
    tokenizer.save_pretrained("finetuned_model")
    del trainer, model, tokenizer
    free_cuda_mem()



    return trainer, test_dataset

def test():
    trainer, test_dataset = run("answerdotai/ModernBERT-large", num_labels=6)
    free_cuda_mem()
    results = trainer.evaluate(test_dataset)
    print("Test Results:", results)