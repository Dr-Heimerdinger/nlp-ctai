from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, AdamW, get_linear_schedule_with_warmup, EarlyStoppingCallback

def load_model(model_id, num_labels = 6):
  return AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=num_labels)

def load_tokenizer(model_id):
  return AutoTokenizer.from_pretrained(model_id)
