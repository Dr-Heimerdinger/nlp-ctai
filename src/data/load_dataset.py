import pandas as pd
# from torch.utils.data import Dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from transformers import AutoModel
import torch.optim as optim
import pandas as pd
from sklearn.model_selection import train_test_split
from data.preprocessing import resolve_encodings_and_normalize, preprocess_essay_text
# Load dataset

def load_data():
    train_path = '/home/oem/Diffusion-TS/project/Dataset/train.csv'
    # Load the dataset
    df = pd.read_csv(train_path)
    df['label'] = df['score'] - 1  # Offset scores by 1 (0 to 5) 
    df['full_text'] = df['full_text'].apply(lambda x : resolve_encodings_and_normalize(x))
    df['full_text'] = df['full_text'].apply(preprocess_essay_text)


    X = df['full_text']
    y = df['label']

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
 
    X_val, X_test, y_val, y_test = train_test_split(
        X_val, y_val, test_size=0.5, random_state=42
    )

    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    X_val = X_val.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    # Compute class weights for imbalanced data
    class_counts = y_train.value_counts()
    total_samples = len(y_train)
    class_weights = torch.tensor([total_samples / count for count in class_counts])
    return X_train, y_train, X_val, y_val, X_test, y_test, class_weights
