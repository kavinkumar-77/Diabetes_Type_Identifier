import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import joblib
import os

def load_data():
    if not os.path.exists('data/synthetic_ehr_data.csv'):
        print("Data not found. Please run src/data_generator.py first.")
        return None
    return pd.read_csv('data/synthetic_ehr_data.csv')

def feature_engineering():
    df = load_data()
    if df is None: return None, None, None
    
    print("Loading BERT model and extracting embeddings for clinical notes...")
    # 'all-MiniLM-L6-v2' is a fast, highly effective BERT model for sentence embeddings
    bert_model = SentenceTransformer('all-MiniLM-L6-v2') 
    
    notes = df['Clinical_Note'].tolist()
    embeddings = bert_model.encode(notes, show_progress_bar=True)
    
    # DataFrame for BERT features
    emb_df = pd.DataFrame(embeddings, columns=[f'bert_emb_{i}' for i in range(embeddings.shape[1])])
    
    structured_features = ['Age', 'BMI', 'Fasting_Glucose', 'HbA1c', 'Systolic_BP', 'Diastolic_BP']
    X_struct = df[structured_features]
    
    # Concat tabular EHR vitals with Unstructured Context Embeddings
    X = pd.concat([X_struct, emb_df], axis=1)
    y = df['Diabetes_Type']
    
    return X, y, structured_features

def train_model():
    X, y, struct_feat = feature_engineering()
    if X is None: return
    
    # Handle imbalanced classes with stratification
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Building model pipeline (Scaler -> SMOTE -> Random Forest)...")
    
    # SMOTE synthetically oversamples minority classes (Type 1, Type 2, Gestational)
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('classifier', RandomForestClassifier(n_estimators=150, max_depth=15, 
                                              class_weight='balanced', random_state=42, n_jobs=-1))
    ])
    
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    preds = pipeline.predict(X_test)
    
    target_names = ['0: None', '1: Type 2', '2: Type 1', '3: Gestational']
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=target_names))
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(pipeline, 'models/diabetes_rf_bert.joblib')
    print("Model successfully saved to models/diabetes_rf_bert.joblib!")

if __name__ == "__main__":
    train_model()
