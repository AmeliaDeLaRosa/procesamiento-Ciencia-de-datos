import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

def load_data(filepath):
    """Carga un dataset desde un archivo CSV."""
    return pd.read_csv(filepath)

def handle_missing_values(df, strategy='drop', fill_value=None):
    """Gestiona valores nulos."""
    if strategy == 'drop':
        return df.dropna()
    elif strategy == 'fill':
        return df.fillna(fill_value)
    elif strategy == 'ffill':
        return df.fillna(method='ffill')
    else:
        raise ValueError("Estrategia no soportada")

def remove_duplicates(df):
    """Elimina filas duplicadas."""
    return df.drop_duplicates()

def normalize_numeric_columns(df, columns):
    """Normaliza columnas numéricas con MinMaxScaler."""
    scaler = MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])
    return df

def encode_categorical_columns(df, columns):
    """Codifica variables categóricas con LabelEncoder."""
    le = LabelEncoder()
    for col in columns:
        df[col] = le.fit_transform(df[col].astype(str))
    return df

def preprocess_dataset(filepath, cat_cols, num_cols, missing_strategy='drop'):
    """Pipeline completo de preprocesamiento."""
    df = load_data(filepath)
    df = handle_missing_values(df, strategy=missing_strategy)
    df = remove_duplicates(df)
    if num_cols:
        df = normalize_numeric_columns(df, num_cols)
    if cat_cols:
        df = encode_categorical_columns(df, cat_cols)
    return df

if __name__ == "__main__":
    print("Script de preprocesamiento listo")
    print("Funciones disponibles:")
    print("- load_data()")
    print("- handle_missing_values()")
    print("- remove_duplicates()")
    print("- normalize_numeric_columns()")
    print("- encode_categorical_columns()")
    print("- preprocess_dataset()")
    