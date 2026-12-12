import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from src.models.features import FEATURES, add_features

load_dotenv()


def load_split():
    """70% train, 15% val, 15% test (stratified, fixed seed)."""
    engine = create_engine(os.getenv("DB_URL"))
    df = add_features(pd.read_sql("SELECT * FROM customers", engine))
    X, y = df[FEATURES], df["default"]
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test

