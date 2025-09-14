import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)

# =========================
# Configurações
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "pima.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

EXPECTED_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]
ZERO_AS_MISSING = {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}


def ensure_dirs():
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# MySQL
# =========================

def load_mysql_engine_from_env() -> Engine:
    load_dotenv(PROJECT_ROOT / ".env")
    host = os.getenv("MYSQL_HOST", "localhost")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    user = os.getenv("MYSQL_USER", "root")
    pwd = os.getenv("MYSQL_PASSWORD", "")
    db = os.getenv("MYSQL_DB", "ml_diabetes")

    url = f"mysql+pymysql://{user}:{pwd}@{host}:{port}/{db}?charset=utf8mb4"
    return create_engine(url, pool_pre_ping=True)


def init_db(engine: Engine):
    # precision -> precision_score; recall -> recall_score; f1 -> f1_score
    ddl = """
    CREATE TABLE IF NOT EXISTS experiments (
        id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
        ts DATETIME NOT NULL,
        preproc VARCHAR(64) NOT NULL,
        model   VARCHAR(64) NOT NULL,
        accuracy DOUBLE NULL,
        precision_score DOUBLE NULL,
        recall_score DOUBLE NULL,
        f1_score DOUBLE NULL,
        roc_auc DOUBLE NULL,
        cm_png VARCHAR(255) NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))


def to_sql_replace(df: pd.DataFrame, table: str, engine: Engine):
    with engine.begin() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS `{table}`;"))
    df.to_sql(table, engine, index=False, if_exists="replace")


def insert_experiment(engine: Engine, row: Dict):
    sql = text("""
        INSERT INTO experiments
        (ts, preproc, model, accuracy, precision_score, recall_score, f1_score, roc_auc, cm_png)
        VALUES (:ts, :preproc, :model, :accuracy, :precision_score, :recall_score, :f1_score, :roc_auc, :cm_png)
    """)
    with engine.begin() as conn:
        conn.execute(sql, row)


# =========================
# Utils & Pré-processamento
# =========================

def read_csv_smart(csv_path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(csv_path)
    except Exception:
        return pd.read_csv(csv_path, sep=";")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: c.strip() for c in df.columns})
    aliases = {
        "DiabetesPedigreeFunction": {"DiabetesPedigree", "DPF", "PedigreeFunction"},
        "SkinThickness": {"Skin", "TricepsSkinFoldThickness", "SkinFold"},
        "BloodPressure": {"BP", "Blood_Pressure"},
    }
    for target, alts in aliases.items():
        for a in alts:
            if a in df.columns and target not in df.columns:
                df[target] = df[a]
    return df


def validate_or_reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV não possui colunas esperadas: {missing}. "
            f"Esperado: {EXPECTED_COLUMNS}"
        )
    return df[EXPECTED_COLUMNS].copy()


def replace_zeros_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    for col in ZERO_AS_MISSING:
        if col in df2.columns:
            df2[col] = df2[col].replace(0, np.nan)
    return df2


def build_preprocess_pipelines() -> Dict[str, Pipeline]:
    std = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    minmax_kbest = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
        ("kbest", SelectKBest(score_func=chi2, k=6)),  # chi2 exige não-negativo
    ])

    robust_pca = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("pca", PCA(n_components=0.95, random_state=42)),
    ])

    return {
        "std": std,
        "minmax_kbest": minmax_kbest,
        "robust_pca": robust_pca,
    }


def build_models():
    return {
        "logreg": LogisticRegression(max_iter=1000, solver="lbfgs"),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "dtree": DecisionTreeClassifier(random_state=42),
    }


def plot_and_save_confusion_matrix(cm: np.ndarray, labels: List[str], title: str, out_path: Path):
    fig = plt.figure(figsize=(4, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.xticks(np.arange(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(np.arange(len(labels)), labels)
    plt.xlabel("Predito")
    plt.ylabel("Verdadeiro")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_metrics(y_true, y_pred, y_proba: Optional[np.ndarray]):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    roc = None
    if y_proba is not None:
        try:
            roc = roc_auc_score(y_true, y_proba)
        except Exception:
            roc = None
    # Mantém nomes "neutros" para uso em CSV/print;
    # na inserção no MySQL mapeamos para *_score
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": roc}


# =========================
# Execução
# =========================

def run_pipeline(csv_path: Path, test_size: float):
    ensure_dirs()

    engine = load_mysql_engine_from_env()
    init_db(engine)

    if not csv_path.exists():
        print(f"ERRO: CSV não encontrado em {csv_path}")
        sys.exit(1)

    df_raw = read_csv_smart(csv_path)
    df_raw = standardize_columns(df_raw)
    df_raw = validate_or_reorder_columns(df_raw)

    # Bruto
    to_sql_replace(df_raw, "diabetes_raw", engine)

    # Zeros -> NaN (para colunas clínicas em que 0 significa missing)
    df = replace_zeros_with_nan(df_raw)
    to_sql_replace(df, "diabetes_zero_as_nan", engine)

    # Features/target
    X = df.drop(columns=["Outcome"]).astype(float).values
    y = df["Outcome"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    preprocs = build_preprocess_pipelines()
    models = build_models()

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []

    for pp_name, pp in preprocs.items():
        for mdl_name, clf in models.items():
            pipe = Pipeline(steps=[("pre", pp), ("clf", clf)])
            pipe.fit(X_train, y_train)

            y_pred = pipe.predict(X_test)
            y_proba = None
            if hasattr(pipe.named_steps["clf"], "predict_proba"):
                proba = pipe.predict_proba(X_test)
                if proba is not None and proba.shape[1] == 2:
                    y_proba = proba[:, 1]

            metrics = compute_metrics(y_test, y_pred, y_proba)

            # Matriz de confusão
            cm = confusion_matrix(y_test, y_pred)
            cm_path = DEFAULT_OUTPUT_DIR / f"cm_{pp_name}_{mdl_name}.png"
            plot_and_save_confusion_matrix(cm, ["0", "1"], f"CM - {pp_name}+{mdl_name}", cm_path)

            # Persiste no MySQL (note os nomes *_score)
            row = {
                "ts": ts,
                "preproc": pp_name,
                "model": mdl_name,
                "accuracy": float(metrics["accuracy"]),
                "precision_score": float(metrics["precision"]),
                "recall_score": float(metrics["recall"]),
                "f1_score": float(metrics["f1"]),
                "roc_auc": (None if metrics["roc_auc"] is None else float(metrics["roc_auc"])),
                "cm_png": str(cm_path),
            }
            insert_experiment(engine, row)
            rows.append(row)

            print(
                f"[{ts}] {pp_name} + {mdl_name} -> "
                f"acc={metrics['accuracy']:.3f} "
                f"prec={metrics['precision']:.3f} "
                f"recall={metrics['recall']:.3f} "
                f"f1={metrics['f1']:.3f} "
                f"roc_auc={(metrics['roc_auc'] if metrics['roc_auc'] is not None else 'NA')}"
            )

    # CSV agregado (além de MySQL)
    # Aqui mantemos os nomes "humanos"; se preferir, renomeie colunas para *_score.
    pd.DataFrame(rows).to_csv(DEFAULT_OUTPUT_DIR / "metrics.csv", index=False)
    print(f"\nOK. Resultados em MySQL (tabela `experiments`) e arquivos em {DEFAULT_OUTPUT_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML (KDD) com MySQL - Diabetes")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_DATA_PATH), help="Caminho para data/pima.csv")
    parser.add_argument("--test-size", type=float, default=0.3, help="Proporção de teste (default=0.3)")
    args = parser.parse_args()

    run_pipeline(Path(args.csv), args.test_size)


if __name__ == "__main__":
    main()
