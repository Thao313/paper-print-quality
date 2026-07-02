import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
import joblib
from . import config

def split_data(df, features, target):
    X, y = df[features].copy(), df[target].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)
    print(f"[INFO] Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test

def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    print("[INFO] Features scaled (StandardScaler)")
    return X_train_s, X_test_s, scaler

def train_rf(X_train, y_train, params=None):
    if params is None:
        params = config.RF_PARAMS
    model = RandomForestRegressor(**params, n_jobs=-1)
    model.fit(X_train, y_train)
    print(f"[OK] Random Forest trained (n_estimators={model.n_estimators})")
    return model

def grid_search_cv(X_train, y_train):
    print(f"\n{'='*50}\nGRID SEARCH CV\n{'='*50}")
    rf = RandomForestRegressor(random_state=config.RANDOM_STATE, n_jobs=-1)
    gs = GridSearchCV(rf, config.GRID_SEARCH_PARAMS, cv=config.CV_FOLDS,
                      scoring="r2", n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    print(f"Best params: {gs.best_params_}")
    print(f"Best CV R2:  {gs.best_score_:.4f}")
    pd.DataFrame(gs.cv_results_).sort_values("rank_test_score").to_csv(
        config.REPORTS_DIR / "gridsearch_results.csv", index=False, encoding="utf-8-sig")
    return gs.best_estimator_, gs.best_params_

def cross_validate(model, X, y):
    print(f"\n{'='*50}\nK-FOLD CV ({config.CV_FOLDS} folds)\n{'='*50}")
    kfold = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=kfold, scoring="r2", n_jobs=-1)
    print(f"Scores:  {[f'{s:.4f}' for s in scores]}")
    print(f"Mean R2: {scores.mean():.4f}")
    print(f"Std:     {scores.std():.4f}")
    return scores

def save_model(model, scaler=None):
    joblib.dump(model, config.MODELS_DIR / "RandomForest.pkl")
    print(f"[OK] Model saved: models/RandomForest.pkl")
    if scaler:
        joblib.dump(scaler, config.MODELS_DIR / "scaler.pkl")
        print(f"[OK] Scaler saved: models/scaler.pkl")

# --- ĐÂY LÀ PHẦN BỔ SUNG QUAN TRỌNG ĐỂ HẾT LỖI IMPORTERROR ---
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR

def train_linear(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def train_polynomial(X_train, y_train, degree=2):
    model = make_pipeline(PolynomialFeatures(degree=degree), LinearRegression())
    model.fit(X_train, y_train)
    return model

def train_svr(X_train, y_train, kernel='rbf', C=1.0):
    model = SVR(kernel=kernel, C=C)
    model.fit(X_train, y_train)
    return model