"""Link prediction: usar episódio 1 para prever interações no episódio 2.

Gera features de pares de personagens a partir da rede do episódio 1,
treina um classificador e avalia suas previsões contra o episódio 2.

Saída:
- métricas (ROC AUC, accuracy, precision, recall, f1)
- salva modelo em `models/link_predictor.pkl`
"""
import json
import os
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib
import argparse
import matplotlib.pyplot as plt
 


def load_interaction(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_graph(data):
    G = nx.Graph()
    nodes = data.get("nodes", [])
    links = data.get("links", [])
    for i, n in enumerate(nodes):
        G.add_node(n["name"], **{k: v for k, v in n.items() if k != "name"})
    for l in links:
        src = nodes[l["source"]]["name"]
        tgt = nodes[l["target"]]["name"]
        w = l.get("value", 1)
        G.add_edge(src, tgt, weight=w)
    return G


 


def pair_features(G, pairs):
    # Precompute degrees
    deg = dict(G.degree())
    features = []
    for u, v in pairs:
        # common neighbors
        try:
            cn = len(list(nx.common_neighbors(G, u, v)))
        except nx.NetworkXError:
            cn = 0

        # jaccard
        jacc = 0.0
        try:
            for _u, _v, p in nx.jaccard_coefficient(G, [(u, v)]):
                jacc = p
        except Exception:
            jacc = 0.0

        # adamic-adar
        aa = 0.0
        try:
            for _u, _v, p in nx.adamic_adar_index(G, [(u, v)]):
                aa = p
        except Exception:
            aa = 0.0

        # preferential attachment
        pa = deg.get(u, 0) * deg.get(v, 0)

        # shortest path length (large value if disconnected)
        spl = 0
        try:
            spl = nx.shortest_path_length(G, u, v)
        except Exception:
            spl = len(G.nodes()) + 1

        # weight in G if exists
        w = G[u][v]["weight"] if G.has_edge(u, v) and "weight" in G[u][v] else 0
        features.append({
            "u": u,
            "v": v,
            "common_neighbors": cn,
            "jaccard": jacc,
            "adamic_adar": aa,
            "pref_attach": pa,
            "shortest_path_len": spl,
            "weight_ep1": w,
            "edge_ep1": int(G.has_edge(u, v)),
        })
    return pd.DataFrame(features)


def prepare_dataset(ep1_json, ep2_json):
    d1 = load_interaction(ep1_json)
    d2 = load_interaction(ep2_json)
    G1 = build_graph(d1)
    G2 = build_graph(d2)

    # Use characters present in BOTH episodes to avoid label ambiguity
    nodes1 = set(G1.nodes())
    nodes2 = set(G2.nodes())
    nodes = sorted(list(nodes1 & nodes2))

    pairs = list(combinations(nodes, 2))

    X = pair_features(G1, pairs)
    # label: 1 if edge exists in episode 2
    y = [1 if G2.has_edge(u, v) else 0 for u, v in pairs]
    X["label"] = y
    return X


def train_and_evaluate(
    df,
    model_out_path="models/link_predictor.pkl",
    cv_folds=5,
    do_gridsearch=True,
    model_choice="both",  # 'rf', 'logreg', or 'both'
):
    """Train model with optional hyperparameter search and return metrics.

    Returns: dict with metrics and the trained model and features list.
    """
    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)
    features = [
        "common_neighbors",
        "jaccard",
        "adamic_adar",
        "pref_attach",
        "shortest_path_len",
        "weight_ep1",
        "edge_ep1",
    ]

    X = df[features].fillna(0)
    y = df["label"].values

    # Split once for a holdout evaluation, but use CV inside GridSearch
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Prepare containers for results
    rf_metrics = None
    logreg_metrics = None
    rf_clf = None
    logreg_clf = None

    # Random Forest (with optional GridSearch)
    if model_choice in ("rf", "both"):
        base_clf = RandomForestClassifier(random_state=42, class_weight="balanced")

        if do_gridsearch:
            param_grid = {
                "n_estimators": [100, 200, 400],
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5],
            }
            from sklearn.model_selection import GridSearchCV

            gs = GridSearchCV(
                base_clf,
                param_grid,
                cv=cv_folds,
                scoring="roc_auc",
                n_jobs=-1,
                verbose=0,
            )
            gs.fit(X_train, y_train)
            rf_clf = gs.best_estimator_
        else:
            rf_clf = base_clf
            rf_clf.set_params(n_estimators=200)
            rf_clf.fit(X_train, y_train)

        # Ensure fitted
        if not hasattr(rf_clf, "feature_importances_"):
            rf_clf.fit(X_train, y_train)

        y_pred_rf = rf_clf.predict(X_test)
        y_proba_rf = rf_clf.predict_proba(X_test)[:, 1]

        rf_metrics = {
            "accuracy": accuracy_score(y_test, y_pred_rf),
            "precision": precision_score(y_test, y_pred_rf, zero_division=0),
            "recall": recall_score(y_test, y_pred_rf, zero_division=0),
            "f1": f1_score(y_test, y_pred_rf, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_proba_rf) if len(np.unique(y_test)) > 1 else float("nan"),
            "best_params": getattr(rf_clf, "get_params", lambda: None)() if do_gridsearch else None,
        }

        # Save RF model
        joblib.dump({"model": rf_clf, "features": features}, model_out_path)

    # Logistic Regression (with scaling)
    if model_choice in ("logreg", "both"):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        logreg = LogisticRegression(class_weight="balanced", solver="liblinear", random_state=42, max_iter=200)
        # train
        logreg.fit(X_train_scaled, y_train)

        y_pred_lr = logreg.predict(X_test_scaled)
        y_proba_lr = logreg.predict_proba(X_test_scaled)[:, 1]

        logreg_metrics = {
            "accuracy": accuracy_score(y_test, y_pred_lr),
            "precision": precision_score(y_test, y_pred_lr, zero_division=0),
            "recall": recall_score(y_test, y_pred_lr, zero_division=0),
            "f1": f1_score(y_test, y_pred_lr, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_proba_lr) if len(np.unique(y_test)) > 1 else float("nan"),
            "coefficients": dict(zip(features, list(logreg.coef_[0]))),
        }

        logreg_clf = (logreg, scaler)
        # Save logistic model (model + scaler)
        lr_out = model_out_path.replace('.pkl', '_logreg.pkl')
        joblib.dump({"model": logreg, "scaler": scaler, "features": features}, lr_out)

    return rf_metrics, rf_clf, logreg_metrics, logreg_clf, features


def main():
    parser = argparse.ArgumentParser(description="Link prediction using ep1 -> predict ep2")
    parser.add_argument("--ep1", default="starwars-episode-1-interactions.json")
    parser.add_argument("--ep2", default="starwars-episode-2-interactions.json")
    parser.add_argument("--out-model", default="models/link_predictor.pkl")
    parser.add_argument("--model", choices=["rf", "logreg", "both"], default="both", help="Which model(s) to train/evaluate")
    parser.add_argument("--out-csv", default="predictions_ep2.csv")
    parser.add_argument("--out-graph", default="predicted_graph.png")
    parser.add_argument("--threshold", type=float, default=0.5, help="probability threshold to consider a predicted edge")
    parser.add_argument("--no-grid", dest="do_grid", action="store_false", help="skip GridSearchCV")
    args = parser.parse_args()

    ep1 = args.ep1
    ep2 = args.ep2

    print("Construindo dataset a partir dos episódios 1 e 2...")
    df = prepare_dataset(ep1, ep2)
    print(f"Pares gerados: {len(df)} (usando caracteres em ambos os episódios)")

    print("Treinando e avaliando o(s) modelo(s) (pode levar alguns segundos)...")
    rf_metrics, rf_clf, logreg_metrics, logreg_clf, features = train_and_evaluate(
        df, model_out_path=args.out_model, do_gridsearch=args.do_grid, model_choice=args.model
    )

    # Print results
    if rf_metrics is not None:
        print("\nRandomForest metrics:")
        for k, v in rf_metrics.items():
            if k == "best_params":
                print(f"- {k}: {v}")
            else:
                print(f"- {k}: {v:.4f}" if isinstance(v, float) else f"- {k}: {v}")
        print(f"RF model saved to {args.out_model}")

    if logreg_metrics is not None:
        print("\nLogisticRegression metrics:")
        for k, v in logreg_metrics.items():
            if k == "coefficients":
                print("- coefficients:")
                for feat, coef in v.items():
                    print(f"    {feat}: {coef:.4f}")
            else:
                print(f"- {k}: {v:.4f}" if isinstance(v, float) else f"- {k}: {v}")
        print(f"LogReg model saved to {args.out_model.replace('.pkl','_logreg.pkl')}")

    # Choose which model to use for assigning probabilities in the CSV/graph
    # Prefer RF if present, else logistic
    clf_for_preds = None
    scaler_for_preds = None
    if rf_clf is not None:
        clf_for_preds = rf_clf
    elif logreg_clf is not None:
        logreg_model, scaler_for_preds = logreg_clf
        clf_for_preds = logreg_model

    if clf_for_preds is None:
        print("No model available to produce predictions. Exiting.")
        return

    # Generate predictions for all pairs and save CSV
    print("Gerando probabilidades para todos os pares e salvando CSV...")
    X_all = df[features].fillna(0)
    if scaler_for_preds is not None:
        X_all_scaled = scaler_for_preds.transform(X_all)
        probs = clf_for_preds.predict_proba(X_all_scaled)[:, 1]
    else:
        probs = clf_for_preds.predict_proba(X_all)[:, 1]
    df_out = df.copy()
    df_out["prob"] = probs
    df_out.to_csv(args.out_csv, index=False)
    print(f"Predictions saved to {args.out_csv}")

    # Build graph with predicted edges above threshold
    print("Salvando grafo das predições...")
    d1 = load_interaction(ep1)
    G1 = build_graph(d1)

    # Add predicted edges (those not in ep1) with weight=prob
    threshold = args.threshold
    predicted_pairs = df_out[df_out["prob"] >= threshold]

    Gp = G1.copy()
    for _, row in predicted_pairs.iterrows():
        u, v = row["u"], row["v"]
        if not Gp.has_edge(u, v):
            Gp.add_edge(u, v, pred_prob=float(row["prob"]))

    # Plot: base edges in light gray, predicted edges in red scaled by prob
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(Gp, seed=42)

    base_edges = [(u, v) for u, v in G1.edges()]
    nx.draw_networkx_nodes(Gp, pos, node_size=120, node_color="#87CEEB")
    nx.draw_networkx_labels(Gp, pos, font_size=8)
    nx.draw_networkx_edges(Gp, pos, edgelist=base_edges, edge_color="#cccccc", alpha=0.6)

    pred_edges = [(row["u"], row["v"]) for _, row in predicted_pairs.iterrows()]
    widths = [max(0.5, float(p) * 5) for p in predicted_pairs["prob"].values]
    if pred_edges:
        nx.draw_networkx_edges(Gp, pos, edgelist=pred_edges, edge_color="#FF4136", width=widths, alpha=0.9)

    plt.title(f"Predicted edges (prob >= {threshold})")
    plt.axis("off")
    plt.savefig(args.out_graph, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Predicted graph saved to {args.out_graph}")


if __name__ == "__main__":
    main()
