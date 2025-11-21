import json
import pandas as pd
import networkx as nx
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from itertools import combinations
import os
import random

# ==========================================
# 1. CARREGAMENTO (Ids = Nomes)
# ==========================================
print("--- 1. Carregando dados... ---")

def load_and_clean(filename):
    paths = [filename, "./data/" + filename, filename.replace("./data/", "")]
    for p in paths:
        if os.path.exists(p):
            with open(p, "r") as f:
                data = json.load(f)
            
            G = nx.Graph()
            nodes_list = []
            idx_to_name = {}
            
            # Processa Nós
            for idx, node in enumerate(data["nodes"]):
                clean_name = str(node["name"]).strip()
                idx_to_name[idx] = clean_name
                
                # Adiciona ao Grafo
                G.add_node(clean_name, value=node.get("value", 1))
                
                # Guarda dados para CSV final
                nodes_list.append({
                    "Id": clean_name,
                    "Label": clean_name,
                    "Value": int(node.get("value", 1)),
                    "Colour": node.get("colour", "#808080")
                })

            # Processa Arestas
            for link in data["links"]:
                src = idx_to_name[link["source"]] if isinstance(link["source"], int) else str(link["source"]).strip()
                tgt = idx_to_name[link["target"]] if isinstance(link["target"], int) else str(link["target"]).strip()
                G.add_edge(src, tgt)
                
            return G, nodes_list
            
    print(f"ERRO: {filename} não encontrado.")
    exit()

G1, nodes_ep1_data = load_and_clean("starwars-episode-1-interactions.json")
G2, _ = load_and_clean("starwars-episode-2-interactions.json")

# ==========================================
# 2. FEATURES (Jaccard, Adamic, Pref, Value)
# ==========================================
print("--- 2. Calculando Features... ---")

def get_features(graph, u, v):
    try: jaccard = list(nx.jaccard_coefficient(graph, [(u, v)]))[0][2]
    except: jaccard = 0
    try: adamic = list(nx.adamic_adar_index(graph, [(u, v)]))[0][2]
    except: adamic = 0
    try: pref = list(nx.preferential_attachment(graph, [(u, v)]))[0][2]
    except: pref = 0
    val_u = graph.nodes[u].get('value', 1)
    val_v = graph.nodes[v].get('value', 1)
    return [jaccard, adamic, pref, val_u + val_v]

# ==========================================
# 3. PREPARAÇÃO DETERMINÍSTICA (A CURA DO PROBLEMA)
# ==========================================
print("--- 3. Preparando Treino (ORDENADO)... ---")

# A. Pega arestas reais e ORDENA ALFABETICAMENTE
real_edges = sorted(list(G1.edges())) 

# B. Pega não-arestas e ORDENA ALFABETICAMENTE
# (Isso impede que a ordem mude a cada execução do Python)
non_edges = sorted(list(nx.non_edges(G1)))

# C. Agora o Seed 42 vai pegar sempre os MESMOS índices
random.seed(42)
sample_non_edges = random.sample(non_edges, min(len(non_edges), len(real_edges)))

# Cria DataFrame
df_train = pd.DataFrame(real_edges + sample_non_edges, columns=['u', 'v'])
df_train['target'] = [1] * len(real_edges) + [0] * len(sample_non_edges)

X_train = []
for _, row in df_train.iterrows():
    X_train.append(get_features(G1, row['u'], row['v']))

# Treina Modelo
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, df_train['target'])

# ==========================================
# 4. MÉTRICAS
# ==========================================
print("\n" + "="*40)
print("       RELATÓRIO FINAL DE ACURÁCIA")
print("="*40)

common_chars = sorted(list(set(G1.nodes()).intersection(set(G2.nodes())))) # Ordenado também
test_pairs = list(combinations(common_chars, 2))
df_test = pd.DataFrame(test_pairs, columns=['u', 'v'])

df_test['realidade'] = df_test.apply(lambda x: 1 if G2.has_edge(x['u'], x['v']) else 0, axis=1)

X_test = []
for _, row in df_test.iterrows():
    X_test.append(get_features(G1, row['u'], row['v']))

df_test['predicao'] = clf.predict(X_test)

acc = accuracy_score(df_test['realidade'], df_test['predicao'])
cm = confusion_matrix(df_test['realidade'], df_test['predicao'])
tn, fp, fn, tp = cm.ravel()

print(f"ACURÁCIA: {acc:.2%}") 
print(f"Matriz: [TN:{tn}, FP:{fp}, FN:{fn}, TP:{tp}]")
print("="*40 + "\n")

# ==========================================
# 5. GERAR CSVs GEPHI
# ==========================================
print("--- 4. Gerando CSVs Finais ---")

all_pairs = sorted(list(combinations(G1.nodes(), 2))) # Ordenado
df_pred = pd.DataFrame(all_pairs, columns=['u', 'v'])

X_pred = []
for _, row in df_pred.iterrows():
    X_pred.append(get_features(G1, row['u'], row['v']))

df_pred['probabilidade'] = clf.predict_proba(X_pred)[:, 1]
predicted_edges = df_pred.sort_values(by='probabilidade', ascending=False).head(100)

# Salvar Nodes
pd.DataFrame(nodes_ep1_data).to_csv("gephi_nodes_final.csv", index=False)
print("-> gephi_nodes_final.csv gerado.")

# Salvar Edges
edges_list = []
for _, row in predicted_edges.iterrows():
    edges_list.append({
        "Source": row['u'],
        "Target": row['v'],
        "Type": "Undirected",
        "Weight": 1.0,
        "Confidence": row['probabilidade']
    })

pd.DataFrame(edges_list).to_csv("gephi_edges_final.csv", index=False)
print("-> gephi_edges_final.csv gerado.")