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
# 0. CONFIGURAÇÃO DE PESOS TEMPORAIS
# ==========================================
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

# AQUI ESTÁ A MUDANÇA QUE VOCÊ PEDIU:
# Definimos quanto vale cada episódio na "memória" da IA.
PESO_EP1 = 0.20  # Passado distante (20%)
PESO_EP2 = 0.80  # Passado recente (80%) - Mais importante!

print(f"--- Configuração Temporal: Ep1 ({PESO_EP1}) | Ep2 ({PESO_EP2}) ---")

# ==========================================
# 1. CARREGAMENTO
# ==========================================
def load_and_clean(filename):
    paths = [filename, "./data/" + filename, filename.replace("./data/", "")]
    filepath = None
    for p in paths:
        if os.path.exists(p):
            filepath = p
            break
            
    if not filepath:
        return None, None 

    with open(filepath, "r") as f:
        data = json.load(f)
    
    G = nx.Graph()
    nodes_list = []
    idx_to_name = {}
    
    # Ordena nós para consistência
    nodes_sorted = sorted(data["nodes"], key=lambda x: x["name"])
    
    for idx, node in enumerate(nodes_sorted):
        clean_name = str(node["name"]).strip()
        idx_to_name[idx] = clean_name
        G.add_node(clean_name, value=node.get("value", 1))
        
        nodes_list.append({
            "Id": clean_name,
            "Label": clean_name,
            "Value": int(node.get("value", 1)),
            "Colour": node.get("colour", "#808080")
        })

    original_map = {i: n["name"] for i, n in enumerate(data["nodes"])}
    
    for link in data["links"]:
        src_raw = link["source"]
        tgt_raw = link["target"]
        src = original_map[src_raw] if isinstance(src_raw, int) else str(src_raw).strip()
        tgt = original_map[tgt_raw] if isinstance(tgt_raw, int) else str(tgt_raw).strip()
        
        if G.has_edge(src, tgt):
            G[src][tgt]['weight'] = G[src][tgt].get('weight', 1) + link.get('value', 1)
        else:
            G.add_edge(src, tgt, weight=link.get('value', 1))
        
    return G, nodes_list

# Carrega a trilogia
G1, nodes_ep1 = load_and_clean("starwars-episode-1-interactions.json")
G2, nodes_ep2 = load_and_clean("starwars-episode-2-interactions.json")
G3, nodes_ep3 = load_and_clean("starwars-episode-3-interactions.json")

if G1 is None or G2 is None:
    print("ERRO: Preciso do Episódio 1 e 2.")
    exit()

# ==========================================
# 2. FUSÃO TEMPORAL PONDERADA (A MÁGICA)
# ==========================================
print("--- 2. Criando Super Grafo Ponderado... ---")

G_combined = nx.Graph()

# A. Unir Nós com VALUE PONDERADO
all_nodes = set(G1.nodes()).union(set(G2.nodes()))

for node in all_nodes:
    v1 = G1.nodes[node]['value'] if G1.has_node(node) else 0
    v2 = G2.nodes[node]['value'] if G2.has_node(node) else 0
    
    # FÓRMULA: (Valor Ep1 * 0.33) + (Valor Ep2 * 0.67)
    weighted_value = (v1 * PESO_EP1) + (v2 * PESO_EP2)
    
    G_combined.add_node(node, value=weighted_value)

# B. Unir Arestas com WEIGHT PONDERADO
all_edges = set(G1.edges()).union(set(G2.edges()))

for u, v in all_edges:
    w1 = G1[u][v].get('weight', 0) if G1.has_edge(u, v) else 0
    w2 = G2[u][v].get('weight', 0) if G2.has_edge(u, v) else 0
    
    # FÓRMULA: Aresta recente vale mais que aresta antiga
    weighted_weight = (w1 * PESO_EP1) + (w2 * PESO_EP2)
    
    G_combined.add_edge(u, v, weight=weighted_weight)

print(f"Grafo Ponderado criado. (Ex: Conexão recente vale {PESO_EP2*100}% da decisão)")

# ==========================================
# 3. FEATURES (Agora enxergam o peso)
# ==========================================
def get_features(graph, u, v):
    if not graph.has_node(u) or not graph.has_node(v):
        return [0, 0, 0, 0, 0]

    # Topology Features (NetworkX ignora pesos no Jaccard/Adamic padrão, mas ok)
    try: jaccard = list(nx.jaccard_coefficient(graph, [(u, v)]))[0][2]
    except: jaccard = 0
    try: adamic = list(nx.adamic_adar_index(graph, [(u, v)]))[0][2]
    except: adamic = 0
    try: pref = list(nx.preferential_attachment(graph, [(u, v)]))[0][2]
    except: pref = 0
    
    # Node Importance (Agora Ponderado Temporalmente)
    val_u = graph.nodes[u].get('value', 0)
    val_v = graph.nodes[v].get('value', 0)
    
    # [NOVO] Historical Weight: A força da conexão ponderada no tempo
    # Isso diz explicitamente pra IA: "Eles tinham uma conexão forte RECENTEMENTE?"
    hist_weight = graph[u][v].get('weight', 0) if graph.has_edge(u, v) else 0
    
    return [jaccard, adamic, pref, val_u + val_v, hist_weight]

# ==========================================
# 4. TREINO (Aprendendo a transição)
# ==========================================
print("--- 3. Treinando IA... ---")

# Treinamos usando a transição G1->G2 para aprender os pesos
# Nota: No treino usamos G1 puro. A ponderação brilha na PREDIÇÃO (G_Combined)
train_pairs = sorted(list(combinations(G1.nodes(), 2)))
X_train = []
y_train = []

for u, v in train_pairs:
    X_train.append(get_features(G1, u, v)) # Features do passado
    y_train.append(1 if G2.has_edge(u, v) else 0) # Realidade do futuro imediato

clf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
clf.fit(X_train, y_train)

# ==========================================
# 5. PREDIÇÃO E VALIDAÇÃO (EP 3)
# ==========================================
print("--- 4. Prevendo Ep 3 (Com foco no Ep 2)... ---")

chars_pool = sorted(list(G_combined.nodes())) 
pred_pairs = sorted(list(combinations(chars_pool, 2)))

X_new = []
for u, v in pred_pairs:
    # AQUI O PESO FAZ A DIFERENÇA:
    # As features são extraídas do G_Combined onde o Ep 2 domina (67%)
    X_new.append(get_features(G_combined, u, v))

df_pred = pd.DataFrame(pred_pairs, columns=['u', 'v'])
df_pred['probabilidade'] = clf.predict_proba(X_new)[:, 1]
df_pred['predicao'] = clf.predict(X_new)

if G3:
    print("\n" + "="*40)
    print("       VALIDAÇÃO (COM PESOS TEMPORAIS)")
    print("="*40)
    df_pred['realidade'] = df_pred.apply(lambda x: 1 if G3.has_edge(x['u'], x['v']) else 0, axis=1)
    
    chars_in_3 = set(G3.nodes())
    valid_rows = df_pred[df_pred['u'].isin(chars_in_3) & df_pred['v'].isin(chars_in_3)]
    
    acc = accuracy_score(valid_rows['realidade'], valid_rows['predicao'])
    cm = confusion_matrix(valid_rows['realidade'], valid_rows['predicao'])
    tn, fp, fn, tp = cm.ravel()
    
    print(f"ACURÁCIA: {acc:.2%}")
    print(f"Matriz: [TN:{tn}, FP:{fp}, FN:{fn}, TP:{tp}]")
    print("="*40)

# ==========================================
# 6. GERAR CSVs
# ==========================================
print("\n--- 5. Gerando CSVs Gephi ---")

# Top 100 Predições
top_edges = df_pred.sort_values(by='probabilidade', ascending=False).head(100)

# CSV Nodes (Usando o Value Ponderado Calculado)
csv_nodes = []
for node, attr in G_combined.nodes(data=True):
    # Pega cor do Ep 2 (mais atual) ou Ep 1
    color = "#808080"
    for n in nodes_ep2:
        if n['Id'] == node: color = n['Colour']; break
    if color == "#808080":
        for n in nodes_ep1:
            if n['Id'] == node: color = n['Colour']; break
            
    csv_nodes.append({
        "Id": node,
        "Label": node,
        "Value": round(attr['value'], 2), # Valor ponderado (float)
        "Colour": color
    })

pd.DataFrame(csv_nodes).to_csv("gephi_ep3_weighted_nodes.csv", index=False)

# CSV Edges
edges_list = []
for _, row in top_edges.iterrows():
    edges_list.append({
        "Source": row['u'],
        "Target": row['v'],
        "Type": "Undirected",
        "Weight": 1.0,
        "Confidence": row['probabilidade']
    })

pd.DataFrame(edges_list).to_csv("gephi_ep3_weighted_edges.csv", index=False)
print("-> Arquivos gerados: gephi_ep3_weighted_nodes.csv e edges.csv")