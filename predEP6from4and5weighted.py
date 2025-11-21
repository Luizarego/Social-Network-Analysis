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

# CONFIGURAÇÃO SOLICITADA:
PESO_EP4 = 0.2  # Passado distante (20%)
PESO_EP5 = 0.8  # Passado recente (80%) - O "Ontem" vale muito mais!

print(f"--- Configuração Temporal: Ep4 ({PESO_EP4}) | Ep5 ({PESO_EP5}) ---")

# ==========================================
# 1. CARREGAMENTO E LIMPEZA
# ===============xx===========================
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
    
    # Mapa original para garantir tradução correta
    original_map = {i: n["name"] for i, n in enumerate(data["nodes"])}
    
    # Ordena nós para consistência
    nodes_sorted = sorted(data["nodes"], key=lambda x: x["name"])
    
    for idx, node in enumerate(nodes_sorted):
        clean_name = str(node["name"]).strip()
        G.add_node(clean_name, value=node.get("value", 1))
        
        nodes_list.append({
            "Id": clean_name,
            "Label": clean_name,
            "Value": int(node.get("value", 1)),
            "Colour": node.get("colour", "#808080")
        })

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

# Carrega a Trilogia Original
G4, nodes_ep4 = load_and_clean("starwars-episode-4-interactions.json")
G5, nodes_ep5 = load_and_clean("starwars-episode-5-interactions.json")
G6, nodes_ep6 = load_and_clean("starwars-episode-6-interactions.json") # Gabarito

if G4 is None or G5 is None:
    print("ERRO: Preciso do Episódio 4 e 5.")
    exit()

# ==========================================
# 2. FUSÃO TEMPORAL PONDERADA (80% no Ep 5)
# ==========================================
print("--- 2. Criando Super Grafo Ponderado (Influência Recente)... ---")

G_combined = nx.Graph()

# A. Unir Nós com VALUE PONDERADO
all_nodes = set(G4.nodes()).union(set(G5.nodes()))

for node in all_nodes:
    v4 = G4.nodes[node]['value'] if G4.has_node(node) else 0
    v5 = G5.nodes[node]['value'] if G5.has_node(node) else 0
    
    # FÓRMULA: Luke no Ep 5 vale 4x mais que Luke no Ep 4
    weighted_value = (v4 * PESO_EP4) + (v5 * PESO_EP5)
    
    G_combined.add_node(node, value=weighted_value)

# B. Unir Arestas com WEIGHT PONDERADO (Isso define a predição binária!)
all_edges = set(G4.edges()).union(set(G5.edges()))

for u, v in all_edges:
    w4 = G4[u][v].get('weight', 0) if G4.has_edge(u, v) else 0
    w5 = G5[u][v].get('weight', 0) if G5.has_edge(u, v) else 0
    
    # FÓRMULA: Conexão recente define o futuro
    weighted_weight = (w4 * PESO_EP4) + (w5 * PESO_EP5)
    
    G_combined.add_edge(u, v, weight=weighted_weight)

print(f"Grafo Ponderado criado.")

# ==========================================
# 3. ENGENHARIA DE FEATURES
# ==========================================
def get_features(graph, u, v):
    if not graph.has_node(u) or not graph.has_node(v):
        return [0, 0, 0, 0, 0]

    try: jaccard = list(nx.jaccard_coefficient(graph, [(u, v)]))[0][2]
    except: jaccard = 0
    try: adamic = list(nx.adamic_adar_index(graph, [(u, v)]))[0][2]
    except: adamic = 0
    try: pref = list(nx.preferential_attachment(graph, [(u, v)]))[0][2]
    except: pref = 0
    
    val_u = graph.nodes[u].get('value', 0)
    val_v = graph.nodes[v].get('value', 0)
    
    # [AQUI ACONTECE A MÁGICA BINÁRIA]
    # O Random Forest vai olhar para este número. Se for alto (graças ao peso 0.8 do Ep 5),
    # ele vai tender a classificar como 1 (Existe Link).
    hist_weight = graph[u][v].get('weight', 0) if graph.has_edge(u, v) else 0
    
    return [jaccard, adamic, pref, val_u + val_v, hist_weight]

# ==========================================
# 4. TREINO (Aprender a transição Ep4 -> Ep5)
# ==========================================
print("--- 3. Treinando IA... ---")

train_pairs = sorted(list(combinations(G4.nodes(), 2)))
X_train = []
y_train = []

for u, v in train_pairs:
    X_train.append(get_features(G4, u, v)) # Passado
    y_train.append(1 if G5.has_edge(u, v) else 0) # Futuro Imediato

clf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
clf.fit(X_train, y_train)

# ==========================================
# 5. PREDIÇÃO E VALIDAÇÃO (EP 6)
# ==========================================
print("--- 4. Prevendo Ep 6 (Com foco no Ep 5)... ---")

chars_pool = sorted(list(G_combined.nodes())) 
pred_pairs = sorted(list(combinations(chars_pool, 2)))

X_new = []
for u, v in pred_pairs:
    # Usamos features do G_Combined onde o Ep 5 domina (80%)
    X_new.append(get_features(G_combined, u, v))

df_pred = pd.DataFrame(pred_pairs, columns=['u', 'v'])
df_pred['probabilidade'] = clf.predict_proba(X_new)[:, 1]
df_pred['predicao'] = clf.predict(X_new)

if G6:
    print("\n" + "="*40)
    print("       VALIDAÇÃO (COM PESOS TEMPORAIS)")
    print("="*40)
    df_pred['realidade'] = df_pred.apply(lambda x: 1 if G6.has_edge(x['u'], x['v']) else 0, axis=1)
    
    # Validar apenas personagens que existem no Ep 6
    chars_in_6 = set(G6.nodes())
    valid_rows = df_pred[df_pred['u'].isin(chars_in_6) & df_pred['v'].isin(chars_in_6)]
    
    acc = accuracy_score(valid_rows['realidade'], valid_rows['predicao'])
    cm = confusion_matrix(valid_rows['realidade'], valid_rows['predicao'])
    tn, fp, fn, tp = cm.ravel()
    
    print(f"ACURÁCIA: {acc:.2%}")
    print(f"Matriz: [TN:{tn}, FP:{fp}, FN:{fn}, TP:{tp}]")
    print("="*40)

# ==========================================
# 6. GERAR CSVs GEPHI
# ==========================================
print("\n--- 5. Gerando CSVs Gephi ---")

# Top 100 conexões
top_edges = df_pred.sort_values(by='probabilidade', ascending=False).head(100)

# CSV Nodes (Usando Value Ponderado)
csv_nodes = []
for node, attr in G_combined.nodes(data=True):
    color = "#808080"
    for n in nodes_ep5: # Prioriza cor do Ep 5
        if n['Id'] == node: color = n['Colour']; break
    if color == "#808080":
        for n in nodes_ep4:
            if n['Id'] == node: color = n['Colour']; break
            
    csv_nodes.append({
        "Id": node,
        "Label": node,
        "Value": round(attr['value'], 2), # Value ponderado
        "Colour": color
    })

pd.DataFrame(csv_nodes).to_csv("gephi_ep6_weighted_nodes.csv", index=False)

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

pd.DataFrame(edges_list).to_csv("gephi_ep6_weighted_edges.csv", index=False)
print("-> Arquivos gerados: gephi_ep6_weighted_nodes.csv e edges.csv")