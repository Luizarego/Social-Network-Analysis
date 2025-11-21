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
# 0. CONFIGURAÇÃO DETERMINÍSTICA
# ==========================================
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

print("--- 1. Carregando a Trilogia... ---")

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

    # Recria mapa original para links
    original_map = {i: n["name"] for i, n in enumerate(data["nodes"])}
    
    for link in data["links"]:
        src_raw = link["source"]
        tgt_raw = link["target"]
        src = original_map[src_raw] if isinstance(src_raw, int) else str(src_raw).strip()
        tgt = original_map[tgt_raw] if isinstance(tgt_raw, int) else str(tgt_raw).strip()
        
        # Se já existe aresta, soma o peso (embora para topologia o peso varie)
        if G.has_edge(src, tgt):
            G[src][tgt]['weight'] = G[src][tgt].get('weight', 1) + link.get('value', 1)
        else:
            G.add_edge(src, tgt, weight=link.get('value', 1))
        
    return G, nodes_list

# Carrega os 3 filmes
G1, nodes_ep1 = load_and_clean("starwars-episode-1-interactions.json")
G2, nodes_ep2 = load_and_clean("starwars-episode-2-interactions.json")
G3, nodes_ep3 = load_and_clean("starwars-episode-3-interactions.json") # Gabarito

if G1 is None or G2 is None:
    print("ERRO: Preciso do Episódio 1 e 2 para rodar.")
    exit()

# ==========================================
# 2. FUSÃO DE GRAFOS (EP 1 + EP 2)
# ==========================================
print("--- 2. Criando o Super Grafo (Histórico Completo)... ---")

# Criamos um grafo que é a SOMA de 1 e 2.
# Isso representa todo o contexto histórico antes do Ep 3.
G_combined = nx.Graph()

# Adiciona todos os nós de 1 e 2
all_nodes_1_2 = set(G1.nodes()).union(set(G2.nodes()))
for node in all_nodes_1_2:
    val1 = G1.nodes[node]['value'] if G1.has_node(node) else 0
    val2 = G2.nodes[node]['value'] if G2.has_node(node) else 0
    # O valor no combinado é a soma da importância histórica
    G_combined.add_node(node, value=val1 + val2)

# Adiciona e soma arestas de 1 e 2
all_edges_1_2 = set(G1.edges()).union(set(G2.edges()))
for u, v in all_edges_1_2:
    w1 = G1[u][v].get('weight', 0) if G1.has_edge(u, v) else 0
    w2 = G2[u][v].get('weight', 0) if G2.has_edge(u, v) else 0
    G_combined.add_edge(u, v, weight=w1 + w2)

print(f"Grafo Combinado criado: {len(G_combined.nodes())} personagens, {len(G_combined.edges())} conexões históricas.")

# ==========================================
# 3. ENGENHARIA DE FEATURES
# ==========================================
def get_features(graph, u, v):
    # Se o nó não existe no grafo histórico, features são 0
    if not graph.has_node(u) or not graph.has_node(v):
        return [0, 0, 0, 0]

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
# 4. TREINO: APRENDER A TRANSIÇÃO (G1 -> G2)
# ==========================================
print("--- 3. Treinando a IA (Aprendendo regras de evolução)... ---")

# Treinamos com a transição que já conhecemos (1 -> 2)
# Features extraídas do G1, Target é o G2
possible_edges_train = sorted(list(combinations(G1.nodes(), 2))) # Travado sorted

X_train = []
y_train = []

for u, v in possible_edges_train:
    X_train.append(get_features(G1, u, v))
    y_train.append(1 if G2.has_edge(u, v) else 0)

# Balanceamento simples (se necessário) ou usa tudo se o grafo for pequeno
clf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)
clf.fit(X_train, y_train)

# ==========================================
# 5. PREDIÇÃO: APLICAR NO SUPER GRAFO -> EP 3
# ==========================================
print("--- 4. Prevendo Ep 3 usando Histórico Cumulativo (1+2)... ---")

# Universo de predição: Personagens que conhecemos até o Ep 2 (combinado)
# Se tivermos o G3 carregado, incluímos os nós dele para validar, 
# mas num cenário real só teríamos os do G_combined.
chars_pool = sorted(list(G_combined.nodes())) 
pred_pairs = sorted(list(combinations(chars_pool, 2)))

df_pred = pd.DataFrame(pred_pairs, columns=['u', 'v'])

X_new = []
for u, v in pred_pairs:
    # AQUI ESTÁ A MÁGICA: Usamos features do G_COMBINED
    # A IA analisa a força acumulada das relações
    X_new.append(get_features(G_combined, u, v))

df_pred['probabilidade'] = clf.predict_proba(X_new)[:, 1]
df_pred['predicao_binaria'] = clf.predict(X_new)

# ==========================================
# 6. VALIDAÇÃO (SE TIVER O ARQUIVO DO EP 3)
# ==========================================
if G3:
    print("\n" + "="*40)
    print("       ACURÁCIA (PREVENDO O EPISÓDIO 3)")
    print("="*40)
    
    # Gabarito Real
    df_pred['realidade'] = df_pred.apply(lambda x: 1 if G3.has_edge(x['u'], x['v']) else 0, axis=1)
    
    # Para ser justo, validamos apenas pares onde ambos existem no Ep 3
    # (A IA não pode adivinhar o General Grievous se ele nunca apareceu antes)
    chars_in_3 = set(G3.nodes())
    valid_rows = df_pred[df_pred['u'].isin(chars_in_3) & df_pred['v'].isin(chars_in_3)]
    
    acc = accuracy_score(valid_rows['realidade'], valid_rows['predicao_binaria'])
    cm = confusion_matrix(valid_rows['realidade'], valid_rows['predicao_binaria'])
    tn, fp, fn, tp = cm.ravel()
    
    print(f"ACURÁCIA: {acc:.2%}")
    print(f"Matriz: [TN:{tn}, FP:{fp}, FN:{fn}, TP:{tp}]")
    print("="*40)

# ==========================================
# 7. GERAR CSVs PARA GEPHI
# ==========================================
print("\n--- 5. Gerando CSVs para o Gephi ---")

# Top 100 conexões mais prováveis para o Ep 3
top_edges = df_pred.sort_values(by='probabilidade', ascending=False).head(100)

# --- CSV NODES ---
# Usamos os nós do Combinado (Ep 1+2) como base, pois são "quem está vivo/ativo"
csv_nodes = []
for node in G_combined.nodes(data=True):
    name = node[0]
    val = int(node[1].get('value', 1))
    
    # Tenta pegar a cor original do Ep 1 ou 2 (G_combined não guardou cor no loop anterior)
    # Vamos buscar no dicionário nodes_ep2 (mais recente) ou nodes_ep1
    color = "#808080"
    # Procura no Ep 2
    for n in nodes_ep2:
        if n['Id'] == name: 
            color = n['Colour']
            break
    # Se não achou, procura no Ep 1
    if color == "#808080":
        for n in nodes_ep1:
            if n['Id'] == name:
                color = n['Colour']
                break
            
    csv_nodes.append({
        "Id": name,
        "Label": name,
        "Value": val, # Valor acumulado (soma de Ep1 e Ep2)
        "Colour": color
    })

pd.DataFrame(csv_nodes).to_csv("gephi_ep3_predicted_nodes.csv", index=False)
print("-> gephi_ep3_predicted_nodes.csv")

# --- CSV EDGES ---
edges_list = []
for _, row in top_edges.iterrows():
    edges_list.append({
        "Source": row['u'],
        "Target": row['v'],
        "Type": "Undirected",
        "Weight": 1.0,
        "Confidence": row['probabilidade']
    })

pd.DataFrame(edges_list).to_csv("gephi_ep3_predicted_edges.csv", index=False)
print("-> gephi_ep3_predicted_edges.csv")