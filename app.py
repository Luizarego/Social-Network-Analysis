import json
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from statistics import mean, median

# --- Carregando o dataset ---
with open("starwars-full-interactions.json", "r") as f:
    data = json.load(f)

nodes = pd.DataFrame(data["nodes"])
links = pd.DataFrame(data["links"])

# --- Construindo a rede ---
G = nx.Graph()
for i, row in nodes.iterrows():
    G.add_node(row["name"], value=row["value"], colour=row["colour"])

for _, row in links.iterrows():
    src = nodes.loc[row["source"], "name"]
    tgt = nodes.loc[row["target"], "name"]
    G.add_edge(src, tgt, weight=row["value"])

# --- Estatísticas gerais ---
num_nodes = G.number_of_nodes()
num_edges = G.number_of_edges()
density = nx.density(G)
avg_degree = sum(dict(G.degree()).values()) / num_nodes
largest_degree = max(dict(G.degree()).items(), key=lambda x: x[1])

# --- Estatísticas dos atributos ---
desc_nodes = nodes["value"].describe()

# --- Tipos de relacionamento ---
rel_desc = f"Cada aresta representa uma interação entre dois personagens; o peso indica o número de cenas ou falas compartilhadas."

# --- Exibição dos resultados ---
print("=== DESCRIÇÃO DO CONJUNTO DE DADOS ===")
print(f"Número de personagens (nós): {num_nodes}")
print(f"Número de interações (arestas): {num_edges}")
print(f"Densidade da rede: {density:.4f}")
print(f"Grau médio: {avg_degree:.2f}")
print(f"Personagem mais conectado: {largest_degree[0]} ({largest_degree[1]} conexões)")
print("\n--- Estatísticas dos atributos dos nós (número de interações por personagem) ---")
print(desc_nodes)
print("\nTipo de relacionamento:", rel_desc)

# --- Figura da rede ---
plt.figure(figsize=(10, 8))
pos = nx.spring_layout(G, seed=42)
sizes = [v * 20 for v in nodes["value"]]
colors = nodes["colour"]
nx.draw_networkx(
    G, pos,
    node_color=colors,
    node_size=sizes,
    with_labels=True,
    font_size=8,
    alpha=0.8
)
plt.title("Rede de Interações - Star Wars Episódio I", fontsize=14)
plt.axis("off")
plt.show()