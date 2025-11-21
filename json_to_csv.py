import json
import pandas as pd
import os

# ==============================================================================
# CONFIGURAÇÃO
# ==============================================================================
# Lista de arquivos para converter. 
# O script vai procurar na pasta atual ou na pasta ./data/
ARQUIVOS_PARA_CONVERTER = [
    "starwars-episode-6-interactions.json"
]

# ==============================================================================
# FUNÇÃO DE CONVERSÃO
# ==============================================================================
def converter_json_para_gephi(filename):
    # 1. Tenta localizar o arquivo
    paths = [filename, "./data/" + filename, filename.replace("./data/", "")]
    filepath = None
    for p in paths:
        if os.path.exists(p):
            filepath = p
            break
    
    if not filepath:
        print(f"[ERRO] Arquivo não encontrado: {filename}")
        return

    print(f"Processando: {filename} ...")
    
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    # --- 2. PROCESSAR NÓS (NODES) ---
    # Criamos um mapa {Índice Numérico -> Nome} para corrigir as arestas depois
    idx_to_name = {}
    nodes_csv = []

    for idx, node in enumerate(data["nodes"]):
        clean_name = str(node["name"]).strip()
        
        # Mapeia a posição do array (0, 1, 2...) para o Nome ("Anakin")
        idx_to_name[idx] = clean_name
        
        nodes_csv.append({
            "Id": clean_name,        # ID para o Gephi
            "Label": clean_name,     # Rótulo visível
            "Value": int(node.get("value", 1)), # Peso original (Tamanho)
            "Colour": node.get("colour", "#808080") # Cor original
        })

    # --- 3. PROCESSAR ARESTAS (EDGES) ---
    edges_csv = []
    for link in data["links"]:
        source_raw = link["source"]
        target_raw = link["target"]
        
        # Lógica de Tradução:
        # Se no JSON está "source": 0 -> O script busca quem é o 0 no mapa -> "QUI-GON"
        # Se no JSON já está "source": "QUI-GON" -> Ele usa a string direta.
        
        if isinstance(source_raw, int):
            source_final = idx_to_name.get(source_raw, str(source_raw))
        else:
            source_final = str(source_raw).strip()

        if isinstance(target_raw, int):
            target_final = idx_to_name.get(target_raw, str(target_raw))
        else:
            target_final = str(target_raw).strip()

        edges_csv.append({
            "Source": source_final,
            "Target": target_final,
            "Type": "Undirected",
            "Weight": link.get("value", 1) # Peso da interação original
        })

    # --- 4. SALVAR ARQUIVOS CSV ---
    # Gera nomes de saída baseados no nome original
    # Ex: starwars-episode-1-interactions.json -> ep1_nodes.csv e ep1_edges.csv
    base_name = filename.replace(".json", "").replace("starwars-", "").replace("interactions", "").replace("-", "_").strip("_")
    if "episode_1" in base_name or "episode-1" in filename: prefix = "ep1"
    elif "episode_6" in base_name or "episode-6" in filename: prefix = "ep6"
    else: prefix = base_name[:5]

    df_nodes = pd.DataFrame(nodes_csv)
    df_edges = pd.DataFrame(edges_csv)

    file_nodes = f"{prefix}_nodes.csv"
    file_edges = f"{prefix}_edges.csv"

    df_nodes.to_csv(file_nodes, index=False)
    df_edges.to_csv(file_edges, index=False)

    print(f" -> Sucesso! Gerados: '{file_nodes}' ({len(df_nodes)} nós) e '{file_edges}' ({len(df_edges)} arestas).")

# ==============================================================================
# EXECUÇÃO
# ==============================================================================
if __name__ == "__main__":
    print("--- CONVERSOR JSON -> GEPHI CSV ---")
    for arq in ARQUIVOS_PARA_CONVERTER:
        converter_json_para_gephi(arq)
    print("\nConcluído. Importe os arquivos gerados no Data Laboratory do Gephi.")