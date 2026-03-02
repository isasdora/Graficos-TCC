import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ARQ = "Comparações TCC.xlsx"   # ajuste o caminho se necessário
ABA = 0                       # 0 = primeira aba

metricas = ["ARI", "AMI", "V-Measure", "Jaccard"]

# -----------------------------
# 1) Ler planilha
# -----------------------------
df = pd.read_excel(ARQ, sheet_name=ABA)

# -----------------------------
# 2) Normalizar nomes (corrige o "ab1" vs "abd 1")
# -----------------------------
def norm_metodo(s: str) -> str:
    if pd.isna(s):
        return s
    s = " ".join(str(s).split())  # trim + remove espaços duplicados
    s = s.replace("GPT Grátis ab1", "GPT Grátis abd 1")
    return s

df["Metodo A"] = df["Metodo A"].map(norm_metodo)
df["Metodo B"] = df["Metodo B"].map(norm_metodo)

# -----------------------------
# 3) Função: cria matriz simétrica + diagonal = 1 e plota heatmap
# -----------------------------
def plot_heatmap_matriz(df, metrica: str, salvar=True, pasta="heatmaps"):
    # Base longa (A,B,valor)
    base = df[["Metodo A", "Metodo B", metrica]].copy()
    base.columns = ["A", "B", "valor"]
    base["valor"] = pd.to_numeric(base["valor"], errors="coerce")
    base = base.dropna(subset=["valor"])

    # Agregar caso exista duplicata (segurança)
    base = base.groupby(["A", "B"], as_index=False)["valor"].mean()

    # Espelhar (A,B)->(B,A)
    espelho = base.rename(columns={"A": "B", "B": "A"}).copy()
    base_sim = pd.concat([base, espelho], ignore_index=True) \
                 .groupby(["A", "B"], as_index=False)["valor"].mean()

    # Lista única de métodos
    metodos = sorted(set(base_sim["A"]).union(set(base_sim["B"])))

    # Matriz completa NxN
    mat = pd.DataFrame(index=metodos, columns=metodos, dtype=float)
    for _, row in base_sim.iterrows():
        mat.loc[row["A"], row["B"]] = row["valor"]

    # Diagonal = 1
    #np.fill_diagonal(mat.values, 1.0)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(mat.values, vmin=0, vmax=1)

    ax.set_title(f"Matriz de Similaridade – {metrica}")
    ax.set_xticks(range(len(metodos)))
    ax.set_yticks(range(len(metodos)))
    ax.set_xticklabels(metodos, rotation=45, ha="right")
    ax.set_yticklabels(metodos)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(metrica)

    ax.set_xlabel("")
    ax.set_ylabel("")

    plt.tight_layout()

    if salvar:
        import os
        os.makedirs(pasta, exist_ok=True)
        nome_arquivo = f"{pasta}/heatmap_{metrica.replace('-', '')}.png"
        plt.savefig(nome_arquivo, dpi=300)
        print("Salvo:", nome_arquivo)

    plt.show()


# -----------------------------
# 4) Gerar todos os heatmaps
# -----------------------------
for m in metricas:
    plot_heatmap_matriz(df, m, salvar=True)
