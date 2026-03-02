import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

ARQ = "Comparações TCC.xlsx"   # ajuste o caminho se necessário
ABA = 0                       # 0 = primeira aba

metricas = ["ARI", "AMI", "V-Measure", "Jaccard"]

# -----------------------------
# 1) Ler planilha
# -----------------------------
df = pd.read_excel(ARQ, sheet_name=ABA)

# -----------------------------
# 2) Normalizar nomes (mesmo esquema do seu)
# -----------------------------
def norm_metodo(s: str) -> str:
    if pd.isna(s):
        return s
    s = " ".join(str(s).split())
    s = s.replace("GPT Grátis ab1", "GPT Grátis abd 1")
    return s

df["Metodo A"] = df["Metodo A"].map(norm_metodo)
df["Metodo B"] = df["Metodo B"].map(norm_metodo)

# -----------------------------
# 3) Matriz simétrica por métrica (igual sua lógica)
# -----------------------------
def build_matriz_sim(df, metrica: str) -> pd.DataFrame:
    base = df[["Metodo A", "Metodo B", metrica]].copy()
    base.columns = ["A", "B", "valor"]
    base["valor"] = pd.to_numeric(base["valor"], errors="coerce")
    base = base.dropna(subset=["valor"])

    base = base.groupby(["A", "B"], as_index=False)["valor"].mean()

    espelho = base.rename(columns={"A": "B", "B": "A"}).copy()
    base_sim = pd.concat([base, espelho], ignore_index=True) \
                 .groupby(["A", "B"], as_index=False)["valor"].mean()

    metodos = sorted(set(base_sim["A"]).union(set(base_sim["B"])))

    mat = pd.DataFrame(index=metodos, columns=metodos, dtype=float)
    for _, row in base_sim.iterrows():
        mat.loc[row["A"], row["B"]] = row["valor"]

    # opcional:
    # np.fill_diagonal(mat.values, 1.0)

    return mat

# =========================================================
# GRÁFICO 1: MÉDIA DAS MÉTRICAS POR GRUPO (média por método -> média por grupo)
# =========================================================
# Ajuste esse mapeamento para bater 100% com os nomes do seu heatmap.
grupo_por_metodo = {
    "DeepSeek abd 1": "LLM gratuito",
    "DeepSeek abd 2": "LLM gratuito",
    "GPT Grátis abd 1": "LLM gratuito",
    "GPT Grátis abd 2": "LLM gratuito",
    "GPT Pago abd 1": "LLM pago",
    "GPT Pago abd 2": "LLM pago",
    "Gemini abd 1": "LLM pago",
    "Gemini abd 2": "LLM pago",
    "LDADE": "LDA",
    "LDA padrão": "LDA",
    "Manual": "Referência (humano)"
}

def get_grupo(m: str) -> str:
    return grupo_por_metodo.get(m, "Outros")

def plot_media_por_grupo(df, metricas, salvar=True, pasta="graficos_extras"):
    os.makedirs(pasta, exist_ok=True)

    # calcula média por método (vs outros), para cada métrica
    linhas = []
    for metrica in metricas:
        mat = build_matriz_sim(df, metrica)

        for metodo in mat.index:
            vals = mat.loc[metodo].drop(index=metodo, errors="ignore").dropna()
            media_metodo = float(vals.mean()) if len(vals) else np.nan
            linhas.append({
                "metrica": metrica,
                "metodo": metodo,
                "grupo": get_grupo(metodo),
                "media_vs_outros": media_metodo
            })

    base = pd.DataFrame(linhas)

    # média por grupo
    resumo = base.groupby(["grupo", "metrica"], as_index=False)["media_vs_outros"].mean()

    ordem_grupos = ["LLM pago", "LLM gratuito", "LDA", "Referência (humano)", "Outros"]
    resumo["grupo"] = pd.Categorical(resumo["grupo"], categories=ordem_grupos, ordered=True)
    resumo = resumo.sort_values(["grupo", "metrica"])

    grupos = [g for g in ordem_grupos if g in resumo["grupo"].unique()]
    x = np.arange(len(grupos))
    width = 0.18

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, metrica in enumerate(metricas):
        vals = []
        for g in grupos:
            v = resumo[(resumo["grupo"] == g) & (resumo["metrica"] == metrica)]["media_vs_outros"]
            vals.append(float(v.iloc[0]) if len(v) else np.nan)

        ax.bar(x + (i - (len(metricas)-1)/2) * width, vals, width, label=metrica)

    ax.set_title("Média de similaridade por grupo de método (resumo global)")
    ax.set_xticks(x)
    ax.set_xticklabels(grupos)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Média de similaridade (vs demais métodos)")
    ax.legend()

    plt.tight_layout()

    if salvar:
        arq = os.path.join(pasta, "grafico_media_por_grupo.png")
        plt.savefig(arq, dpi=300)
        print("Salvo:", arq)

    plt.show()

# =========================================================
# GRÁFICO 2: SIMILARIDADE VS MANUAL (1 gráfico por métrica + opcional média geral)
# =========================================================
def plot_vs_manual(df, metricas, manual_nome="Manual", salvar=True, pasta="graficos_extras", fazer_media_geral=True):
    os.makedirs(pasta, exist_ok=True)

    # coleta valores (metodo -> valor_vs_manual) para cada métrica
    todos = []

    for metrica in metricas:
        mat = build_matriz_sim(df, metrica)

        if manual_nome not in mat.index:
            raise ValueError(f'Não achei "{manual_nome}" na matriz. Confira o nome exato do método manual.')

        serie = mat.loc[:, manual_nome].drop(index=manual_nome, errors="ignore").dropna()

        # Ordena do maior pro menor (fica bonito)
        serie = serie.sort_values(ascending=False)

        # Plot 1 por métrica
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(serie.index, serie.values)
        ax.set_title(f"{metrica} — Similaridade em relação ao agrupamento manual")
        ax.set_ylim(0, 1)
        ax.set_ylabel(metrica)
        ax.set_xticklabels(serie.index, rotation=45, ha="right")

        plt.tight_layout()

        if salvar:
            nome = f"vs_manual_{metrica.replace('-', '').replace(' ', '')}.png"
            arq = os.path.join(pasta, nome)
            plt.savefig(arq, dpi=300)
            print("Salvo:", arq)

        plt.show()

        # guarda para média geral (opcional)
        for metodo, val in serie.items():
            todos.append({"metrica": metrica, "metodo": metodo, "valor": float(val)})

    # Média geral das métricas vs Manual (opcional)
    if fazer_media_geral:
        base = pd.DataFrame(todos)
        med = base.groupby("metodo", as_index=False)["valor"].mean().sort_values("valor", ascending=False)

        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(med["metodo"], med["valor"])
        ax.set_title("Média das métricas — Similaridade em relação ao agrupamento manual")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Média (ARI, AMI, V-Measure, Jaccard)")
        ax.set_xticklabels(med["metodo"], rotation=45, ha="right")

        plt.tight_layout()

        if salvar:
            arq = os.path.join(pasta, "vs_manual_media_geral.png")
            plt.savefig(arq, dpi=300)
            print("Salvo:", arq)

        plt.show()

# -----------------------------
# 7) Rodar os dois gráficos extras
# -----------------------------
plot_media_por_grupo(df, metricas, salvar=True)
plot_vs_manual(df, metricas, manual_nome="Manual", salvar=True, fazer_media_geral=True)