# -*- coding: utf-8 -*-
import pulp as pl
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# Bibliotecas utilizadas:
# - pulp: usada para modelagem e resolução de problemas de
#         Programação Linear e Inteira (otimização).
# - matplotlib.pyplot: para visualização de gráficos.
# - pandas: para exibição de tabelas resumo.
# ============================================================

# ============================
# Alocação de AMRs + Carga de Rotas
# ============================

# ----- Dados -----
docas = {  # distância Buffer->Doca (m)
    "D1": 60, "D2": 72, "D3": 85, "D4": 93, "D5": 101, "D6": 112, "D7": 125
}
pedidos = {  # pallets por pedido (demanda)
    "P1": 22, "P2": 12, "P3": 32, "P4": 50
}
amrs = ["AMR1", "AMR2"]

# Parâmetros operacionais
velocidade_m_por_min = 100.0   # 6 km/h = 6000 m / 60 min = 100 m/min
tempo_servico_viagem = 0.0     # tempo fixo de carga/descarga por viagem (min)

# Tempo por viagem (ida e volta) por DOCA
tempo_viagem_doca = {d: (2.0 * dist) / velocidade_m_por_min + tempo_servico_viagem
                     for d, dist in docas.items()}

# Big-M por pedido
M = {p: pedidos[p] for p in pedidos}

# ============================================================
# Modelo de Otimização
# ============================================================
modelo = pl.LpProblem("Alocacao_AMR_Minimiza_Tempo_Maximo", pl.LpMinimize)

# Variáveis
alocacao = pl.LpVariable.dicts("alocacao", ((p, d) for p in pedidos for d in docas),
                               lowBound=0, upBound=1, cat="Binary")
viagens = pl.LpVariable.dicts("viagens", ((k, p, d) for k in amrs for p in pedidos for d in docas),
                              lowBound=0, cat="Integer")
tempo_maximo = pl.LpVariable("Tempo_Maximo", lowBound=0, cat="Continuous")

# ============================================================
# Restrições de prazo de entrega por pedido
# ============================================================
# Prazo em minutos (exemplo: 1 dia para P1..P3 e 4 dias para P4 = 3 dias extras)
prazo_pedidos = {
    "P1": 1 * 24 * 60,     # 1 dia
    "P2": 1 * 24 * 60,     # 1 dia
    "P3": 1 * 24 * 60,     # 1 dia
    "P4": 4 * 24 * 60      # 4 dias (3 dias extras)
}

# ============================================================
# Função objetivo
# ============================================================
# Minimizar o tempo máximo + penalizar pedidos curtos em docas distantes
modelo += tempo_maximo + pl.lpSum(
    (docas[d] / (prazo_pedidos[p] + 1)) * alocacao[(p, d)]
    for p in pedidos for d in docas
), "Minimizar_tempo_maximo_e_priorizar_prazos"

# ============================================================
# Restrições
# ============================================================

# Cada pedido vai para exatamente uma doca
for p in pedidos:
    modelo += pl.lpSum(alocacao[(p, d)] for d in docas) == 1, f"um_pedido_uma_doca_{p}"

# Cada doca recebe no máximo um pedido
for d in docas:
    modelo += pl.lpSum(alocacao[(p, d)] for p in pedidos) <= 1, f"uma_doca_um_pedido_{d}"

# Atender demanda de cada pedido
for p in pedidos:
    modelo += pl.lpSum(viagens[(k, p, d)] for k in amrs for d in docas) == pedidos[p], f"demanda_{p}"

# Ligação entre viagens e alocação
for k in amrs:
    for p in pedidos:
        for d in docas:
            modelo += viagens[(k, p, d)] <= M[p] * alocacao[(p, d)], f"ligacao_{k}_{p}_{d}"

# Tempo total de cada AMR <= Tempo máximo
for k in amrs:
    modelo += pl.lpSum(tempo_viagem_doca[d] * viagens[(k, p, d)] for p in pedidos for d in docas) <= tempo_maximo, f"tempo_{k}"

# Prazo máximo por pedido
for p in pedidos:
    modelo += pl.lpSum(
        tempo_viagem_doca[d] * viagens[(k, p, d)]
        for k in amrs for d in docas
    ) <= prazo_pedidos[p], f"prazo_{p}"

# ============================================================
# Docas ocupadas (opcional)
# ============================================================
usar_docas_ocupadas = True
docas_ocupadas = ["D2", "D3", "D6"]  # lista de docas bloqueadas
if usar_docas_ocupadas:
    for d in docas_ocupadas:
        for p in pedidos:
            modelo += alocacao[(p, d)] == 0, f"doca_{d}_ocupada_{p}"

# ----- Resolver -----
solver = pl.PULP_CBC_CMD(msg=True)
modelo.solve(solver)

# ----- Saída -----
print("=" * 60)
print(f"Status da solução: {pl.LpStatus[modelo.status]}")
print(f"Tempo máximo ótimo: {pl.value(tempo_maximo):.2f} min")
print("=" * 60)

# Impressão da alocação pedido->doca
print("Alocação de pedidos às docas (alocacao[p,d]=1):")
atribuido = {}
for p in pedidos:
    for d in docas:
        if pl.value(alocacao[(p, d)]) > 0.5:
            atribuido[p] = d
            print(f"  {p} -> {d}  (t_viagem={tempo_viagem_doca[d]:.2f} min)")
print()

# Detalhes por AMR
for k in amrs:
    tempo_k = 0.0
    print(f"== {k} ==")
    for p in pedidos:
        for d in docas:
            qtd_viagens = int(round(pl.value(viagens[(k, p, d)])))
            if qtd_viagens > 0:
                t = tempo_viagem_doca[d] * qtd_viagens
                tempo_k += t
                print(f"  {p} via {d}: {qtd_viagens} viagens -> tempo {t:.2f} min")
    print(f"  Tempo total {k}: {tempo_k:.2f} min\n")

# ============================================================
# Gráficos de comparação e tabelas resumo
# ============================================================
tempos_amr = {}
viagens_amr = {}
for k in amrs:
    tempo_k = 0.0
    qtd_total = 0
    for p in pedidos:
        for d in docas:
            qtd_viagens = int(round(pl.value(viagens[(k, p, d)])))
            if qtd_viagens > 0:
                tempo_k += tempo_viagem_doca[d] * qtd_viagens
                qtd_total += qtd_viagens
    tempos_amr[k] = tempo_k
    viagens_amr[k] = qtd_total

# ---- Gráfico 1: Tempo total por AMR ----
plt.figure(figsize=(6,4))
plt.bar(tempos_amr.keys(), tempos_amr.values())
plt.ylabel("Tempo total (min)")
plt.title("Tempo total por AMR")
plt.show()

# ---- Gráfico 2: Nº de viagens por AMR ----
plt.figure(figsize=(6,4))
plt.bar(viagens_amr.keys(), viagens_amr.values())
plt.ylabel("Nº de viagens")
plt.title("Viagens por AMR")
plt.show()

# ---- Gráfico 3: Alocação pedidos -> docas ----
plt.figure(figsize=(8,4))
plt.bar(atribuido.keys(), [pedidos[p] for p in atribuido])
plt.xticks(rotation=45)
plt.ylabel("Pallets (demanda)")
plt.title("Pedidos atribuídos às docas")
for i, p in enumerate(atribuido.keys()):
    plt.text(i, pedidos[p] + 0.5, f"{p}->{atribuido[p]}", ha="center")
plt.show()

# ---- Gráfico 4: Tempos vs Tempo máximo ----
plt.figure(figsize=(6,4))
plt.bar(tempos_amr.keys(), tempos_amr.values())
plt.axhline(y=pl.value(tempo_maximo), color="red", linestyle="--", label=f"Tempo máximo = {pl.value(tempo_maximo):.2f} min")
plt.ylabel("Tempo total (min)")
plt.title("Tempo total por AMR vs Tempo máximo")
plt.legend()
plt.show()

# ---- Tabelas resumo ----
df_amr = pd.DataFrame({
    "AMR": list(tempos_amr.keys()),
    "Tempo_total (min)": list(tempos_amr.values()),
    "Nº_viagens": list(viagens_amr.values())
})

df_pedidos = pd.DataFrame({
    "Pedido": list(atribuido.keys()),
    "Doca_atribuída": [atribuido[p] for p in atribuido],
    "Demanda_pallets": [pedidos[p] for p in atribuido],
    "Prazo_max (min)": [prazo_pedidos[p] for p in atribuido]
})

print("\nResumo por AMR:")
print(df_amr)

print("\nResumo de pedidos e docas:")
print(df_pedidos)
