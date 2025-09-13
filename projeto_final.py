import pulp as pl
import matplotlib.pyplot as plt
import pandas as pd

# ============================
# Alocação de AMRs + Carga de Rotas (MILP) - Simplificado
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
tempo_servico_viagem = 0.0  # min

# Tempo por viagem (ida e volta) por DOCA
tempo_viagem_doca = {d: (2.0 * dist) / velocidade_m_por_min + tempo_servico_viagem
                     for d, dist in docas.items()}

# Big-M por pedido
M = {p: pedidos[p] for p in pedidos}

# ----- Modelo -----
modelo = pl.LpProblem("Alocacao_AMR_Minimiza_Makespan", pl.LpMinimize)

# Variáveis
alocacao = pl.LpVariable.dicts("aloca", ((p, d) for p in pedidos for d in docas),
                               lowBound=0, upBound=1, cat="Binary")
viagens = pl.LpVariable.dicts("viagens", ((k, p, d) for k in amrs for p in pedidos for d in docas),
                              lowBound=0, cat="Integer")
makespan = pl.LpVariable("Makespan", lowBound=0, cat="Continuous")

# ----- Função objetivo -----
modelo += makespan, "Minimizar_tempo_maximo"

# ----- Restrições -----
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

# Tempo total de cada AMR <= Makespan
for k in amrs:
    modelo += pl.lpSum(tempo_viagem_doca[d] * viagens[(k, p, d)] for p in pedidos for d in docas) <= makespan, f"tempo_{k}"

# Docas ocupadas
docas_ocupadas = ["D2", "D3", "D6"]
for d in docas_ocupadas:
    for p in pedidos:
        modelo += alocacao[(p, d)] == 0, f"doca_{d}_ocupada_{p}"

# ----- Resolver -----
solver = pl.PULP_CBC_CMD(msg=True)
modelo.solve(solver)

# ----- Saída -----
print("=" * 60)
print(f"Status da solução: {pl.LpStatus[modelo.status]}")
print(f"Makespan ótimo T*: {pl.value(makespan):.2f} min")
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
import pulp as pl
import matplotlib.pyplot as plt
import pandas as pd

# ============================
# AMR Assignment + Routing Load (MILP)
# - Escolhe a doca de cada pedido (z[o,d])
# - Distribui viagens dos AMRs (x[k,o,d])
# - 1 pallet por viagem
# - Minimiza makespan (T)
# ============================

# ----- Dados -----
docks = {  # distância Buffer->Doca (m)
    "D1": 60, "D2": 72, "D3": 85, "D4": 93, "D5": 101, "D6": 112, "D7": 125
}
orders = {  # pallets por pedido (demanda)
    "P1": 22, "P2": 12, "P3": 32, "P4": 50
}
AMRs = ["AMR1", "AMR2"]

# Parâmetros operacionais
speed_m_per_min = 100.0   # 6 km/h = 6000 m / 60 min = 100 m/min
service_time_per_trip = 0.0  # min

# Tempo por viagem (ida e volta) por DOCA
trip_time_dock = {d: (2.0 * dist) / speed_m_per_min + service_time_per_trip
                  for d, dist in docks.items()}

# Big-M por pedido
M = {o: orders[o] for o in orders}

# Datas de entrada (release times) [minutos]
release = {
    "P1": 1440,   # amanhã
    "P2": 0,      # hoje
    "P3": 1440,   # amanhã
    "P4": 0       # hoje
}

# ----- Modelo -----
prob = pl.LpProblem("AMR_Assignment_Makespan_Min", pl.LpMinimize)

# Variáveis
z = pl.LpVariable.dicts("assign", ((o, d) for o in orders for d in docks),
                        lowBound=0, upBound=1, cat="Binary")
x = pl.LpVariable.dicts("trips", ((k, o, d) for k in AMRs for o in orders for d in docks),
                        lowBound=0, cat="Integer")
T = pl.LpVariable("Makespan", lowBound=0, cat="Continuous")

# ----- Função objetivo -----
prob += T, "Minimize_max_AMR_time"

# ----- Restrições -----
for o in orders:
    prob += pl.lpSum(z[(o, d)] for d in docks) == 1, f"one_dock_per_order_{o}"

for d in docks:
    prob += pl.lpSum(z[(o, d)] for o in orders) <= 1, f"one_order_per_dock_{d}"

for o in orders:
    prob += pl.lpSum(x[(k, o, d)] for k in AMRs for d in docks) == orders[o], f"demand_{o}"

for k in AMRs:
    for o in orders:
        for d in docks:
            prob += x[(k, o, d)] <= M[o] * z[(o, d)], f"link_{k}_{o}_{d}"

for k in AMRs:
    prob += pl.lpSum(trip_time_dock[d] * x[(k, o, d)] for o in orders for d in docks) <= T, f"time_{k}"

# (6) Docas ocupadas (bloqueadas)
docks_ocupadas = ["D2", "D3", "D6"]
for d in docks_ocupadas:
    for o in orders:
        prob += z[(o, d)] == 0, f"dock_{d}_ocupada_{o}"

# (7) Restrições de release date (pedido só pode ser concluído após release[o])
for o in orders:
    prob += pl.lpSum(trip_time_dock[d] * x[(k, o, d)] for k in AMRs for d in docks) + release[o] <= T, f"release_{o}"

# ----- Resolver -----
solver = pl.PULP_CBC_CMD(msg=True)
prob.solve(solver)

# ----- Saída -----
print("=" * 60)
print(f"Status da solução: {pl.LpStatus[prob.status]}")
print(f"Makespan ótimo T*: {pl.value(T):.2f} min")
print("=" * 60)

# Impressão da atribuição pedido->doca
print("Atribuição de pedidos às docas (z[o,d]=1):")
assigned = {}
for o in orders:
    for d in docks:
        if pl.value(z[(o, d)]) > 0.5:
            assigned[o] = d
            print(f"  {o} -> {d}  (t_viagem={trip_time_dock[d]:.2f} min, release={release[o]} min)")
print()

# Detalhes por AMR
for k in AMRs:
    time_k = 0.0
    print(f"== {k} ==")
    for o in orders:
        for d in docks:
            trips_kod = int(round(pl.value(x[(k, o, d)])))
            if trips_kod > 0:
                t = trip_time_dock[d] * trips_kod
                time_k += t
                print(f"  {o} via {d}: {trips_kod} viagens -> tempo {t:.2f} min")
    print(f"  Tempo total {k}: {time_k:.2f} min\n")

# ============================================================
# Gráficos de comparação e tabelas resumo
# ============================================================
amr_times = {}
amr_trips = {}
for k in AMRs:
    time_k = 0.0
    trips_total = 0
    for o in orders:
        for d in docks:
            trips_kod = int(round(pl.value(x[(k, o, d)])))
            if trips_kod > 0:
                time_k += trip_time_dock[d] * trips_kod
                trips_total += trips_kod
    amr_times[k] = time_k
    amr_trips[k] = trips_total

# ---- Gráfico 1: Tempo total por AMR ----
plt.figure(figsize=(6,4))
plt.bar(amr_times.keys(), amr_times.values())
plt.ylabel("Tempo total (min)")
plt.title("Tempo total por AMR")
plt.show()

# ---- Gráfico 2: Nº de viagens por AMR ----
plt.figure(figsize=(6,4))
plt.bar(amr_trips.keys(), amr_trips.values())
plt.ylabel("Nº de viagens")
plt.title("Viagens por AMR")
plt.show()

# ---- Gráfico 3: Atribuição pedidos -> docas ----
plt.figure(figsize=(8,4))
plt.bar(assigned.keys(), [orders[o] for o in assigned])
plt.xticks(rotation=45)
plt.ylabel("Pallets (demanda)")
plt.title("Pedidos atribuídos às docas")
for i, o in enumerate(assigned.keys()):
    plt.text(i, orders[o] + 0.5, f"{o}->{assigned[o]}\n(release={release[o]})", ha="center")
plt.show()

# ---- Gráfico 4: Tempos vs Makespan ----
plt.figure(figsize=(6,4))
plt.bar(amr_times.keys(), amr_times.values())
plt.axhline(y=pl.value(T), color="red", linestyle="--", label=f"Makespan T* = {pl.value(T):.2f} min")
plt.ylabel("Tempo total (min)")
plt.title("Tempo total por AMR vs Makespan")
plt.legend()
plt.show()

# ---- Tabelas resumo ----
df_amr = pd.DataFrame({
    "AMR": list(amr_times.keys()),
    "Tempo_total (min)": list(amr_times.values()),
    "Nº_viagens": list(amr_trips.values())
})

df_orders = pd.DataFrame({
    "Pedido": list(assigned.keys()),
    "Doca_atribuída": [assigned[o] for o in assigned],
    "Demanda_pallets": [orders[o] for o in assigned],
    "Release (min)": [release[o] for o in assigned]
})

print("\nResumo por AMR:")
print(df_amr)

print("\nResumo de pedidos e docas:")
print(df_orders)
