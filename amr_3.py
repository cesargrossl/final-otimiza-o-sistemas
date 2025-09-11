import pulp as pl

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
speed_m_per_min = 100.0   # 6 km/h # 6 km/h = 6000 m / 60 min = 100 m/min
service_time_per_trip = 0.0  # min (coloque >0 se deseja contar carga/descarga)

# Tempo por viagem (ida e volta) por DOCA
trip_time_dock = {d: (2.0 * dist) / speed_m_per_min + service_time_per_trip
                  for d, dist in docks.items()}

# Big-M por pedido (apertado): M_o = demanda do pedido
M = {o: orders[o] for o in orders}

# ----- Modelo -----
prob = pl.LpProblem("AMR_Assignment_Makespan_Min", pl.LpMinimize)

# Variáveis
# z[o,d] = 1 se pedido o vai para doca d
z = pl.LpVariable.dicts("assign", ((o, d) for o in orders for d in docks),
                        lowBound=0, upBound=1, cat="Binary")

# x[k,o,d] = viagens do AMR k para atender pedido o na doca d
x = pl.LpVariable.dicts("trips", ((k, o, d) for k in AMRs for o in orders for d in docks),
                        lowBound=0, cat="Integer")

# Makespan
T = pl.LpVariable("Makespan", lowBound=0, cat="Continuous")

# ----- Função objetivo -----
prob += T, "Minimize_max_AMR_time"

# ----- Restrições -----

# (1) Cada pedido deve ser atribuído a 1 única doca
for o in orders:
    prob += pl.lpSum(z[(o, d)] for d in docks) == 1, f"one_dock_per_order_{o}"

# (2) Cada doca recebe no máximo 1 pedido
for d in docks:
    prob += pl.lpSum(z[(o, d)] for o in orders) <= 1, f"one_order_per_dock_{d}"

# (3) Demanda por pedido: soma das viagens (1 pallet por viagem) = demanda
for o in orders:
    prob += pl.lpSum(x[(k, o, d)] for k in AMRs for d in docks) == orders[o], f"demand_{o}"

# (4) Vínculo x <= M*z (ativa x apenas na doca selecionada para o pedido)
for k in AMRs:
    for o in orders:
        for d in docks:
            prob += x[(k, o, d)] <= M[o] * z[(o, d)], f"link_{k}_{o}_{d}"

# (5) Tempo por AMR limitado por T
for k in AMRs:
    prob += pl.lpSum(trip_time_dock[d] * x[(k, o, d)] for o in orders for d in docks) <= T, f"time_{k}"

# ----- Resolver -----
solver = pl.PULP_CBC_CMD(msg=True)  # msg=True para ver o log
prob.solve(solver)

# ----- Saída -----
print("=" * 60)
print(f"Status da solução: {pl.LpStatus[prob.status]}")
print(f"Makespan ótimo T*: {pl.value(T):.2f} min")

# GAP e limites (se o solver expuser)
try:
    gap = prob.solverModel.solutionGap      # relativo
    best_bound = prob.solverModel.bestBound
    obj_val = prob.solverModel.objectiveValue
    print(f"Gap de otimalidade: {gap*100:.2f}%")
    print(f"Lower Bound reportado: {best_bound}")
    print(f"Upper Bound (solução): {obj_val}")
except Exception:
    print("Solver não forneceu informações detalhadas de gap/limites.")

print("=" * 60)

# Impressão da atribuição pedido->doca
print("Atribuição de pedidos às docas (z[o,d]=1):")
assigned = {}
for o in orders:
    for d in docks:
        if pl.value(z[(o, d)]) > 0.5:
            assigned[o] = d
            print(f"  {o} -> {d}  (t_viagem={trip_time_dock[d]:.2f} min)")
print()

# Detalhes por AMR
for k in AMRs:
    time_k = 0.0
    print(f"== {k} ==")
    for o in orders:
        for d in docks:
            trips_kod = int(pl.value(x[(k, o, d)]))
            if trips_kod > 0:
                t = trip_time_dock[d] * trips_kod
                time_k += t
                print(f"  {o} via {d}: {trips_kod} viagens (1 pallet/viagem) -> tempo {t:.2f} min")
    print(f"  Tempo total {k}: {time_k:.2f} min\n")

# Checagens
print("Checagem demandas (viagens = pallets):")
for o in orders:
    delivered = sum(int(pl.value(x[(k, o, d)])) for k in AMRs for d in docks)
    print(f"  {o}: demanda={orders[o]}  entregue={delivered}")

print("\nChecagem docas: max 1 pedido por doca")
for d in docks:
    total = sum(int(round(pl.value(z[(o, d)]))) for o in orders)
    print(f"  {d}: pedidos atribuídos={total}")

# ============================================================
# Gráficos de comparação e tabelas resumo
# ============================================================
import matplotlib.pyplot as plt
import pandas as pd

# ---- Preparar dados ----
amr_times = {}
amr_trips = {}

for k in AMRs:
    time_k = 0.0
    trips_total = 0
    for o in orders:
        for d in docks:
            trips_kod = int(pl.value(x[(k, o, d)]))
            if trips_kod > 0:
                time_k += trip_time_dock[d] * trips_kod
                trips_total += trips_kod
    amr_times[k] = time_k
    amr_trips[k] = trips_total

# ---- Gráfico 1: Tempo total por AMR ----
plt.figure(figsize=(6,4))
plt.bar(amr_times.keys(), amr_times.values(), color="skyblue")
plt.ylabel("Tempo total (min)")
plt.title("Tempo total por AMR")
plt.show()

# ---- Gráfico 2: Nº de viagens por AMR ----
plt.figure(figsize=(6,4))
plt.bar(amr_trips.keys(), amr_trips.values(), color="lightgreen")
plt.ylabel("Nº de viagens")
plt.title("Viagens por AMR")
plt.show()

# ---- Gráfico 3: Atribuição pedidos -> docas ----
assigned_pairs = [f"{o}->{assigned[o]}" for o in assigned]
plt.figure(figsize=(8,4))
plt.bar(assigned.keys(), [orders[o] for o in assigned], color="salmon")
plt.xticks(rotation=45)
plt.ylabel("Pallets (demanda)")
plt.title("Pedidos atribuídos às docas")
for i, txt in enumerate(assigned_pairs):
    plt.text(i, orders[list(assigned.keys())[i]] + 0.5, txt, ha="center")
plt.show()

# ---- Gráfico 4: Tempos vs Makespan ----
plt.figure(figsize=(6,4))
plt.bar(amr_times.keys(), amr_times.values(), color="cornflowerblue")
plt.axhline(y=pl.value(T), color="red", linestyle="--", label=f"Makespan T* = {pl.value(T):.2f} min")
plt.ylabel("Tempo total (min)")
plt.title("Tempo total por AMR vs Makespan")
plt.legend()
plt.show()

# ============================================================
# Tabelas resumo
# ============================================================
df_amr = pd.DataFrame({
    "AMR": list(amr_times.keys()),
    "Tempo_total (min)": list(amr_times.values()),
    "Nº_viagens": list(amr_trips.values())
})

df_orders = pd.DataFrame({
    "Pedido": list(assigned.keys()),
    "Doca_atribuída": [assigned[o] for o in assigned],
    "Demanda_pallets": [orders[o] for o in assigned]
})

print("\nResumo por AMR:")
print(df_amr)

print("\nResumo de pedidos e docas:")
print(df_orders)
