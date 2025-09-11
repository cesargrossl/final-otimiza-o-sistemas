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
    "P1": 22, "P2": 11, "P3": 32, "P4": 50
}
AMRs = ["AMR1", "AMR2"]

# Parâmetros operacionais
speed_m_per_min = 100.0   # 6 km/h = 6000 m / 60 min = 100 m/min
service_time_per_trip = 0.0  # min (tempo fixo por viagem para carga/descarga; ponha >0 para contar)

# Tempo por viagem (ida e volta) por DOCA
trip_time_dock = {d: (2.0 * dist) / speed_m_per_min + service_time_per_trip
                  for d, dist in docks.items()}

# Big-M por pedido (apertado): M_o = demanda do pedido
M = {o: orders[o] for o in orders}

# ----- Modelo -----
prob = pl.LpProblem("AMR_Assignment_Makespan_Min", pl.LpMinimize)

# Variáveis
# z[o,d] = 1 se pedido o vai para doca d
z = pl.LpVariable.dicts(
    "assign",
    ((o, d) for o in orders for d in docks),
    lowBound=0, upBound=1, cat="Binary"
)

# x[k,o,d] = viagens do AMR k para atender pedido o na doca d
x = pl.LpVariable.dicts(
    "trips",
    ((k, o, d) for k in AMRs for o in orders for d in docks),
    lowBound=0, cat="Integer"
)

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

# (6) Docas ocupadas (bloqueadas): não podem receber pedidos
docks_ocupadas = ["D2", "D3", "D6"]
for d in docks_ocupadas:
    for o in orders:
        prob += z[(o, d)] == 0, f"dock_{d}_ocupada_{o}"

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
        val = pl.value(z[(o, d)])
        if val is not None and val > 0.5:
            assigned[o] = d
            print(f"  {o} -> {d}  (t_viagem={trip_time_dock[d]:.2f} min)")
print()

# Detalhes por AMR
for k in AMRs:
    time_k = 0.0
    print(f"== {k} ==")
    for o in orders:
        for d in docks:
            val = pl.value(x[(k, o, d)])
            trips_kod = int(round(val)) if val is not None else 0
            if trips_kod > 0:
                t = trip_time_dock[d] * trips_kod
                time_k += t
                print(f"  {o} via {d}: {trips_kod} viagens (1 pallet/viagem) -> tempo {t:.2f} min")
    print(f"  Tempo total {k}: {time_k:.2f} min\n")

# Checagens
print("Checagem demandas (viagens = pallets):")
for o in orders:
    delivered = 0
    for k in AMRs:
        for d in docks:
            val = pl.value(x[(k, o, d)])
            delivered += int(round(val)) if val is not None else 0
    print(f"  {o}: demanda={orders[o]}  entregue={delivered}")

print("\nChecagem docas: max 1 pedido por doca")
for d in docks:
    total = 0
    for o in orders:
        val = pl.value(z[(o, d)])
        total += int(round(val)) if val is not None else 0
    ocupado_txt = " (ocupada)" if d in docks_ocupadas else ""
    print(f"  {d}: pedidos atribuídos={total}{ocupado_txt}")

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
            val = pl.value(x[(k, o, d)])
            trips_kod = int(round(val)) if val is not None else 0
            if trips_kod > 0:
                time_k += trip_time_dock[d] * trips_kod
                trips_total += trips_kod
    amr_times[k] = time_k
    amr_trips[k] = trips_total

# ---- Gráfico 1: Tempo total por AMR ----
plt.figure(figsize=(6,4))
plt.bar(list(amr_times.keys()), list(amr_times.values()))
plt.ylabel("Tempo total (min)")
plt.title("Tempo total por AMR")
plt.tight_layout()
plt.show()

# ---- Gráfico 2: Nº de viagens por AMR ----
plt.figure(figsize=(6,4))
plt.bar(list(amr_trips.keys()), list(amr_trips.values()))
plt.ylabel("Nº de viagens")
plt.title("Viagens por AMR")
plt.tight_layout()
plt.show()

# ---- Gráfico 3: Atribuição pedidos -> docas ----
assigned_pairs = [f"{o}->{assigned[o]}" for o in assigned]
plt.figure(figsize=(8,4))
plt.bar(list(assigned.keys()), [orders[o] for o in assigned])
plt.xticks(rotation=45)
plt.ylabel("Pallets (demanda)")
plt.title("Pedidos atribuídos às docas")
for i, o in enumerate(assigned.keys()):
    plt.text(i, orders[o] + 0.5, f"{o}->{assigned[o]}", ha="center")
plt.tight_layout()
plt.show()

# ---- Gráfico 4: Tempos vs Makespan ----
plt.figure(figsize=(6,4))
plt.bar(list(amr_times.keys()), list(amr_times.values()))
plt.axhline(y=pl.value(T), linestyle="--", label=f"Makespan T* = {pl.value(T):.2f} min")
plt.ylabel("Tempo total (min)")
plt.title("Tempo total por AMR vs Makespan")
plt.legend()
plt.tight_layout()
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
print(df_amr.to_string(index=False))

print("\nResumo de pedidos e docas:")
print(df_orders.to_string(index=False))
