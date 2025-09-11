import pulp as pl

# ============================
# AMR Route Balancing (MILP)
# Minimiza o makespan entre 2 AMRs
# ============================

# ----- Entrada de dados -----
docks = {"D1": 60, "D2": 72, "D3": 85, "D4": 93, "D5": 101, "D6": 112, "D7": 125}
orders = {"P1": 22, "P2": 12, "P3": 32, "P4": 50}
AMRs = ["AMR1", "AMR2"]
order_to_dock = {"P1": "D1", "P2": "D3", "P3": "D5", "P4": "D7"}

capacity_per_trip = 2
speed_m_per_min = 100.0
service_time_per_trip = 0.0

trip_time = {}
for o in orders:
    d = docks[order_to_dock[o]]
    trip_time[o] = (2.0 * d) / speed_m_per_min + service_time_per_trip

# ----- Modelo -----
prob = pl.LpProblem("AMR_Makespan_Minimization", pl.LpMinimize)

x = pl.LpVariable.dicts("trips", ((k, o) for k in AMRs for o in orders), lowBound=0, cat="Integer")
y = pl.LpVariable.dicts("pallets", ((k, o) for k in AMRs for o in orders), lowBound=0, cat="Integer")
T = pl.LpVariable("Makespan", lowBound=0, cat="Continuous")

# FO
prob += T, "Minimize_the_max_AMR_time"

# Restrições
for o in orders:
    prob += pl.lpSum(y[(k, o)] for k in AMRs) == orders[o], f"demand_{o}"

for k in AMRs:
    for o in orders:
        prob += y[(k, o)] <= capacity_per_trip * x[(k, o)], f"capacity_{k}_{o}"

for k in AMRs:
    prob += pl.lpSum(trip_time[o] * x[(k, o)] for o in orders) <= T, f"time_{k}"

# ----- Resolver -----
solver = pl.PULP_CBC_CMD(msg=True)  # msg=True pra ver log detalhado
prob.solve(solver)

# ----- Resultados -----
print("="*40)
print(f"Status da solução: {pl.LpStatus[prob.status]}")
print(f"Valor ótimo da função objetivo (makespan): {pl.value(T):.2f} min")

# Gap e limites (se disponíveis)
try:
    gap = prob.solverModel.solutionGap  # gap relativo
    best_bound = prob.solverModel.bestBound
    obj_val = prob.solverModel.objectiveValue

    print(f"Gap de otimalidade: {gap*100:.2f}%")
    print(f"Limite inferior (Lower Bound): {best_bound}")
    print(f"Limite superior (Upper Bound / solução encontrada): {obj_val}")
except:
    print("Solver não forneceu informações detalhadas de gap/limites.")

print("="*40)

# ----- Detalhes por AMR -----
for k in AMRs:
    time_k = sum(trip_time[o] * pl.value(x[(k, o)]) for o in orders)
    print(f"== {k} ==")
    print(f"  Tempo estimado: {time_k:.2f} min")
    for o in orders:
        trips_ko = int(pl.value(x[(k, o)]))
        pallets_ko = int(pl.value(y[(k, o)]))
        if trips_ko > 0:
            doc = order_to_dock[o]
            print(f"  Pedido {o} na doca {doc}: {pallets_ko} pallets em {trips_ko} viagens")
    print()

print("Checagem demandas:")
for o in orders:
    delivered = sum(int(pl.value(y[(k, o)])) for k in AMRs)
    print(f"  {o}: demanda={orders[o]} entregue={delivered}")
