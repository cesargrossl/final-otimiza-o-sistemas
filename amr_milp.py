# ============================
# AMR Route Balancing (MILP)
# Minimiza o makespan entre 2 AMRs
# ============================

# 1) Importa a biblioteca de PLIM
import pulp as pl  # PuLP fornece modelagem e chama o solver CBC padrão

# 2) --------------------------
# ENTRADA DE DADOS (edite aqui)
# 2.1) Docas e distâncias (m)
docks = {
    "D1": 60,
    "D2": 72,
    "D3": 85,
    "D4": 93,
    "D5": 101,
    "D6": 112,
    "D7": 125,
}

# 2.2) Pedidos (pallets por pedido)
orders = {
    "P1": 22,
    "P2": 12,
    "P3": 32,
    "P4": 50,
}

# 2.3) AMRs disponíveis
AMRs = ["AMR1", "AMR2"]

# 2.4) Mapeamento (pedido -> doca)
#     Altere conforme sua realidade. Aqui escolhemos uma doca para cada pedido.
order_to_dock = {
    "P1": "D1",
    "P2": "D3",
    "P3": "D5",
    "P4": "D7",
}

# 2.5) Parâmetros operacionais
capacity_per_trip = 2       # C (pallets por viagem) — edite se seu AMR levar 1, 3, etc.
speed_m_per_min = 100.0     # 6 km/h = 100 metros por minuto
service_time_per_trip = 0.0 # tempo fixo por viagem (min). Use >0 se quiser considerar carga/descarga.

# 2.6) Tempo por viagem (ida e volta) para cada pedido
trip_time = {}
for o in orders:
    d = docks[order_to_dock[o]]             # distância buffer→doca do pedido o
    trip_time[o] = (2.0 * d) / speed_m_per_min + service_time_per_trip  # minutos por viagem

# 3) --------------------------
# MODELO DE OTIMIZAÇÃO
# 3.1) Cria um problema de minimização
prob = pl.LpProblem("AMR_Makespan_Minimization", pl.LpMinimize)

# 3.2) Variáveis inteiras: x[k,o] = número de viagens do AMR k para pedido o
x = pl.LpVariable.dicts("trips", ((k, o) for k in AMRs for o in orders), lowBound=0, cat="Integer")

# 3.3) Variáveis inteiras: y[k,o] = pallets entregues pelo AMR k ao pedido o
y = pl.LpVariable.dicts("pallets", ((k, o) for k in AMRs for o in orders), lowBound=0, cat="Integer")

# 3.4) Variável contínua: T = makespan (min)
T = pl.LpVariable("Makespan", lowBound=0, cat="Continuous")

# 3.5) Função objetivo: minimizar T
prob += T, "Minimize_the_max_AMR_time"

# 4) --------------------------
# RESTRIÇÕES
# 4.1) Atender exatamente a demanda de cada pedido
for o in orders:
    prob += pl.lpSum(y[(k, o)] for k in AMRs) == orders[o], f"demand_{o}"

# 4.2) Capacidade: não dá pra entregar mais pallets do que cabem nas viagens feitas
for k in AMRs:
    for o in orders:
        prob += y[(k, o)] <= capacity_per_trip * x[(k, o)], f"capacity_link_{k}_{o}"

# 4.3) Tempo por AMR não pode ultrapassar T (balanceamento de carga)
for k in AMRs:
    prob += pl.lpSum(trip_time[o] * x[(k, o)] for o in orders) <= T, f"time_bound_{k}"

# 5) --------------------------
# RESOLUÇÃO
solver = pl.PULP_CBC_CMD(msg=False)  # CBC é o solver padrão (open-source)
prob.solve(solver)

# 6) --------------------------
# SAÍDA: imprime resultados
print(f"Status: {pl.LpStatus[prob.status]}")
print(f"Tempo total (makespan) ótimo T*: {pl.value(T):.2f} min\n")

total_time_per_amr = {}
for k in AMRs:
    time_k = sum(trip_time[o] * pl.value(x[(k, o)]) for o in orders)
    total_time_per_amr[k] = time_k
    print(f"== {k} ==")
    print(f"  Tempo estimado: {time_k:.2f} min")
    for o in orders:
        trips_ko = int(pl.value(x[(k, o)]))
        pallets_ko = int(pl.value(y[(k, o)]))
        if trips_ko > 0 or pallets_ko > 0:
            doc = order_to_dock[o]
            print(f"  Pedido {o} na doca {doc}: {pallets_ko} pallets em {trips_ko} viagens (t_viagem={trip_time[o]:.2f} min)")
    print()

# 7) Checagem simples de somatórios
print("Checagem demandas:")
for o in orders:
    delivered = sum(int(pl.value(y[(k, o)])) for k in AMRs)
    print(f"  {o}: demanda={orders[o]}  entregue={delivered}")
