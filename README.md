# Projeto Final – Otimização de Sistemas
## Tema: Otimização de Rotas de AMRs para Abastecimento de Docas

### 📌 Descrição
Este projeto implementa um modelo de **programação linear inteira mista (MILP)** para otimizar a alocação de pedidos às docas e a distribuição de viagens entre AMRs (Autonomous Mobile Robots).  
O objetivo principal é **minimizar o tempo máximo de operação (makespan)** entre os robôs, garantindo o **balanceamento da carga de trabalho** e a **melhor rota de abastecimento**.  

---

### ⚙️ Estrutura do Projeto
- `main.py` → Código-fonte em Python com modelagem e solução usando **PuLP**.  
- `apresentacao.pptx` → Slides da apresentação do projeto.  
- `resultados/` → Gráficos e tabelas gerados automaticamente (tempo por AMR, viagens, alocação de pedidos).  
- `README.md` → Este arquivo de documentação.  

---

### 🛠️ Tecnologias Utilizadas
- **Python 3.x**  
- [PuLP](https://coin-or.github.io/pulp/) → Modelagem de programação linear e inteira  
- **Matplotlib** → Visualização de gráficos  
- **Pandas** → Manipulação de dados e criação de tabelas resumo  

---

### 📊 Formulação do Modelo
- **Função Objetivo:**  
  min T_max  
  Minimizar o tempo máximo de operação entre os AMRs.  

- **Restrições principais:**  
  - Cada pedido é alocado a **exatamente uma doca**.  
  - Cada doca recebe **no máximo um pedido**.  
  - Toda a demanda de pallets deve ser atendida.  
  - Ligação entre variáveis de viagens e alocação de pedidos.  
  - Restrições opcionais de docas ocupadas.  

---

### ✅ Resultados Obtidos
- O modelo alcançou uma **solução ótima** em poucas iterações.  
- Ambos os AMRs finalizaram suas rotas dentro do mesmo tempo máximo (**≈ 96,98 minutos**).  
- **Distribuição equilibrada** das viagens:  
  - AMR1 → 60 viagens  
  - AMR2 → 56 viagens  
