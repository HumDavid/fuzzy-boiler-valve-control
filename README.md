# Controle de Válvula de Caldeira com Sistemas Fuzzy (Mamdani × Larsen)
 
Repositório da **Avaliação Sistemas Fuzzy**: dois sistemas de inferência fuzzy (Mamdani e Larsen) que
estimam a **vazão de saída** de uma caldeira a partir de **Temperatura** e **Pressão**, avaliados nos
itens (a)–(j) do enunciado / Roteiro de Experimentação 1–10.
 
## 1. Instalação e execução
 
```bash
python -m venv .venv && source .venv/bin/activate      # opcional
pip install -r requirements.txt
python main.py                  # executa todos os experimentos
python main.py --only a_b c     # apenas alguns (a_b, c, d, e, f, g, h, i, j)
```
 
Todos os gráficos (`.png`) e tabelas (`.csv`) são salvos automaticamente em
`outputs/figures/`, `outputs/tables/` e o log em `outputs/logs/execucao.log`.
O código é determinístico (não há aleatoriedade). Para o Google Colab use
`notebooks/experimentos_colab.ipynb`.
 
## 2. Estrutura
 
```
src/          config (planta), membership, inference (motor), systems (Mamdani/Larsen)
experiments/  exp_a_b_base, exp_c_surface, exp_d_matrix, exp_e_interp, exp_f_tnorm,
              exp_g_defuzz, exp_h_monotonicity, exp_i_stability, exp_j_robustness
utils/        io_utils, metrics, grids, plotting
main.py       orquestra tudo
```
 
## 3. Modelagem da planta
 
| Variável | Universo | Termos (função de pertinência) |
|---|---|---|
| Temperatura T (°C) | [800, 1200] | Baixa `trapmf(800,800,850,900)`; Média `trimf(850,950,1050)`; Alta `trapmf(1000,1050,1200,1200)` |
| Pressão P (atm) | [4, 12] | Baixa `gaussmf(c=4, σ=1)`; Média `gaussmf(c=8, σ=1,5)`; Alta `gaussmf(c=12, σ=1)` |
| Vazão V (m³/s) | [0, 3] | Baixa `trapmf(0,0,0.5,0.8)`; Média Baixa `trimf(0.5,0.9,1.3)`; Média `trimf(1,1.5,2)`; Média Alta `trimf(1.7,2.2,2.6)`; Alta `trapmf(2.3,2.6,3,3)` |
 
Base de regras (R1–R9): `SE T é a E P é b ENTÃO V é c`
 
| T \ P | Baixa | Média | Alta |
|---|---|---|---|
| **Baixa** | R1: Baixa | R2: Média Baixa | R3: Média |
| **Média** | R4: Média Baixa | R5: Média | R6: Média Alta |
| **Alta** | R7: Média | R8: Média Alta | R9: Alta |
 
## 4. Descrição formal dos sistemas
 
Entradas crisp `x = (T, P)` (fuzzificação *singleton*). Para a regra `R_i: SE T é A_i E P é B_i ENTÃO V é C_i`:
 
1. **Ativação (conectivo E):** `w_i(x) = µ_{A_i}(T) ⋆ µ_{B_i}(P)`, com `⋆ = min` (padrão) ou produto (item f).
2. **Implicação** (único ponto em que os sistemas diferem):
   * **Sistema 1 – Mamdani:** `µ_{C_i}'(v) = min( w_i , µ_{C_i}(v) )` (`np.minimum`).
   * **Sistema 2 – Larsen:** `µ_{C_i}'(v) = w_i · µ_{C_i}(v)` (produto escalar).
3. **Agregação:** `µ_agg(v) = max_i µ_{C_i}'(v)` (`np.maximum`).
4. **Defuzzificação (centroide):** `V* = ∫ v·µ_agg(v) dv / ∫ µ_agg(v) dv` (`skfuzzy.defuzz(v, µ_agg, 'centroid')`),
   com `v` discretizado em 1501 pontos em [0, 3].
 
Ambos usam **exatamente as mesmas** funções de pertinência e as mesmas 9 regras. O motor é próprio
(NumPy, vetorizado) e usa `skfuzzy.trapmf/trimf/gaussmf/defuzz`; o `skfuzzy.control` não foi usado
porque não suporta implicação de Larsen nem troca dinâmica de T-normas/defuzzificadores.
Quando **nenhuma regra dispara** (ex.: T fora de [800, 1200]) a saída é `NaN` (não `0`).
 
## 5. Experimentos e arquivos gerados
 
| Item / Roteiro | Script | Saídas principais |
|---|---|---|
| (a) 1 | `exp_a_b_base.py` | `tables/a_b_tabela1_comparativa.csv` |
| (b) 2 | idem | `tables/b_mre_resumo.csv`, `figures/a_b_desejada_vs_prevista.png` |
| (c) 3 | `exp_c_surface.py` | `figures/c_superficie3d_*.png`, `c_contorno_*.png`, `c_diferenca_larsen_mamdani.png` |
| (d) 4 | `exp_d_matrix.py` | `tables/d_matriz10x10_*.csv`, `figures/d_matriz10x10_*.png` (linhas = T, colunas = P) |
| (e) 5 | `exp_e_interp.py` | `tables/e_interpolacao_vs_exato.csv` (interpolação bilinear × inferência exata × item a) |
| (f) 6 | `exp_f_tnorm.py` | `tables/f_*.csv`, `figures/f_diferenca_tnorma_*.png` (mínimo × produto) |
| (g) 7 | `exp_g_defuzz.py` | `tables/g_*.csv`, `figures/g_defuzzificacao_tabela1.png` (centroid, bisector, mom, som, lom) |
| (h) 8 | `exp_h_monotonicity.py` | `tables/h_regioes_nao_monotonicas.csv`, `h_resumo_monotonicidade.csv`, `figures/h_monotonicidade.png` |
| (i) 9 | `exp_i_stability.py` | `tables/i_*.csv`, `figures/i_sensibilidade_*.png` (perturbação ±1 %) |
| (j) 10 | `exp_j_robustness.py` | `tables/j_robustez_fora_universo.csv`, `figures/j_robustez_varredura.png` |
 
Detalhes metodológicos:
 
* **(b)** Erro relativo `|V_fuzzy − V_desejada| / |V_desejada| · 100`; MRE = média dos 10 testes.
* **(e)** Matriz 10×10 com T e P em 10 pontos igualmente espaçados (800…1200 e 4…12). As 5 novas entradas
  `(815,4.3) (875,5.2) (960,7.8) (1040,9.6) (1180,11.7)` são estimadas por interpolação bilinear
  (`scipy.interpolate.RegularGridInterpolator`) e comparadas à inferência exata e ao teste mais próximo da Tabela 1.
* **(h)** Verifica queda de V (tolerância 1e-4 m³/s) em T↑ (P fixa), P↑ (T fixa), T↑ e P↑ simultâneos e na
  trajetória diagonal, numa grade 41×41; cada trecho violador é logado e salvo em CSV.
* **(i)** Perturbações ±1 % em T, em P e em ambos (entradas saturadas aos universos); reporta ΔV absoluto,
  relativo e ganho (% saída / % entrada); "salto abrupto" se |ΔV| > 0,15 m³/s (5 % da faixa de saída).
* **(j)** Casos T=780/1220 °C e P=3/13 atm, com e sem *clipping*. Sem clipping, as funções de T valem 0 fora
  do universo ⇒ nenhuma regra dispara ⇒ saída indefinida; as gaussianas de P nunca zeram, então a saída
  continua definida (extrapolação implícita). O clipping das entradas elimina o problema e satura a saída
  nos valores de borda.
 
## 6. Observações de referência (execução típica)
 
* MRE ≈ 29 % para ambos (Larsen ligeiramente menor): a base de regras/pertinências do enunciado não
  reproduz com precisão a Tabela 1; discuta isso na análise.
* Larsen e Mamdani diferem pouco na superfície (|Δ| médio ≈ 0,02 m³/s); T-norma produto desloca as saídas
  pouco; `som`/`lom`/`mom` produzem saídas mais "degraus" que o centroide.
* A monotonicidade em T apresenta pequenas quedas locais (< 0,03 m³/s) devido à sobreposição das
  funções de T; em P a superfície é monotônica.
 
Os números exatos devem ser lidos nos CSVs gerados.