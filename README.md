# Homeostatic Idiotypic-Hopfield KV Cache

Investigación experimental sobre arquitecturas de memoria constante $O(1)$ para aprendizaje continuo y atención en secuencia larga, inspiradas en la **Teoría de Redes Idiotípicas (Niels Jerne)** y **Redes de Hopfield**.

## Resultados Experimentales (Fase 1 - Simulación Sintética $d_k=16$)

### 1. Supervivencia en Silencio Absoluto (Horizonte: 2,000 tokens)

| Capacidad | LRU Estándar | Caché KV Inmune (Con Maduración) |
| :--- | :---: | :---: |
| **16 slots** | 22.8 ± 5.9 tokens | **2000.0 ± 0.0 tokens** |
| **32 slots** | 44.4 ± 13.1 tokens | **2000.0 ± 0.0 tokens** |
| **64 slots** | 88.8 ± 29.1 tokens | **2000.0 ± 0.0 tokens** |

### 2. Resiliencia bajo Ataque Adversarial (100 temas distractores x 20 repeticiones)

| Capacidad | LRU Estándar | Inmune Denso (Softmax) | Inmune Disperso (Top-K + Umbral) |
| :--- | :---: | :---: | :---: |
| **16 slots** | 12.9 ± 0.3 tokens | 47.5 ± 13.7 tokens | **321.0 ± 59.8 tokens** |
| **32 slots** | 16.7 ± 0.9 tokens | 47.5 ± 13.7 tokens | **841.0 ± 224.7 tokens** |
| **64 slots** | 16.7 ± 0.9 tokens | 47.5 ± 13.7 tokens | **1763.3 ± 236.0 tokens** |

## Estado del Proyecto
- [x] **Fase 1:** Formalización matemática, homeostasis ($N_{\max}$ fijo), filtro de maduración y atención dispersa.
- [ ] **Fase 2:** Evaluación sobre texto real acoplado a embeddings de modelos preentrenados (GPT-2 / Qwen).
