
## Experimento 1D: Ataque de Distracción Adversarial (28 Dic 2026)
- **Setup:** 100 temas distractores x 20 repeticiones (v_dist = -2.0) vs Aguja inicial (v_needle = +5.0).
- **Resultados:** LRU = 12.9-16.7 tokens | Caché Inmune = 47.5 ± 13.7 tokens (16, 32 y 64 slots).
- **Descubrimiento:** El límite no es por falta de memoria ni apoptosis, sino por interferencia en la suma densa de Softmax.
- **Próxima hipótesis:** Aplicar Atención Dispersa (Top-K / umbral de afinidad en lectura) para aislar la señal del ruido de fondo.
