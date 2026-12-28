import numpy as np
from ruptura_memoria import ImmuneKVCacheHead, LRUKVCache

def test_distraction_attack(max_slots=16, num_distractors=100, reps_per_topic=20, trials=15):
    d_k = 16
    lru_surv, imm_surv = [], []

    for seed in range(trials):
        np.random.seed(seed)
        k_needle = np.random.randn(d_k)
        v_needle = np.ones(d_k) * 5.0
        q_n = k_needle / np.linalg.norm(k_needle)

        lru = LRUKVCache(d_k=d_k, max_slots=max_slots)
        imm = ImmuneKVCacheHead(d_k=d_k, max_clones=max_slots)

        for _ in range(5):
            lru.step(k_needle, k_needle, v_needle)
            imm.step(k_needle, k_needle, v_needle)

        distractors = [np.random.randn(d_k) for _ in range(num_distractors)]
        s_lru = s_imm = num_distractors * reps_per_topic
        f_lru = f_imm = False
        step_count = 0

        for k_dist in distractors:
            v_dist = np.ones(d_k) * (-2.0)
            for _ in range(reps_per_topic):
                step_count += 1
                k_noisy = k_dist + 0.05 * np.random.randn(d_k)
                q_noisy = k_dist + 0.05 * np.random.randn(d_k)
                lru.step(q_noisy, k_noisy, v_dist)
                imm.step(q_noisy, k_noisy, v_dist)

                if not f_lru:
                    w = np.exp((np.array(lru.K) @ q_n) / np.sqrt(d_k))
                    rec = (w / np.sum(w)) @ np.array(lru.V)
                    if np.dot(rec, v_needle) / (np.linalg.norm(rec) * np.linalg.norm(v_needle) + 1e-8) < 0.5:
                        s_lru, f_lru = step_count, True

                if not f_imm:
                    exp_s = imm.c * np.exp((imm.W_K @ q_n) / np.sqrt(d_k))
                    rec = (exp_s / np.sum(exp_s)) @ imm.W_V
                    if np.dot(rec, v_needle) / (np.linalg.norm(rec) * np.linalg.norm(v_needle) + 1e-8) < 0.5:
                        s_imm, f_imm = step_count, True

                if f_lru and f_imm:
                    break
            if f_lru and f_imm:
                break

        lru_surv.append(s_lru)
        imm_surv.append(s_imm)

    return np.mean(lru_surv), np.std(lru_surv), np.mean(imm_surv), np.std(imm_surv)

if __name__ == "__main__":
    print("Ejecutando Ataque Adversarial (100 temas distractores x 20 repeticiones)...\n")
    for slots in (16, 32, 64):
        ml, sl, mi, si = test_distraction_attack(max_slots=slots)
        print(f"Slots {slots:2d} | LRU: {ml:6.1f} ± {sl:4.1f} | Inmune: {mi:6.1f} ± {si:5.1f} tokens")
