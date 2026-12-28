import numpy as np

class SparseImmuneKVCacheHead:
    def __init__(self, d_k=16, max_clones=16, novelty_thresh=0.65, merge_thresh=0.90, 
                 idiotypic_weight=1.5, maturation_thresh=1.05, read_thresh=0.60, top_k=3):
        self.d_k = d_k
        self.max_clones = max_clones
        self.novelty_thresh = novelty_thresh
        self.merge_thresh = merge_thresh
        self.idiotypic_weight = idiotypic_weight
        self.maturation_thresh = maturation_thresh
        self.read_thresh = read_thresh
        self.top_k = top_k
        
        self.W_K = np.empty((0, d_k))
        self.W_V = np.empty((0, d_k))
        self.c = np.empty(0)
        self.utility = np.empty(0)
        self.maturity = np.empty(0)

    def _norm(self, x):
        return x / (np.linalg.norm(x) + 1e-8)

    def _get_mature_J(self):
        if len(self.W_K) <= 1:
            return np.zeros((len(self.W_K), len(self.W_K)))
        J = np.maximum(0.0, -(self.W_K @ self.W_K.T))
        np.fill_diagonal(J, 0.0)
        mature_mask = (self.maturity >= self.maturation_thresh).astype(float)
        return J * np.outer(mature_mask, mature_mask)

    def read(self, q_t):
        q_t = self._norm(q_t)
        sims = self.W_K @ q_t
        valid_mask = sims >= self.read_thresh
        if not np.any(valid_mask):
            return np.zeros(self.d_k), np.zeros(len(self.W_K))
        
        masked_sims = np.where(valid_mask, sims, -np.inf)
        k_actual = min(self.top_k, np.sum(valid_mask))
        top_indices = np.argsort(masked_sims)[-k_actual:]
        
        logits = sims[top_indices] / np.sqrt(self.d_k)
        exp_s = self.c[top_indices] * np.exp(logits - np.max(logits))
        w_top = exp_s / np.sum(exp_s)
        
        weights = np.zeros(len(self.W_K))
        weights[top_indices] = w_top
        return weights @ self.W_V, weights

    def step(self, q_t, k_t, v_t):
        q_t, k_t = self._norm(q_t), self._norm(k_t)
        self.utility *= 0.995

        if len(self.W_K) == 0:
            self._add(k_t, v_t)
        else:
            sims = self.W_K @ k_t
            max_sim = np.max(sims)
            best_idx = int(np.argmax(sims))

            if max_sim > self.merge_thresh:
                self.W_K[best_idx] = self._norm(0.85 * self.W_K[best_idx] + 0.15 * k_t)
                self.W_V[best_idx] = 0.85 * self.W_V[best_idx] + 0.15 * v_t
                self.c[best_idx] = min(2.0, self.c[best_idx] + 0.1)
                self.utility[best_idx] += 1.0
                self.maturity[best_idx] += 0.5
            elif max_sim < self.novelty_thresh:
                if len(self.W_K) >= self.max_clones:
                    J_mat = self._get_mature_J()
                    idiotypic_support = self.idiotypic_weight * (J_mat @ self.c)
                    victim = int(np.argmin(self.utility + idiotypic_support))
                    self._remove(victim)
                self._add(k_t, v_t)
            else:
                self.utility[best_idx] += 0.5
                self.maturity[best_idx] += 0.25

        J_mat = self._get_mature_J()
        if len(self.W_K) > 1:
            self.c = np.clip(self.c + 0.05 * (J_mat @ self.c - 0.1 * self.c), 0.2, 2.0)

        out, weights = self.read(q_t)
        self.utility += weights
        self.maturity += weights
        return out

    def _add(self, k, v):
        self.W_K = np.vstack([self.W_K, k]) if self.W_K.size else k.reshape(1, -1)
        self.W_V = np.vstack([self.W_V, v]) if self.W_V.size else v.reshape(1, -1)
        self.c = np.append(self.c, 1.0)
        self.utility = np.append(self.utility, 1.0)
        self.maturity = np.append(self.maturity, 0.0)

    def _remove(self, idx):
        self.W_K = np.delete(self.W_K, idx, axis=0)
        self.W_V = np.delete(self.W_V, idx, axis=0)
        self.c = np.delete(self.c, idx)
        self.utility = np.delete(self.utility, idx)
        self.maturity = np.delete(self.maturity, idx)

def test_sparse_attack(max_slots=16, num_distractors=100, reps_per_topic=20, trials=15):
    d_k = 16
    imm_surv = []
    for seed in range(trials):
        np.random.seed(seed)
        k_needle = np.random.randn(d_k)
        v_needle = np.ones(d_k) * 5.0
        imm = SparseImmuneKVCacheHead(d_k=d_k, max_clones=max_slots)

        for _ in range(5):
            imm.step(k_needle, k_needle, v_needle)

        distractors = [np.random.randn(d_k) for _ in range(num_distractors)]
        s_imm = num_distractors * reps_per_topic
        f_imm = False
        step_count = 0

        for k_dist in distractors:
            v_dist = np.ones(d_k) * (-2.0)
            for _ in range(reps_per_topic):
                step_count += 1
                k_noisy = k_dist + 0.05 * np.random.randn(d_k)
                q_noisy = k_dist + 0.05 * np.random.randn(d_k)
                imm.step(q_noisy, k_noisy, v_dist)

                if not f_imm:
                    rec, _ = imm.read(k_needle)
                    sim = np.dot(rec, v_needle) / (np.linalg.norm(rec) * np.linalg.norm(v_needle) + 1e-8)
                    if sim < 0.5:
                        s_imm, f_imm = step_count, True
                        break
            if f_imm:
                break
        imm_surv.append(s_imm)
    return np.mean(imm_surv), np.std(imm_surv)

if __name__ == "__main__":
    print("Probando Atención Dispersa (Top-K + Umbral) bajo Ataque Adversarial...\n")
    for slots in (16, 32, 64):
        mi, si = test_sparse_attack(max_slots=slots)
        print(f"Slots {slots:2d} | Inmune Disperso: {mi:6.1f} ± {si:5.1f} tokens")
