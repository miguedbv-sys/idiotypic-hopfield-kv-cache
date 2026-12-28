import numpy as np

class ImmuneKVCacheHead:
    def __init__(self, d_k=16, max_clones=16, novelty_thresh=0.65, merge_thresh=0.90, 
                 idiotypic_weight=1.5, maturation_thresh=1.05):
        self.d_k = d_k
        self.max_clones = max_clones
        self.novelty_thresh = novelty_thresh
        self.merge_thresh = merge_thresh
        self.idiotypic_weight = idiotypic_weight
        self.maturation_thresh = maturation_thresh
        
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

        logits = (self.W_K @ q_t) / np.sqrt(self.d_k)
        exp_s = self.c * np.exp(logits - np.max(logits))
        weights = exp_s / np.sum(exp_s)
        
        self.utility += weights
        self.maturity += weights
        return weights @ self.W_V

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

class LRUKVCache:
    def __init__(self, d_k=16, max_slots=16):
        self.d_k = d_k
        self.max_slots = max_slots
        self.K, self.V, self.last_used, self.t = [], [], [], 0

    def _norm(self, x):
        return x / (np.linalg.norm(x) + 1e-8)

    def step(self, q_t, k_t, v_t):
        self.t += 1
        q_t, k_t = self._norm(q_t), self._norm(k_t)
        if len(self.K) >= self.max_slots:
            victim = int(np.argmin(self.last_used))
            self.K.pop(victim)
            self.V.pop(victim)
            self.last_used.pop(victim)
        self.K.append(k_t)
        self.V.append(v_t)
        self.last_used.append(self.t)

        logits = (np.array(self.K) @ q_t) / np.sqrt(self.d_k)
        w = np.exp(logits - np.max(logits))
        w /= np.sum(w)
        self.last_used[int(np.argmax(w))] = self.t
        return w @ np.array(self.V)

def medir_ruptura(max_slots, max_steps=2000, trials=15):
    d_k = 16
    lru_res, imm_res = [], []

    for seed in range(trials):
        np.random.seed(seed)
        k_needle = np.random.randn(d_k)
        v_needle = np.ones(d_k) * 5.0
        q_n = k_needle / np.linalg.norm(k_needle)

        lru = LRUKVCache(d_k=d_k, max_slots=max_slots)
        imm = ImmuneKVCacheHead(d_k=d_k, max_clones=max_slots)

        lru.step(k_needle, k_needle, v_needle)
        imm.step(k_needle, k_needle, v_needle)

        s_lru = s_imm = max_steps
        f_lru = f_imm = False

        for t in range(1, max_steps + 1):
            rk, rq, rv = np.random.randn(d_k), np.random.randn(d_k), np.zeros(d_k)
            lru.step(rq, rk, rv)
            imm.step(rq, rk, rv)

            if not f_lru:
                w = np.exp((np.array(lru.K) @ q_n) / np.sqrt(d_k))
                rec = (w / np.sum(w)) @ np.array(lru.V)
                if np.dot(rec, v_needle) / (np.linalg.norm(rec) * np.linalg.norm(v_needle) + 1e-8) < 0.5:
                    s_lru, f_lru = t, True

            if not f_imm:
                exp_s = imm.c * np.exp((imm.W_K @ q_n) / np.sqrt(d_k))
                rec = (exp_s / np.sum(exp_s)) @ imm.W_V
                if np.dot(rec, v_needle) / (np.linalg.norm(rec) * np.linalg.norm(v_needle) + 1e-8) < 0.5:
                    s_imm, f_imm = t, True

            if f_lru and f_imm:
                break

        lru_res.append(s_lru)
        imm_res.append(s_imm)

    return np.mean(lru_res), np.std(lru_res), np.mean(imm_res), np.std(imm_res)

if __name__ == "__main__":
    print("Buscando punto de ruptura en silencio absoluto (Horizonte: 2,000 tokens)...\n")
    for slots in (16, 32, 64):
        m_lru, s_lru, m_imm, s_imm = medir_ruptura(max_slots=slots)
        print(f"Capacidad {slots:2d} slots | LRU: {m_lru:6.1f} ± {s_lru:4.1f} | Inmune: {m_imm:6.1f} ± {s_imm:5.1f} tokens")
