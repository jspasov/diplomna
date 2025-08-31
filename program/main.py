from itertools import combinations, chain
from math import factorial, ceil

import os, csv

#Данни: 5 играча × 8 характеристики + роли

players = [
    {"name":"P1","role":"WM",
     "speed":0.86,"pass":0.78,"dribble":0.81,"finish":0.74,
     "tackle":0.52,"position":0.68,"stamina":0.83,"strength":0.66},
    {"name":"P2","role":"WM",
     "speed":0.84,"pass":0.75,"dribble":0.77,"finish":0.70,
     "tackle":0.50,"position":0.65,"stamina":0.80,"strength":0.64},
    {"name":"P3","role":"CM",
     "speed":0.74,"pass":0.86,"dribble":0.72,"finish":0.60,
     "tackle":0.62,"position":0.82,"stamina":0.88,"strength":0.72},
    {"name":"P4","role":"DM",
     "speed":0.68,"pass":0.74,"dribble":0.60,"finish":0.52,
     "tackle":0.86,"position":0.88,"stamina":0.90,"strength":0.84},
    {"name":"P5","role":"AM",
     "speed":0.78,"pass":0.84,"dribble":0.85,"finish":0.82,
     "tackle":0.44,"position":0.70,"stamina":0.76,"strength":0.62},
]

ATTRS = ["speed","pass","dribble","finish","tackle","position","stamina","strength"]

#Тегла по стратегия

WEIGHTS = {
    "attack":  {"speed":0.18, "pass":0.22, "dribble":0.18, "finish":0.22,
                "tackle":0.05, "position":0.05, "stamina":0.05, "strength":0.05},
    "defense": {"speed":0.06, "pass":0.10, "dribble":0.06, "finish":0.06,
                "tackle":0.24, "position":0.22, "stamina":0.16, "strength":0.10}
}

#Синергия (по двойки)

SYNERGY = {
    "attack":  {"alpha_pf": 0.25, "alpha_dp": 0.10},
    "defense": {"alpha_tp": 0.25, "alpha_ss": 0.10},
}

#Политика за роли

ROLE_POLICY = {
    "attack":  {"min": {"CM":1, "WM":1},         "bonus_per_ok": 0.08, "penalty_per_miss": 0.12, "need_two_WM": True},
    "defense": {"min": {"CM":1, "DM":1, "WM":1}, "bonus_per_ok": 0.08, "penalty_per_miss": 0.12, "need_two_WM": False},
}

# Помощни функции

def role_counts(players, S_idx):
    counts = {"CM":0,"DM":0,"AM":0,"WM":0}
    for i in S_idx:
        r = players[i]["role"]
        if r in counts:
            counts[r] += 1
    return counts

def scaled_minima(policy_min: dict, coalition_size: int):
    scaled = {}
    for role, m in policy_min.items():
        scaled[role] = max(0, ceil(m * coalition_size / 4))
    return scaled

def scaled_two_wm_flag(need_two_wm: bool, coalition_size: int):
    if not need_two_wm:
        return 0
    return ceil(2 * coalition_size / 4)

# Оценъчна функция 

def eval_coalition(players, S_idx, strategy="attack",
                   weights=WEIGHTS, synergy=SYNERGY, role_policy=ROLE_POLICY):
    w = weights[strategy]
    k_idx = list(S_idx)
    k = len(k_idx)

    lin = 0.0
    for i in k_idx:
        p = players[i]
        lin += sum(w[a] * p[a] for a in ATTRS)

    syn = 0.0
    for a, b in combinations(k_idx, 2):
        pa, pb = players[a], players[b]
        if strategy == "attack":
            syn += synergy["attack"]["alpha_pf"] * (pa["pass"]*pb["finish"] + pb["pass"]*pa["finish"])
            syn += synergy["attack"]["alpha_dp"] * (pa["dribble"]*pb["pass"] + pb["dribble"]*pa["pass"])
        else:
            syn += synergy["defense"]["alpha_tp"] * (pa["tackle"]*pb["position"] + pb["tackle"]*pa["position"])
            syn += synergy["defense"]["alpha_ss"] * (pa["stamina"]*pb["strength"] + pb["stamina"]*pa["strength"])

    counts = role_counts(players, k_idx)
    policy = role_policy[strategy]
    cover_bonus = 0.0
    penalty = 0.0

    min_scaled = scaled_minima(policy["min"], k)
    for role, m in min_scaled.items():
        if counts.get(role, 0) >= m:
            cover_bonus += policy["bonus_per_ok"]
        else:
            penalty += policy["penalty_per_miss"]

    needed_wm = scaled_two_wm_flag(policy.get("need_two_WM", False), k)
    if needed_wm > 0:
        if counts["WM"] >= needed_wm:
            cover_bonus += policy["bonus_per_ok"]
        else:
            penalty += policy["penalty_per_miss"]

    return lin + syn + cover_bonus - penalty

# Всички коалиции от размер r

def all_coalitions_of_size(n, r):
    return list(combinations(range(n), r))

# Най-добра четворка

def best_coalition(players, strategy="attack"):
    n = len(players)
    best_val, best_S = float("-inf"), None
    for S in combinations(range(n), 4):
        val = eval_coalition(players, S, strategy=strategy)
        if val > best_val:
            best_val, best_S = val, S
    return best_S, best_val

# Шепли

def shapley_values(players, strategy="attack"):
    n = len(players)
    N = set(range(n))
    phi = [0.0]*n
    for i in range(n):
        for r in range(0, n):
            for S in combinations(N - {i}, r):
                S = set(S)
                S_with_i = tuple(sorted(S | {i}))
                S_only   = tuple(sorted(S))
                v_with = eval_coalition(players, S_with_i, strategy)
                v_wo   = eval_coalition(players, S_only,   strategy)
                marginal = v_with - v_wo
                weight = factorial(len(S))*factorial(n-len(S)-1)/factorial(n)
                phi[i] += weight * marginal
    return phi

# Банцхаф

def banzhaf_index(players, strategy="attack", tau_ratio=0.50):
    n = len(players)
    _, best_val = best_coalition(players, strategy)
    tau = tau_ratio * best_val

    counts = [0]*n
    total_critical = 0

    for r in range(1, 5):
        for S in combinations(range(n), r):
            vS = eval_coalition(players, S, strategy)
            if vS >= tau:
                for idx in S:
                    T = tuple(i for i in S if i != idx)
                    vT = eval_coalition(players, T, strategy)
                    if vT < tau:
                        counts[idx] += 1
                        total_critical += 1

    if total_critical == 0:
        return [0]*n, tau
    beta = [c/total_critical for c in counts]
    return beta, tau

# Харшани 

def harsanyi_dividends(players, strategy="attack"):
    n = len(players)
    subsets = []
    for r in range(0, n+1):
        subsets += list(combinations(range(n), r))

    v_cache = {}
    for S in subsets:
        v_cache[frozenset(S)] = eval_coalition(players, S, strategy)

    dividends = {}
    for S in subsets:
        FS = frozenset(S)
        total = 0.0
        for r in range(0, len(S)+1):
            for T in combinations(S, r):
                FT = frozenset(T)
                sign = (-1)**(len(S)-len(T))
                total += sign * v_cache[FT]
        dividends[FS] = total
    return dividends

def pair_harsanyi(dividends):
    pairs = {S: val for S, val in dividends.items() if len(S)==2}
    out = [ (tuple(sorted(list(S))), v) for S, v in pairs.items() ]
    out.sort(key=lambda x: x[1], reverse=True)
    return out

# ESS (single swap)

def ess_check_single_swap(players, S_star, strategy="attack"):
    S_star = set(S_star)
    all_idx = set(range(len(players)))
    outsiders = list(all_idx - S_star)
    v_star = eval_coalition(players, tuple(sorted(S_star)), strategy)
    improvements = []
    for out in outsiders:
        for i in list(S_star):
            S_new = tuple(sorted((S_star - {i}) | {out}))
            v_new = eval_coalition(players, S_new, strategy)
            if v_new > v_star:
                improvements.append( (S_new, v_new) )
    return v_star, improvements

# Репликаторна динамика

def replicator_over_quads(players, strategy="attack", steps=10):
    quads = all_coalitions_of_size(len(players), 4)
    vals = [eval_coalition(players, S, strategy) for S in quads]
    x = [1/len(quads)]*len(quads)
    history = [x[:]]

    for _ in range(steps):
        avg = sum(xi*vi for xi,vi in zip(x, vals))
        x = [xi * (vi/avg) for xi,vi in zip(x, vals)]
        s = sum(x)
        x = [xi/s for xi in x]
        history.append(x[:])

    return quads, vals, history

# Запазване на резултатите

def save_quads_csv(players, strategy, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    all4 = all_coalitions_of_size(len(players), 4)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["coalition","value","strategy"])
        for S in all4:
            names = [players[i]["name"] for i in S]
            val = eval_coalition(players, S, strategy)
            w.writerow(["-".join(names), round(val,4), strategy])

def save_shapley_csv(phi, strategy, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["player","shapley","strategy"])
        for i, val in enumerate(phi, start=1):
            w.writerow([f"P{i}", round(val,4), strategy])

def save_banzhaf_csv(beta, tau, strategy, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["player","banzhaf","tau","strategy"])
        for i, val in enumerate(beta, start=1):
            w.writerow([f"P{i}", round(val,4), round(tau,4), strategy])

def save_harsanyi_pairs_csv(pairs, strategy, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair","dividend","strategy"])
        for (i,j), v in pairs:
            w.writerow([f"P{i+1}-P{j+1}", round(v,4), strategy])

def save_replicator_csv(quads, last_freqs, players, strategy, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["coalition","freq","value","strategy"])
        for S, freq in zip(quads, last_freqs):
            names = [players[i]["name"] for i in S]
            val = eval_coalition(players, S, strategy)
            w.writerow(["-".join(names), round(freq,4), round(val,4), strategy])

# MAIN

if __name__ == "__main__":
    for strategy in ["attack", "defense"]:
        print(f"\n=== Strategy: {strategy.upper()} ===")

        # 1) Най-добра четворка
        S_best, v_best = best_coalition(players, strategy)
        names_best = [players[i]["name"] for i in S_best]
        print("Best 4:", names_best, "value =", round(v_best, 4))

        # 2) Всички четворки
        print("\nAll quadruples:")
        all4 = all_coalitions_of_size(len(players), 4)
        for S in all4:
            val = eval_coalition(players, S, strategy)
            print([players[i]["name"] for i in S], "->", round(val,4))

        # 3) Шапли
        phi = shapley_values(players, strategy)
        print("\nShapley values:")
        for i, val in enumerate(phi, start=1):
            print(f"P{i}: {val:.4f}")

        # 4) Банцхаф
        beta, tau = banzhaf_index(players, strategy, tau_ratio=0.8)
        print(f"\nBanzhaf (tau={tau:.4f}):")
        for i, val in enumerate(beta, start=1):
            print(f"P{i}: {val:.4f}")

        # 5) Харшани (по двойки)
        divs = harsanyi_dividends(players, strategy)
        pairs = pair_harsanyi(divs)
        print("\nTop pair Harsanyi dividends:")
        for (i,j), v in pairs:
            print(f"(P{i+1}, P{j+1}) -> {v:.4f}")

        # 6) ESS-проверка
        v_star, improvements = ess_check_single_swap(players, S_best, strategy)
        print("\nESS check (single swap):")
        print("v(S*):", round(v_star,4))
        if not improvements:
            print("No improving single-swap -> ESS (in this sense).")
        else:
            for S_new, v_new in improvements:
                nm = [players[i]["name"] for i in S_new]
                print("Improving:", nm, "->", round(v_new,4))

        # 7) Репликаторна динамика
        quads, vals, hist = replicator_over_quads(players, strategy, steps=8)
        print("\nReplicator, final frequencies over quadruples:")
        last = hist[-1]
        for S, x in zip(quads, last):
            nm = [players[i]["name"] for i in S]
            print(nm, "freq =", round(x,4), "v=", round(eval_coalition(players, S, strategy),4))

        #Запис на резултатите в папка output/
        save_quads_csv(players, strategy, f"output/quads_{strategy}.csv")
        save_shapley_csv(phi, strategy, f"output/shapley_{strategy}.csv")
        save_banzhaf_csv(beta, tau, strategy, f"output/banzhaf_{strategy}.csv")
        save_harsanyi_pairs_csv(pairs, strategy, f"output/harsanyi_{strategy}.csv")
        save_replicator_csv(quads, last, players, strategy, f"output/replicator_{strategy}.csv")
