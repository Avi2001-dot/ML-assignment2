import os
import time
import random
import hashlib
import itertools
import numpy as np
from collections import defaultdict


# --- Helper functions ---

def load_document(filepath):
    with open(filepath, 'r') as f:
        return f.read().strip()

def char_kgrams(text, k):
    return set(text[i:i+k] for i in range(len(text) - k + 1))

def word_kgrams(text, k):
    words = text.split()
    return set(tuple(words[i:i+k]) for i in range(len(words) - k + 1))

def jaccard(set_a, set_b):
    if not set_a and not set_b:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union > 0 else 0.0

def gen_hash_funcs(t, m=10007):
    """Generate t hash functions h(x) = (a*x + b) % m"""
    funcs = []
    for _ in range(t):
        a = random.randint(1, m - 1)
        b = random.randint(0, m - 1)
        funcs.append((a, b, m))
    return funcs

def shingle_to_int(s):
    if isinstance(s, tuple):
        s = ' '.join(s)
    return int(hashlib.md5(s.encode('utf-8')).hexdigest(), 16)

def minhash_sig(shingle_set, hash_funcs):
    t = len(hash_funcs)
    sig = [float('inf')] * t
    for s in shingle_set:
        v = shingle_to_int(s)
        for i, (a, b, m) in enumerate(hash_funcs):
            h = (a * v + b) % m
            if h < sig[i]:
                sig[i] = h
    return sig

def approx_jaccard(sig_a, sig_b):
    return sum(1 for a, b in zip(sig_a, sig_b) if a == b) / len(sig_a)

def load_movielens(path="ml-100k/u.data"):
    user_movies = defaultdict(set)
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            uid = int(parts[0])
            mid = int(parts[1])
            user_movies[uid].add(mid)
    return user_movies

def lsh_candidates(sigs, users, b, r):
    """Banding technique to find candidate pairs"""
    candidates = set()
    for band in range(r):
        buckets = defaultdict(list)
        start = band * b
        end = start + b
        for u in users:
            portion = tuple(sigs[u][start:end])
            buckets[hash(portion)].append(u)
        for bucket in buckets.values():
            if len(bucket) > 1:
                for i in range(len(bucket)):
                    for j in range(i+1, len(bucket)):
                        pair = (min(bucket[i], bucket[j]), max(bucket[i], bucket[j]))
                        candidates.add(pair)
    return candidates


# ===================== Q1: k-Grams =====================

def question1():
    print("=" * 60)
    print("QUESTION 1: k-Grams")
    print("=" * 60)

    docs = {}
    for i in range(1, 5):
        docs[f"D{i}"] = load_document(f"D{i}.txt")

    kgrams = {}

    # 1A: build k-gram sets
    print("\nCharacter 2-grams:")
    for name, text in docs.items():
        g = char_kgrams(text, 2)
        kgrams[(name, 'c2')] = g
        print(f"  {name}: {len(g)} unique")

    print("\nCharacter 3-grams:")
    for name, text in docs.items():
        g = char_kgrams(text, 3)
        kgrams[(name, 'c3')] = g
        print(f"  {name}: {len(g)} unique")

    print("\nWord 2-grams:")
    for name, text in docs.items():
        g = word_kgrams(text, 2)
        kgrams[(name, 'w2')] = g
        print(f"  {name}: {len(g)} unique")

    # 1B: Jaccard for all pairs x all gram types
    print("\n--- Jaccard Similarities ---")
    pairs = list(itertools.combinations(["D1","D2","D3","D4"], 2))

    for gtype, label in [('c2','Char 2-grams'), ('c3','Char 3-grams'), ('w2','Word 2-grams')]:
        print(f"\n  {label}:")
        for d1, d2 in pairs:
            sim = jaccard(kgrams[(d1, gtype)], kgrams[(d2, gtype)])
            print(f"    J({d1},{d2}) = {sim:.6f}")

    return kgrams


# ===================== Q2: Min-Hashing =====================

def question2():
    print("\n" + "=" * 60)
    print("QUESTION 2: Min-Hashing")
    print("=" * 60)

    d1 = char_kgrams(load_document("D1.txt"), 3)
    d2 = char_kgrams(load_document("D2.txt"), 3)
    exact = jaccard(d1, d2)
    print(f"\nExact Jaccard(D1,D2) with 3-grams: {exact:.6f}")

    # 2A
    print("\n--- 2A: Approx Jaccard for different t ---")
    print(f"  {'t':>6}  {'Approx':>10}  {'Exact':>10}  {'Error':>10}  {'Time(s)':>10}")

    for t in [20, 60, 150, 300, 600]:
        random.seed(42)
        start = time.time()
        hf = gen_hash_funcs(t)
        s1 = minhash_sig(d1, hf)
        s2 = minhash_sig(d2, hf)
        aj = approx_jaccard(s1, s2)
        elapsed = time.time() - start
        print(f"  {t:>6}  {aj:>10.6f}  {exact:>10.6f}  {abs(aj-exact):>10.6f}  {elapsed:>10.4f}")

    # 2B: find good t
    print("\n--- 2B: Finding good t value ---")
    print(f"  {'t':>6}  {'Avg Error':>10}  {'Avg Time':>10}")

    for t in [20, 40, 60, 80, 100, 150, 200, 300, 400, 600, 800, 1000]:
        errors, times = [], []
        for run in range(5):
            random.seed(run * 100 + t)
            hf = gen_hash_funcs(t)
            start = time.time()
            s1 = minhash_sig(d1, hf)
            s2 = minhash_sig(d2, hf)
            aj = approx_jaccard(s1, s2)
            times.append(time.time() - start)
            errors.append(abs(aj - exact))
        print(f"  {t:>6}  {np.mean(errors):>10.6f}  {np.mean(times):>10.4f}")

    print("\n  => t=150-300 gives good accuracy/speed tradeoff.")
    print("     Beyond t=300, diminishing returns on accuracy.")


# ===================== Q3: LSH =====================

def question3():
    print("\n" + "=" * 60)
    print("QUESTION 3: LSH")
    print("=" * 60)

    t = 160
    tau = 0.7

    def s_curve(s, b, r):
        return 1.0 - (1.0 - s**b)**r

    # 3A: find best b, r where b*r = t
    print(f"\n--- 3A: Best b,r for t={t}, tau={tau} ---")
    print(f"  {'b':>4}  {'r':>4}  {'f(tau)':>10}  {'Threshold':>10}")

    best_b, best_r, best_score = None, None, float('inf')
    for b in range(1, t+1):
        if t % b != 0:
            continue
        r = t // b
        ft = s_curve(tau, b, r)
        threshold = (1.0/r) ** (1.0/b)
        score = abs(threshold - tau)
        print(f"  {b:>4}  {r:>4}  {ft:>10.6f}  {threshold:>10.6f}")
        if score < best_score:
            best_score = score
            best_b, best_r = b, r

    print(f"\n  Best: b={best_b}, r={best_r}")
    print(f"  f(tau) = {s_curve(tau, best_b, best_r):.6f}")

    # 3B: probability for each doc pair
    print(f"\n--- 3B: Pair probabilities ---")
    docs = {}
    for i in range(1, 5):
        docs[f"D{i}"] = char_kgrams(load_document(f"D{i}.txt"), 3)

    pairs = list(itertools.combinations(["D1","D2","D3","D4"], 2))
    for d1, d2 in pairs:
        j = jaccard(docs[d1], docs[d2])
        prob = s_curve(j, best_b, best_r)
        print(f"  ({d1},{d2}): J={j:.6f}, f(J)={prob:.6f}, Candidate={'Yes' if prob > 0.5 else 'No'}")


# ===================== Q4: MinHash on MovieLens =====================

def question4():
    print("\n" + "=" * 60)
    print("QUESTION 4: Min-Hashing on MovieLens")
    print("=" * 60)

    data_path = "ml-100k/u.data"
    if not os.path.exists(data_path):
        print(f"  Data not found at '{data_path}'. Download from grouplens.org")
        return

    user_movies = load_movielens(data_path)
    users = sorted(user_movies.keys())
    n = len(users)
    print(f"  Loaded {n} users")

    # exact jaccard using inverted index (much faster than brute force)
    print("  Computing exact Jaccard for all pairs...")
    start = time.time()

    movie_users = defaultdict(set)
    for u in users:
        for m in user_movies[u]:
            movie_users[m].add(u)

    pair_inter = defaultdict(int)
    for movie, uset in movie_users.items():
        ulist = sorted(uset)
        for i in range(len(ulist)):
            for j in range(i+1, len(ulist)):
                pair_inter[(ulist[i], ulist[j])] += 1

    exact_above = set()
    exact_sims = {}
    for (u1, u2), inter in pair_inter.items():
        union = len(user_movies[u1]) + len(user_movies[u2]) - inter
        sim = inter / union if union > 0 else 0.0
        if sim >= 0.5:
            exact_above.add((u1, u2))
            exact_sims[(u1, u2)] = sim

    print(f"  Done in {time.time()-start:.2f}s")
    print(f"  Pairs with Jaccard >= 0.5: {len(exact_above)}")
    for u1, u2 in sorted(exact_above):
        print(f"    ({u1}, {u2}): {exact_sims[(u1,u2)]:.6f}")

    # minhash approximation
    for t in [50, 100, 200]:
        print(f"\n  t = {t} hash functions:")
        fps, fns = [], []
        for run in range(5):
            random.seed(run * 1000 + t)
            hf = gen_hash_funcs(t)

            # build signature matrix with numpy
            sig = np.full((n, t), np.inf)
            for idx, u in enumerate(users):
                for movie in user_movies[u]:
                    for hi, (a, b, m) in enumerate(hf):
                        h = (a * movie + b) % m
                        if h < sig[idx, hi]:
                            sig[idx, hi] = h

            # find pairs with approx jaccard >= 0.5
            approx_above = set()
            for i in range(n):
                matches = np.sum(sig[i] == sig[i+1:], axis=1) / t
                for jo in np.where(matches >= 0.5)[0]:
                    approx_above.add((users[i], users[i+1+jo]))

            fp = len(approx_above - exact_above)
            fn = len(exact_above - approx_above)
            fps.append(fp)
            fns.append(fn)
            print(f"    Run {run+1}: FP={fp}, FN={fn}")

        print(f"  Avg FP={np.mean(fps):.1f}, Avg FN={np.mean(fns):.1f}")


# ===================== Q5: LSH on MovieLens =====================

def question5():
    print("\n" + "=" * 60)
    print("QUESTION 5: LSH on MovieLens")
    print("=" * 60)

    data_path = "ml-100k/u.data"
    if not os.path.exists(data_path):
        print(f"  Data not found at '{data_path}'. Download from grouplens.org")
        return

    user_movies = load_movielens(data_path)
    users = sorted(user_movies.keys())

    # exact jaccard via inverted index
    print("  Computing exact Jaccard...")
    movie_users = defaultdict(set)
    for u in users:
        for m in user_movies[u]:
            movie_users[m].add(u)

    pair_inter = defaultdict(int)
    for movie, uset in movie_users.items():
        ulist = sorted(uset)
        for i in range(len(ulist)):
            for j in range(i+1, len(ulist)):
                pair_inter[(ulist[i], ulist[j])] += 1

    exact_sim = {}
    for (u1, u2), inter in pair_inter.items():
        union = len(user_movies[u1]) + len(user_movies[u2]) - inter
        exact_sim[(u1, u2)] = inter / union if union > 0 else 0.0

    # configs: (t, b, r) -- b = hash funcs per band, r = number of bands
    configs = [
        (50, 5, 10),
        (100, 5, 20),
        (200, 5, 40),
        (200, 10, 20),
    ]

    for tau in [0.6, 0.8]:
        print(f"\n  === Threshold tau = {tau} ===")
        exact_above = {(u1,u2) for (u1,u2), s in exact_sim.items() if s >= tau}
        print(f"  Exact pairs >= {tau}: {len(exact_above)}")

        for t, b, r in configs:
            print(f"\n  t={t}, b={b}, r={r}:")
            fps, fns = [], []

            for run in range(5):
                random.seed(run * 2000 + t + b)
                hf = gen_hash_funcs(t)

                sigs = {}
                for u in users:
                    s = [float('inf')] * t
                    for movie in user_movies[u]:
                        for idx, (a, bc, m) in enumerate(hf):
                            h = (a * movie + bc) % m
                            if h < s[idx]:
                                s[idx] = h
                    sigs[u] = s

                cands = lsh_candidates(sigs, users, b, r)

                approx_above = set()
                for u1, u2 in cands:
                    if approx_jaccard(sigs[u1], sigs[u2]) >= tau:
                        approx_above.add((u1, u2))

                fp = len(approx_above - exact_above)
                fn = len(exact_above - approx_above)
                fps.append(fp)
                fns.append(fn)

            print(f"    Avg FP={np.mean(fps):.1f}, Avg FN={np.mean(fns):.1f}")


# ===================== Main =====================

if __name__ == "__main__":
    question1()
    question2()
    question3()
    question4()
    question5()
    print("\nDone.")
