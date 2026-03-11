#!/usr/bin/env python3
"""poly_multiply - Polynomial multiplication via FFT (Number Theoretic Transform).

Usage: python poly_multiply.py [--demo]
"""
import sys

# NTT-friendly prime: p = 998244353 = 119 * 2^23 + 1, primitive root = 3
MOD = 998244353
PROOT = 3

def pow_mod(base, exp, mod):
    result = 1; base %= mod
    while exp > 0:
        if exp & 1: result = result * base % mod
        base = base * base % mod
        exp >>= 1
    return result

def ntt(a, invert=False):
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit: j ^= bit; bit >>= 1
        j ^= bit
        if i < j: a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        w = pow_mod(PROOT, (MOD-1)//length, MOD)
        if invert: w = pow_mod(w, MOD-2, MOD)
        for i in range(0, n, length):
            wn = 1
            for k in range(length//2):
                u = a[i+k]; v = a[i+k+length//2] * wn % MOD
                a[i+k] = (u+v) % MOD
                a[i+k+length//2] = (u-v) % MOD
                wn = wn * w % MOD
        length <<= 1
    if invert:
        n_inv = pow_mod(n, MOD-2, MOD)
        for i in range(n): a[i] = a[i] * n_inv % MOD

def poly_mul_ntt(a, b):
    result_len = len(a) + len(b) - 1
    n = 1
    while n < result_len: n <<= 1
    fa = a + [0]*(n-len(a))
    fb = b + [0]*(n-len(b))
    ntt(fa); ntt(fb)
    for i in range(n): fa[i] = fa[i] * fb[i] % MOD
    ntt(fa, invert=True)
    return fa[:result_len]

def poly_mul_naive(a, b):
    result = [0] * (len(a)+len(b)-1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            result[i+j] = (result[i+j] + ai*bj) % MOD
    return result

def poly_str(coeffs):
    terms = []
    for i, c in enumerate(coeffs):
        if c == 0: continue
        if i == 0: terms.append(str(c))
        elif i == 1: terms.append(f"{c}x")
        else: terms.append(f"{c}x^{i}")
    return " + ".join(terms) if terms else "0"

def main():
    print("=== Polynomial Multiplication (NTT) ===\n")
    # (1 + 2x + 3x²) * (4 + 5x)
    a = [1, 2, 3]
    b = [4, 5]
    print(f"A = {poly_str(a)}")
    print(f"B = {poly_str(b)}")
    result_ntt = poly_mul_ntt(a, b)
    result_naive = poly_mul_naive(a, b)
    print(f"A*B (NTT):   {poly_str(result_ntt)}")
    print(f"A*B (naive): {poly_str(result_naive)}")
    print(f"Match: {'✓' if result_ntt == result_naive else '✗'}")
    # Expected: 4 + 13x + 22x² + 15x³
    # 1*4=4, 1*5+2*4=13, 2*5+3*4=22, 3*5=15

    # Large polynomial
    print(f"\nLarge poly multiplication:")
    import random
    n = 100000
    a = [random.randint(0, MOD-1) for _ in range(n)]
    b = [random.randint(0, MOD-1) for _ in range(n)]
    import time
    t0 = time.monotonic()
    result = poly_mul_ntt(a, b)
    dt = time.monotonic() - t0
    print(f"  Degree {n-1} × {n-1} → degree {len(result)-1}")
    print(f"  NTT time: {dt:.3f}s")
    # Spot check
    check_idx = n // 2
    expected = sum(a[i]*b[check_idx-i] % MOD for i in range(check_idx+1)) % MOD
    print(f"  Spot check coeff[{check_idx}]: {result[check_idx]} == {expected} {'✓' if result[check_idx]==expected else '✗'}")

if __name__ == "__main__":
    main()
