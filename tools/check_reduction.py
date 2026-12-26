#!/usr/bin/env python3
"""Certificate of the argument reduction of sin, cos and tan.

For every precision N and every exponent E in [0, 63], no number x of N limbs in
[2^(E-1), 2^E) is closer than 2^(E - 32 N - 114) to a multiple of pi / 2. For the angles
of atan2, up to 135 limbs and E <= 2, the margin is 2^(E - 32 N - 40). These are
the hypotheses of lemmas 6 and 7 of docs/guide/proof.md. Integer arithmetic only.

x = M 2^(E - P) with P = 32 N and M < 2^P, so x 2/pi = M a with
a = 2^(E - P) 2/pi. By the best approximation property of continued fractions,
min over 0 < M < 2^P of dist(M a, integers) is reached at the last denominator of
a convergent of a that is below 2^P.

SPDX-License-Identifier: MIT
"""
import sys

MAX_LIMBS = 133
# atan2 takes the sine and cosine of numbers of N + 2 limbs below 4.
MAX_ANGLE_LIMBS = MAX_LIMBS + 2
BITS = 64 * MAX_ANGLE_LIMBS + 600


def arctan_inverse(n, bits):
    """atan(1 / n) 2^bits, within a few thousand units."""
    term = (1 << bits) // n
    total, k = term, 1
    while term:
        term //= n * n
        total += (-term if k & 1 else term) // (2 * k + 1)
        k += 1
    return total


def two_over_pi(bits):
    guard = 64
    pi = 16 * arctan_inverse(5, bits + guard) - 4 * arctan_inverse(239, bits + guard)
    return (1 << (2 * bits + guard + 1)) // pi


def closest(numerator, modulus, limit):
    """min over 0 < M < limit of the distance of M numerator to multiples of modulus."""
    previous, current = 0, 1  # denominators of the convergents
    a, b = modulus, numerator % modulus
    while b:
        q = a // b
        following = q * current + previous
        if following >= limit:
            break
        previous, current = current, following
        a, b = b, a - q * b
    r = current * numerator % modulus
    return min(r, modulus - r)


def main():
    inverse = two_over_pi(BITS)
    modulus = 1 << BITS
    for max_limbs, exponents, slack in ((MAX_LIMBS, 64, 114), (MAX_ANGLE_LIMBS, 3, 40)):
        certify(inverse, modulus, max_limbs, exponents, slack)


def certify(inverse, modulus, max_limbs, exponents, slack):
    worst = None
    for limbs in range(1, max_limbs + 1):
        p = 32 * limbs
        for e in range(exponents):
            # a modulo 1, in units of 2^-BITS, within 2^e + 1 units.
            numerator = ((inverse << e) >> p) % modulus
            # The error on a moves M a by less than 2^p (2^e + 1) units.
            low = closest(numerator, modulus, 1 << p) - (1 << (p + e + 1))
            # |x - k pi/2| = pi/2 dist >= dist: enough to bound dist itself.
            # log2 of the margin over 2^(e - p - slack).
            margin = low.bit_length() - 1 - (BITS + e - p - slack) if low > 0 else -1
            if margin < 0:
                sys.exit(f"FAILED: {limbs} limbs, exponent {e}")
            if worst is None or margin < worst[0]:
                worst = (margin, limbs, e)
    print(f"certified 2^(e - 32 N - {slack}) up to {max_limbs} limbs; smallest slack 2^{worst[0]} "
          f"({worst[1]} limbs, exponent {worst[2]})")


if __name__ == "__main__":
    main()
