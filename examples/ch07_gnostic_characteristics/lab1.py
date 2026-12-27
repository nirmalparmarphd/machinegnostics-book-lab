import numpy as np

# Ten readings of a quantity whose true value is 50.
# The reading 80.0 is an outlier.
Z0 = 50.0
Z = np.array([49.2, 50.8, 50.1, 49.6, 51.0,
              50.4, 48.9, 50.6, 80.0, 49.9])
S = 1.0

# Step 1: the multiplicative error R and the quantity q
R = Z / Z0
q = R ** (2 / S)
q_inv = 1 / q

# Step 2: the characteristics, written in q
f_i = 2 / (q + q_inv)                 # estimating fidelity (the weight)
h_i = (q - q_inv) / (q + q_inv)       # estimating relevance
f_j = (q + q_inv) / 2                 # quantifying infidelity
h_j = (q - q_inv) / 2                 # quantifying irrelevance
E_i = 1 - f_i                         # estimating entropy
E_j = f_j - 1                         # quantifying entropy
RE = f_j - f_i                        # residual entropy

# Step 3: the two gnostic probabilities
# real probability, from the estimating relevance
p_i = (1 - h_i) / 2
# complex probability, from the quantifying irrelevance
p_j = (1 - 1j * h_j) / 2

# Step 4: the information and the anti-information
# information (real)
I_j = -p_i * np.log(p_i) - (1 - p_i) * np.log(1 - p_i)
I_i_complex = -p_j * np.log(p_j) - (1 - p_j) * np.log(1 - p_j)
# anti-information (its imaginary part is zero)
I_i = I_i_complex.real

# Step 5: check the identities
print("f_i^2 + h_i^2 = 1:                 ",
      np.allclose(f_i**2 + h_i**2, 1))
print("f_j^2 - h_j^2 = 1:                 ",
      np.allclose(f_j**2 - h_j**2, 1))
print("f_i = 1/f_j and h_i = h_j/f_j:     ",
      np.allclose(f_i, 1 / f_j) and np.allclose(h_i, h_j / f_j))
print("RE = E_j + E_i:                    ", np.allclose(RE, E_j + E_i))
print("p_i = 1 / (1 + q^2):               ",
      np.allclose(p_i, 1 / (1 + q**2)))
print("Re p_j = 1/2:                      ", np.allclose(p_j.real, 0.5))
print("I_j = ln2 - h_i ln q + ln f_j:     ",
      np.allclose(I_j, np.log(2) - h_i * np.log(q) + np.log(f_j)))
print("Imaginary part of I_i is 0:        ",
      np.allclose(I_i_complex.imag, 0))
print("I_i = ln2 + h_j atan h_j - ln f_j: ",
      np.allclose(I_i, np.log(2) + h_j * np.arctan(h_j) - np.log(f_j)))
print()

# Step 6: the table for the ten readings
print(" #      Z      R    f_i    h_i    f_j    h_j     RE"
      "    p_i    I_j    I_i")
for k in range(len(Z)):
    print(f"{k+1:2d} {Z[k]:6.1f} {R[k]:6.3f} {f_i[k]:6.3f} "
          f"{h_i[k]:6.3f} {f_j[k]:6.3f} {h_j[k]:6.3f} {RE[k]:6.3f} "
          f"{p_i[k]:6.3f} {I_j[k]:6.3f} {I_i[k]:6.3f}")
print()
print("complex probability p_j of reading 9:", np.round(p_j[8], 4))
print()

# Step 7: the outlier at two scale parameters
for S_test in [1.0, 0.2]:
    q_s = (Z / Z0) ** (2 / S_test)
    f_s = 2 / (q_s + 1 / q_s)
    print(f"S = {S_test}: weight of 80.0 = {f_s[8]:.4f},"
          f" weight of 49.2 = {f_s[0]:.4f}")
