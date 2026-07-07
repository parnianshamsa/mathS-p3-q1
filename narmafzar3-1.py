import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from sympy import *

# data points
x_data = [1, 2, 3, 4, 5, 6]
y_data = [1, 3, 5, 8, 5, 2]

x = symbols('x')

# lagrange part
def lagrange_calc(xpts, ypts):
    n = len(xpts)
    result = S(0)
    for i in range(n):
        term = S(1)
        for j in range(n):
            if j != i:
                term = term * (x - xpts[j]) / (xpts[i] - xpts[j])
        result = result + ypts[i] * term
    return expand(result)

poly_lag = lagrange_calc(x_data, y_data)


print("Lagrange Interpolation")
print("\nP(x) = ")
print(poly_lag)

poly_simple = simplify(poly_lag)
print("\nSimplified:")
print(poly_simple)

p = Poly(poly_lag, x)
print("\nCoefficients:")
coefs = p.all_coeffs()
deg = p.degree()
for idx in range(len(coefs)):
    pw = deg - idx
    print(f"x^{pw}: {float(coefs[idx]):.6f}")

# spline part
print("Cubic Spline Interpolation")

x_arr = np.array(x_data)
y_arr = np.array(y_data)

spline = CubicSpline(x_arr, y_arr, bc_type='not-a-knot')

print(f"\nNumber of segments: {len(x_data)-1}\n")

num_seg = len(x_data) - 1
for i in range(num_seg):
    coef_a = spline.c[0, i]
    coef_b = spline.c[1, i]
    coef_c = spline.c[2, i]
    coef_d = spline.c[3, i]
    print(f"Segment [{x_data[i]}, {x_data[i+1]}]:  a={coef_a:.4f}, b={coef_b:.4f}, c={coef_c:.4f}, d={coef_d:.4f}")

print("\nPiecewise formulas:")
for i in range(num_seg):
    xi_val = x_data[i]
    a_val = spline.c[0, i]
    b_val = spline.c[1, i]
    c_val = spline.c[2, i]
    d_val = spline.c[3, i]
    print(f"\nS{i+1}(x) on [{x_data[i]}, {x_data[i+1]}]:")
    print(f"  = {a_val:.4f}*(x-{xi_val})^3 + {b_val:.4f}*(x-{xi_val})^2 + {c_val:.4f}*(x-{xi_val}) + {d_val:.4f}")

# plot
x_vals = np.linspace(1, 6, 500)

f_lag = lambdify(x, poly_lag, 'numpy')
y_lag_vals = f_lag(x_vals)
y_spline_vals = spline(x_vals)

plt.figure(figsize=(10, 6))
plt.scatter(x_data, y_data, color='red', s=80, label='Data Points', zorder=5)
plt.plot(x_vals, y_lag_vals, 'b-', linewidth=2, label='Lagrange')
plt.plot(x_vals, y_spline_vals, 'g--', linewidth=2, label='Cubic Spline')

plt.xlabel('x')
plt.ylabel('y')
plt.title('Interpolation Comparison')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('interpolation.png', dpi=150)
plt.show()

print("\nPlot saved.")
