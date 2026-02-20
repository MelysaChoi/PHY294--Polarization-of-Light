import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Read data from file
data = np.loadtxt('')
x_data = data[:, 0]
y_data = data[:, 1]

# Error bars4
x_err = 0.005
y_err = 0.02

# Define cosine squared function: y = A * cos²(B * x + C) + D
def cosine_squared_func(x, A, B, C, D):
    return A * np.cos(B * x + C)**2 + D

# Initial guess for parameters
# For cos² function, expect similar amplitude but different offset
initial_guess = [1.7, 1.0, 0.0, 0.0]

# Perform curve fitting
popt, pcov = curve_fit(
    cosine_squared_func,
    x_data,
    y_data,
    p0=initial_guess,
    sigma=np.full_like(y_data, y_err),
    absolute_sigma=True
)

# Extract parameters and uncertainties
A, B, C, D = popt
A_err, B_err, C_err, D_err = np.sqrt(np.diag(pcov))

# Generate fitted curve
x_fit = np.linspace(min(x_data), max(x_data), 1000)
y_fit = cosine_squared_func(x_fit, *popt)

# Calculate residuals
y_pred = cosine_squared_func(x_data, *popt)
residuals = y_data - y_pred

# Calculate R-squared
ss_res = np.sum(residuals**2)
ss_tot = np.sum((y_data - np.mean(y_data))**2)
r_squared = 1 - (ss_res / ss_tot)

# Calculate reduced chi-squared
n = len(x_data)
p = 4
dof = n - p
chi_squared = np.sum((residuals / y_err)**2)
reduced_chi_squared = chi_squared / dof

# Print results
print("=" * 70)
print("COSINE SQUARED FIT RESULTS")
print("=" * 70)
print("\nFit function: y = A * cos²(B * x + C) + D")
print("\nParameters with uncertainties:")
print(f"  A = {A:.5f} ± {A_err:.5f}")
print(f"  B = {B:.5f} ± {B_err:.5f}")
print(f"  C = {C:.5f} ± {C_err:.5f}")
print(f"  D = {D:.5f} ± {D_err:.5f}")
print("\nStatistical measures:")
print(f"  R² = {r_squared:.6f}")
print(f"  Reduced χ² = {reduced_chi_squared:.6f}")
print(f"  Degrees of freedom = {dof}")
print("=" * 70)

# Create figure with subplots
fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(10, 8),
    gridspec_kw={'height_ratios': [3, 1]},
    sharex=True
)

# Plot data with error bars and fit
ax1.errorbar(
    x_data, y_data,
    xerr=x_err, yerr=y_err,
    fmt='o', markersize=4,
    capsize=3, capthick=1, elinewidth=1,
    label='Data',
    color='blue',
    alpha=0.6
)
ax1.plot(x_fit, y_fit, 'r-', linewidth=2, label='Fit')
ax1.set_ylabel('Light Intensity (Volts)', fontsize=12)
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)

# Title
ax1.set_title(r'$\theta$ vs Light Intensity', fontsize=14, pad=10)

# ---- Equation textbox (FIXED POSITION) ----
textstr = (
    f'y = ({A:.4f}±{A_err:.4f})·cos²[({B:.4f}±{B_err:.4f})·x\n'
    f'     + ({C:.4f}±{C_err:.4f})]\n'
    f'     + ({D:.4f}±{D_err:.4f})'
)

props = dict(boxstyle='round', facecolor='white', alpha=0.85)
fig.text(
    0.73, 0.93,
    textstr,  # right-side whitespace near title
    fontsize=8,
    verticalalignment='top',
    horizontalalignment='left',
    bbox=props
)

# Plot residuals
ax2.errorbar(
    x_data, residuals,
    yerr=y_err,
    fmt='o', markersize=4,
    capsize=3, capthick=1, elinewidth=1,
    color='green',
    alpha=0.6
)
ax2.axhline(0, color='r', linestyle='--', linewidth=1)
ax2.set_xlabel(r'$\theta$ (radians)', fontsize=12)
ax2.set_ylabel('Residuals', fontsize=12)
ax2.grid(True, alpha=0.3)

# Leave space on the right for textbox
plt.tight_layout(rect=[0, 0, 0.72, 1])
plt.savefig('cosine_squared_fit_plot.png', dpi=300, bbox_inches='tight')
print("\nPlot saved as 'cosine_squared_fit_plot.png'")
plt.show()