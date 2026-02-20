import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# -------------------------------
# General polynomial definition
# -------------------------------
def polynomial(x, *coeffs):
    return sum(c * x**i for i, c in enumerate(coeffs))


def plot_polynomial_fit_with_uncertainty(
    filename,
    degree=2,
    xerr=0.02,
    yerr=0.02
):
    # -------------------------------
    # Load data
    # -------------------------------
    data = np.loadtxt(filename)
    x = data[:, 0]
    y = data[:, 1]

    # -------------------------------
    # Polynomial fit with uncertainty
    # -------------------------------
    p0 = np.zeros(degree + 1)
    popt, pcov = curve_fit(
        polynomial,
        x,
        y,
        p0=p0,
        sigma=yerr * np.ones_like(y),
        absolute_sigma=True
    )

    perr = np.sqrt(np.diag(pcov))  # coefficient uncertainties

    # -------------------------------
    # Smooth curve for plotting
    # -------------------------------
    x_fit = np.linspace(np.min(x), np.max(x), 600)
    y_fit = polynomial(x_fit, *popt)

    # -------------------------------
    # Calculate residuals and reduced chi-squared
    # -------------------------------
    y_model = polynomial(x, *popt)
    residuals = y - y_model
    chi2 = np.sum((residuals / yerr)**2)
    dof = len(y) - len(popt)  # degrees of freedom
    reduced_chi2 = chi2 / dof

    print(f"Reduced chi-squared: {reduced_chi2:.4f}")

    # -------------------------------
    # Plot residuals
    # -------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1]})

    # Main fit plot
    ax1.errorbar(
        x, y,
        xerr=xerr,
        yerr=yerr,
        fmt='.',
        capsize=2,
        elinewidth=1,
        label='Data'
    )
    ax1.plot(x_fit, y_fit, label='Best Fit')
    ax1.set_ylabel('Light Intensity (Volts)')
    ax1.set_title(r'Vertical Polarizer: $\theta$ vs Light Intensity')
    ax1.grid(True)
    ax1.legend()

    # Residuals plot
    ax2.errorbar(x, residuals, yerr=yerr, fmt='.', capsize=2, elinewidth=1)
    ax2.axhline(0, color='red', linestyle='--')
    ax2.set_xlabel(r'degrees')
    ax2.set_ylabel('Residuals')
    ax2.grid(True)

    # -------------------------------
    # Residuals
    # -------------------------------
    residuals = y - polynomial(x, *popt)

    # Reduced chi-squared
    reduced_chi2 = np.sum((residuals / yerr)**2) / (len(y) - len(popt))

    # R-squared
    y_mean = np.mean(y)
    ss_tot = np.sum((y - y_mean)**2)
    ss_res = np.sum(residuals**2)
    r_squared = 1 - (ss_res / ss_tot)

    # Print
    print(f"Reduced chi-squared: {reduced_chi2:.3f}")
    print(f"R-squared: {r_squared:.4f}")


    # -------------------------------
    # Build LaTeX equation string
    # -------------------------------
    terms = []
    for i, (c, e) in enumerate(zip(popt, perr)):
        if abs(c) < 1e-12:
            continue

        if i == 0:
            term = rf"{c:.3f} \pm {e:.3f}"
        else:
            sign = "+" if c >= 0 else "-"
            term = rf"{sign} {abs(c):.3f} \pm {e:.3f} x"
            if i > 1:
                term += rf"^{i}"

        terms.append(term)

    eqn_str = r"$y = " + " ".join(terms) + r"$"

    # # -------------------------------
    # # Place equation next to title
    # # -------------------------------
    # fig.text(
    #     0.98, 0.98,
    #     eqn_str,
    #     ha='right',
    #     va='top',
    #     fontsize=7,
    #     bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9)
    # )

    plt.tight_layout()
    plt.show()

    # -------------------------------
    # Print coefficients clearly
    # -------------------------------
    print("Best-fit coefficients (with uncertainties):")
    for i, (c, e) in enumerate(zip(popt, perr)):
        print(f"x^{i}: {c:.6f} ± {e:.6f}")

    # -------------------------------
    # Print residuals
    # -------------------------------
    print("\nResiduals (y - y_fit):")
    for xi, ri in zip(x, residuals):
        print(f"x={xi:.4f}, residual={ri:.6f}")


# -------------------------------
# Example usage
# -------------------------------
plot_polynomial_fit_with_uncertainty(
    "",
    degree=3,
    xerr=0.005,
    yerr=0.02,
)
