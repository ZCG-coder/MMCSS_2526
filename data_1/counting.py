import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

files = [
    "aerial_photog",
    "logistics",
    "search_rescue",
    "survey",
    "tourism",
    "transport",
]


def logistic_model(t, L, k, t0):
    return L / (1 + np.exp(-k * (t - t0)))


def get_jacobian(t, L, k, t0):
    """
    Returns the Jacobian matrix [df/dL, df/dk, df/dt0]
    based on your partial derivative formulas.
    """
    exp_term = np.exp(-k * (t - t0))
    denominator = (1 + exp_term) ** 2

    # Partial derivative wrt L
    df_dL = 1 / (1 + exp_term)

    # Partial derivative wrt k
    df_dk = (L * (t - t0) * exp_term) / denominator

    # Partial derivative wrt t0
    df_dt0 = (-L * k * exp_term) / denominator

    # Return as a matrix where each row is a time point
    return np.vstack([df_dL, df_dk, df_dt0]).T


err_dict = {"file": [], "R^2": []}

for file in files:
    with open(f"data_1/{file}.csv") as f:
        df = pd.read_csv(f)
        df = df.sort_values("Publication Year", ascending=False).reset_index()
        counts = df["Publication Year"].value_counts().copy()
        counts = counts.reset_index()

        counts = counts.sort_values("Publication Year")
        counts["count"] = counts["count"].cumsum()

        years = counts["Publication Year"]
        cum_counts = counts["count"]

        plt.figure()
        plt.plot(years, cum_counts, marker="+", label="Cumulative count")

        # Fitting
        t_norm = years - years.min()
        popt, pcov = curve_fit(
            logistic_model,
            t_norm,
            cum_counts,
            p0=[max(cum_counts) * 2, 0.5, 5],
            maxfev=5000,
        )
        future_t = np.arange(0, 40, 2)
        predictions = logistic_model(future_t, *popt)
        L, k, t0 = popt

        t_takeoff = t0 + np.log(2 - np.sqrt(3)) / k
        N_takeoff = logistic_model(t_takeoff, *popt)

        t_maturity = t0 + np.log(2 + np.sqrt(3)) / k
        N_maturity = logistic_model(t_maturity, *popt)

        plt.plot(future_t + years.min(), predictions, label="Fitted S-Curve")
        plt.scatter(
            t_takeoff + years.min(),
            N_takeoff,
            marker="o",
            color="red",
        )
        plt.scatter(
            t_maturity + years.min(),
            N_maturity,
            marker="o",
            color="red",
        )
        plt.text(
            t_takeoff + years.min() + 2,
            N_takeoff * 1.1,
            f"Takeoff $t={t_takeoff + years.min():.3f}$, $N={N_takeoff:.0f}$",
        )
        plt.text(
            t_maturity + years.min() + 2,
            N_maturity * 1.1,
            f"Maturity $t={t_maturity + years.min():.3f}$, $N={N_maturity:.0f}$",
        )

        plt.text(years.max() + 30, 2, f"$k = {k:.3f}$\n$L={L:.3f}$\n$t_0={t0:.3f}$")

        # Plot CIs
        J = get_jacobian(future_t, *popt)
        sig_sq_at_t = np.array([np.dot(Ji, np.dot(pcov, Ji.T)) for Ji in J])
        se_at_t = np.sqrt(sig_sq_at_t)  # Standard Error at each time point

        dof = len(years) - len(popt)
        t_crit = stats.t.ppf(0.975, dof)
        lower_bound = predictions - (t_crit * se_at_t)
        upper_bound = predictions + (t_crit * se_at_t)
        plt.fill_between(
            future_t + years.min(),
            lower_bound,
            upper_bound,
            alpha=0.2,
            label="95% Confidence Interval",
            color="tab:orange",
        )

        plt.title(f"Publications about low altitude {file} by year")
        plt.xlabel("Year")
        plt.ylabel("Number of publications")
        plt.legend()
        plt.tight_layout()
        plt.grid()

        plt.savefig(f"data_1/export/{file}.svg")

        # Plot residuals
        plt.figure()
        y_pred = logistic_model(t_norm, *popt)  # Use your specific model here
        residuals = cum_counts - y_pred

        plt.title(f"Residuals $R$ of publications about low altitude {file} by year")
        plt.xlabel("Year")
        plt.ylabel("Residual $R$")
        plt.tight_layout()
        plt.grid()

        plt.scatter(years, residuals)
        plt.savefig(f"data_1/export/{file}-R.svg")

        r2 = r2_score(cum_counts, y_pred)
        err_dict["file"].append(file)
        err_dict["R^2"].append(r2)

err_df = pd.DataFrame(err_dict)
err_df = err_df.round(3)
err_df.to_clipboard()
