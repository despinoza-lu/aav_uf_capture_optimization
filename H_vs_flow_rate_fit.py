import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, least_squares

flowrate = np.array([0.9, 1.2, 1.5], dtype=float)  # interstitial flowrate?
H_opt = np.array([4.78197856e3, 1.51787584e3, 1.02669416e3])  # from cal


def exponential_model(x, amplitude, decay_rate):
	return amplitude * np.exp(decay_rate * x)


def power_law_model(x, amplitude, exponent):
	return amplitude * x**exponent


def offset_exponential_model(x, asymptote, amplitude, decay_rate):
	return asymptote + amplitude * np.exp(-decay_rate * x)


def offset_power_law_model(x, asymptote, amplitude, exponent):
	return asymptote + amplitude * x**(-exponent)


def inverse_flow_model(x, asymptote, scale):
	return asymptote + scale / x


def r_squared(observed, predicted):
	return 1 - np.sum((observed - predicted) ** 2) / np.sum(
		(observed - np.mean(observed)) ** 2
	)


log_slope, log_intercept = np.polyfit(flowrate, np.log(H_opt), 1)
exp_params, _ = curve_fit(
	exponential_model,
	flowrate,
	H_opt,
	p0=(np.exp(log_intercept), log_slope),
	bounds=([0, -np.inf], [np.inf, 0]),
	maxfev=10000,
)

power_slope, power_intercept = np.polyfit(np.log(flowrate), np.log(H_opt), 1)
power_params, _ = curve_fit(
	power_law_model,
	flowrate,
	H_opt,
	p0=(np.exp(power_intercept), power_slope),
	bounds=([0, -np.inf], [np.inf, 0]),
	maxfev=10000,
)

offset_exp_params = least_squares(
	lambda params: offset_exponential_model(flowrate, *params) - H_opt,
	x0=(900, 1e6, 6),
	bounds=([0, 0, 0], [np.inf, np.inf, np.inf]),
	x_scale="jac",
	max_nfev=20000,
).x

offset_power_params = least_squares(
	lambda params: offset_power_law_model(flowrate, *params) - H_opt,
	x0=(900, 2000, 7),
	bounds=([0, 0, 0], [np.inf, np.inf, np.inf]),
	x_scale="jac",
	max_nfev=20000,
).x

inverse_params, _ = curve_fit(
	inverse_flow_model,
	flowrate,
	H_opt,
	p0=(H_opt[-1] / 2, H_opt[0] * flowrate[0] / 2),
	bounds=([0, 0], [np.inf, np.inf]),
	maxfev=10000,
)

models = [
	(r"Linear: $H=mx+b$", lambda x: np.polyval(np.polyfit(flowrate, H_opt, 1), x)),
	(
		r"Quadratic (interpolates): $H=ax^2+bx+c$",
		lambda x: np.polyval(np.polyfit(flowrate, H_opt, 2), x),
	),
	(r"Exponential: $H=Ae^{kx}$", lambda x: exponential_model(x, *exp_params)),
	(r"Power law: $H=Ax^b$", lambda x: power_law_model(x, *power_params)),
	(
		r"Offset exponential: $H=c+Ae^{-kx}$",
		lambda x: offset_exponential_model(x, *offset_exp_params),
	),
	(
		r"Offset power law: $H=c+Ax^{-b}$",
		lambda x: offset_power_law_model(x, *offset_power_params),
	),
	(r"Inverse flow: $H=c+A/x$", lambda x: inverse_flow_model(x, *inverse_params)),
]

x_plot = np.linspace(flowrate.min(), flowrate.max(), 300)
plt.figure(figsize=(9, 6))
plt.scatter(flowrate, H_opt, color="black", s=55, zorder=3, label="Data")

for name, predict in models:
	predicted = predict(flowrate)
	score = r_squared(H_opt, predicted)
	plt.plot(x_plot, predict(x_plot), linewidth=2, label=f"{name} (R² = {score:.4f})")
	rmse = np.sqrt(np.mean((H_opt - predicted) ** 2))
	print(f"{name}: R² = {score:.6f}, RMSE = {rmse:.3f}")

plt.xlabel("Flowrate")
plt.ylabel("H_opt")
plt.title("H_opt versus flowrate: regression model comparison")
plt.grid(True, alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig("H_vs_flow_rate_fits.png", dpi=200)
plt.show()

