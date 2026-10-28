import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["font.family"] = "Times New Roman"

def find_processed_volume(t: float, V_data: np.ndarray) -> float:
    closest_idx = np.argmin(np.abs(V_data[:, 0] - t))
    return float(V_data[closest_idx, 1])

def find_feed_flow(t: float, Q_data: np.ndarray) -> float:
    closest_idx = np.argmin(np.abs(Q_data[:, 0] - t))
    return float(Q_data[closest_idx, 1])

def standard_flux_model(t: float, y: np.ndarray, params: dict) -> float:
    TMP = params['TMP']
    mu = params['mu']
    R_0 = params['R_0']
    K_f = params['K_f']
    V_processed = params['V']
    R_f = R_0*(1 - K_f*V_processed(t)/2)**-2

    return TMP / (mu * R_f)  # cm/min

def proportional_resistance_model(t: float, y: np.ndarray, params: dict) -> float:
    TMP = params['TMP']
    mu = params['mu']
    R_0 = params['R_0']
    alpha = params['alpha']
    V_processed = params['V']
    R_f = R_0 + alpha * V_processed(t)

    return TMP / (mu * R_f)  # cm/min

def exponential_resistance_model(t: float, y: np.ndarray, params: dict) -> float:
    TMP = params['TMP']
    mu = params['mu']
    R_0 = params['R_0']
    R_max = params['R_max']
    alpha = params['alpha']
    V_processed = params['V']
    R_f = R_0 + R_max * (1 - np.exp(-alpha * V_processed(t)))

    return TMP / (mu * R_f)  # cm/min

def stagnant_film_flux_model(t: float, y: np.ndarray, params: dict) -> float:
    pass

def uf_model(t: float, y: np.ndarray, params: dict):

    V, c = y

    flux_model = params['flux_model']

    J = flux_model(t, y, params)

    Q_permeate = J * params['A']  # cm^3/min = mL/min

    dVdt = - Q_permeate
    dcdt = - dVdt * c / V

    return np.array([dVdt, dcdt])

def uf_model_2(t: float, y: np.ndarray, params: dict):

    V, c = y

    Q_feed = params['Q_feed'](t)

    flux_model = params['flux_model']

    J = flux_model(t, y, params)

    Q_permeate = J * params['A']  # cm^3/min = mL/min

    Q_ret = Q_feed - Q_permeate

    c_ret = Q_feed * c / Q_ret

    dVdt = Q_ret - Q_permeate
    dcdt = (Q_ret * c_ret - Q_feed * c - c*dVdt) / V

    return np.array([dVdt, dcdt])

if __name__ == "__main__":

    t_final = 3*60  # 3 hours in minutes
    t_data = np.arange(0, t_final, 1)  # every minute
    flow_rate = 8.0  # mL/min
    V_data = np.column_stack((t_data, flow_rate * t_data))

    params = {
        'TMP': 1.5,  # bar
        'mu': 1.753e-10,  # bar·min, water at 18 degrees Celsius
        'R_0': 1.8491e10,  # 1/cm, from fit to R0_experiment.csv
        'K_f': 3.88,
        'V': lambda t: find_processed_volume(t, V_data),
        'A': 50,  # cm^2
        'flux_model': standard_flux_model,
        'Q_feed': lambda t: flow_rate
    }

    c_0 = 1.2e12  # Capsids per mL
    
    t_span = [0, t_final]
    y_0 = [1.0e3, c_0]  # Initial volume in mL and concentration in capsids/mL

    dydt = lambda t, y: uf_model(t, y, params)

    sol = solve_ivp(dydt,
                    t_span,
                    y_0,
                    method='BDF' 
                    )

    t = sol.t
    V = sol.y[0]
    c = sol.y[1]

    flux_over_time = np.array([params['flux_model'](ti, [Vi, ci], params) for ti, Vi, ci in zip(t, V, c)])
    permeate_flow_over_time = flux_over_time * params['A']

    fig, ax = plt.subplots(nrows=4, sharex=True, figsize=(10, 12))
    ax[0].plot(t, V, label='Volume (V)')
    ax[1].plot(t, c, label='Concentration (c)')
    ax[0].set_ylabel('Volume')
    ax[1].set_ylabel('Concentration')
    ax[0].legend()
    ax[1].legend()

    ax[2].plot(t, permeate_flow_over_time, label='Permeate Flow Rate')
    ax[2].set_ylabel('Permeate Flow Rate [mL/min]')
    ax[2].legend()

    ax[3].plot(t, flux_over_time, label='Flux [cm/min]')
    ax[3].set_ylabel('Flux [cm/min]')
    ax[3].set_xlabel('Time [min]')
    ax[3].legend()

    fig.tight_layout()

    plt.show()