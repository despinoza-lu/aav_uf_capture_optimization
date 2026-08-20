import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def find_processed_volume(t):
    return 1.0  # Placeholder for processed volume function

def standard_flux_model(t, y, params):
    TMP = params['TMP']
    mu = params['mu']
    R_0 = params['R_0']
    K_f = params['K_f']
    V_processed = params['V']
    R_f = R_0*(1 - K_f*V_processed(t)/2)**-2
    
    J = TMP/mu/R_f

def stagnant_film_flux_model(t, y, params):
    pass

def uf_model(t, y, params):

    V, c = y

    flux_model = params['flux_model']

    J = flux_model(t, y, params)

    Q_permeate = J*params['A']

    dVdt = - Q_permeate
    dcdt = - dVdt * c / V

    return np.array([dVdt, dcdt])

if __name__ == "__main__":

    params = {
        'TMP': 1.5e5,  # Pa
        'mu': 0.0010518,  # Water at 18 degrees Celsius
        'R_0': 1.0,
        'K_f': 1.0,
        'V': find_processed_volume,
        'A': 50e-4,  # m^2 (SartoSlice 50)
        'flux_model': standard_flux_model
    }

    t_span = [0, 5]
    y_0 = [1.0, 1.0]

    dydt = lambda t, y: uf_model(t, y, params)

    sol = solve_ivp(dydt,
                    t_span,
                    y_0,
                    method='BDF'
                    )

    t = sol.t
    V = sol.y[0]
    c = sol.y[1]

    plt.plot(t, V, label='Volume (V)')
    plt.plot(t, c, label='Concentration (c)')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.show()