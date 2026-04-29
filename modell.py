import numpy as np
import scipy.integrate as scpi
import scipy.optimize as opt
import sympy as sm
import sympy.physics.mechanics as me
import matplotlib.pyplot as plt

save_results = 1

# Modell basiert auf  (https://journals.aps.org/pre/abstract/10.1103/PhysRevE.107.044203 ;    https://doi.org/10.1103/PhysRevE.107.044203)

class sys:
    F_abs_max = 50
    g = 9.81
    k_psi = np.radians(100) / np.atan(1/2)

    M0=5
    L=1.81
    l1=0.792
    l2=0.393
    l3=0.395
    m1=31.3
    m2=12.3
    m3=6.4
    M=m1+m2+m3
    a=(m2/2+m3)*l2/M
    b=(m1+m2/2)*l2/M
    N=(M0/2+M)*L
    k=0.4
    kprime=7/3
    I=(M0/3+M)*L*L
    Iprime=(m1*l1*l1 + m2*l2*l2 + m3*l3*l3)/3 + (m1*m3-m2*m2/4)*l2*l2/M
    omega_n = np.float64(2.3664137112403987)
    phi_0 = np.float64(0.6108652381980153)
    
    # phi_pp_abs_max = F_abs_max * l1/2 / m1 / (7/12) / l1**2
    # phi_pp_abs_max = omega_n**2 * phi_0
    phi_pp_abs_max = 20
    psi_pp_abs_max = phi_pp_abs_max

    # Wofür brauch ich die?
    theta = -np.radians(15)
    phi0 = np.radians(35)
    psi0 = np.radians(45)
    phimean = np.radians(10)
    psimean = np.radians(10)


def my_pprint(name, val):
    if name != 0:
        print(name.name, end='')
        print(" =")  
        print("")
    sm.pprint(val)
    print('--------------------')


sys_var = sys()


M0, g, L, l1, l2, l3, m1, m2, m3, M, a, b, N, k, kprime, I, Iprime, x_1, x_2, x_2_p, x_3, x_4, x_4_p, x_5, x_6, x_6_p, eval_u_phi, eval_u_psi, k_psi = sm.symbols('M0 g L l1 l2 l3 m1 m2 m3 M a b N k kprime I Iprime x_1 x_2 x_2_p x_3 x_4 x_4_p x_5 x_6 x_6_p eval_u_phi eval_u_psi k_psi')
t = sm.symbols('t')
theta = sm.Function('theta')(t)
phi = sm.Function('phi')(t)
# psi = k_psi * phi
psi = sm.Function('psi')(t)
u_phi = sm.Function('u_phi')(t)
u_psi = sm.Function('u_psi')(t)

# Derivatives
theta_d = theta.diff(t)
theta_dd = theta.diff(t, 2)
phi_d = phi.diff(t)
phi_dd = phi.diff(t, 2)
psi_d = psi.diff(t)
psi_dd = psi.diff(t, 2)

# Define the Left Hand Side (LHS)
lhs = (I + Iprime) * theta_dd + \
      (m1 * l1 * (-L * sm.cos(phi) + a * sm.sin(phi)) + \
       m3 * l3 * (L * sm.cos(psi) + b * sm.sin(psi))) * theta_dd

# Define the Right Hand Side (RHS)
rhs = -N * L * g * sm.sin(theta) + \
      (m1/2) * l1 * g * sm.sin(theta + phi) - \
      (m3/2) * l3 * g * sm.sin(theta + psi) - \
      (m1/2) * l1 * (2/3 * l1 - L * sm.cos(phi) + a * sm.sin(phi)) * phi_dd - \
      (m3/2) * l3 * (2/3 * l3 + L * sm.cos(psi) + b * sm.sin(psi)) * psi_dd - \
      (m1/2) * l1 * (L * sm.sin(phi) + a * sm.cos(phi)) * (2 * theta_d * phi_d + phi_d**2) - \
      (m3/2) * l3 * (-L * sm.sin(psi) + b * sm.cos(psi)) * (2 * theta_d * psi_d + psi_d**2) - \
      k * sm.sign(theta_d) * (theta_d**2 * L**3 + kprime)

# Create the equation
diff_theta_eq = sm.Eq(lhs, rhs)
diff_phi_eq = sm.Eq(u_phi, phi.diff(t).diff(t))
diff_psi_eq = sm.Eq(u_psi, psi.diff(t).diff(t))

#(f, eval_f(t))
subs_var = [(psi.diff(t,2), x_6_p), (phi.diff(t,2), x_4_p),(theta.diff(t,2), x_2_p), (psi.diff(t,1), x_6), (psi, x_5), (phi.diff(t), x_4), (phi, x_3),(theta.diff(t), x_2), (theta, x_1), (u_phi, eval_u_phi), (u_psi, eval_u_psi)]
# subs_val = [(l, 1.8), (m, 30), (F_hat, 50), (alpha, 0.3)]

my_pprint(0, diff_theta_eq)
my_pprint(0, diff_phi_eq)

# Plot code von Differentialgleichung
temp = sm.solve([diff_theta_eq.subs(subs_var), diff_phi_eq.subs(subs_var), diff_psi_eq.subs(subs_var)], [x_2_p, x_4_p, x_6_p])
diff_theta_pp_eq = temp[x_2_p]
diff_phi_pp_eq = temp[x_4_p]
diff_psi_pp_eq = temp[x_6_p]
sm.pprint(sm.ccode(diff_theta_pp_eq))
sm.pprint(sm.ccode(diff_phi_pp_eq))
sm.pprint(sm.ccode(diff_psi_pp_eq))




# TODO: SImulation mit optimale Trajektorie aus paper
# phi_n = 0.5 * pi (maximales Pumpen glaub ich)
# Tn = Formeln
# Phi_0 = 35
# PSI_0 = 50 (eigene schätzung im paper vernachlässigt weil unterbein gewicht gering ist)
# Phi_mean = + - Phi_0
# Psi_mean = + - Psi_0