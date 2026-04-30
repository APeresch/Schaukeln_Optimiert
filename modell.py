import numpy as np
import scipy.special as spesh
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



### Simulation of model using Runge kutta

def fcn_dxdt_expanded(t, x, eval_u_phi, eval_u_psi, sys_var):

    g = sys_var.g
    k_psi = sys_var.k_psi

    M0 = sys_var.M0
    L = sys_var.L
    l1 = sys_var.l1
    l2 = sys_var.l2
    l3 = sys_var.l3
    m1 = sys_var.m1
    m2 = sys_var.m2
    m3 = sys_var.m3
    M = sys_var.M
    a = sys_var.a
    b = sys_var.b
    N = sys_var.N
    k = sys_var.k
    kprime = sys_var.kprime
    I = sys_var.I
    Iprime = sys_var.Iprime
    
    # Modell noch einmal anschauen. Da kommt eval_F in x_2_p vor. Sollte so nicht sein.
    x_1 = x[0]
    x_2 = x[1]
    x_3 = sys_var.phi_fcn(t,sys_var)
    x_4 = sys_var.phi_p_fcn(t,sys_var)
    x_5 = sys_var.psi_fcn(t,sys_var)
    x_6 = sys_var.psi_p_fcn(t,sys_var)
    
    

    # 1. Pre-calculate trigonometric functions
    c3 = np.cos(x_3)
    s3 = np.sin(x_3)
    c5 = np.cos(x_5)
    s5 = np.sin(x_5)

    # 2. Compute the common denominator once
    # Factored out 6.0: 6 * (I + I' - L*l1*m1*cos3 + L*l3*m3*cos5 + a*l1*m1*sin3 + b*l3*m3*sin5)
    denom_x_2_p = 6.0 * (I + Iprime - L*l1*m1*c3 + L*l3*m3*c5 + a*l1*m1*s3 + b*l3*m3*s5)

    # 3. Group numerator terms
    sign_x2 = np.sign(x_2)

    # Grouping by shared coefficients (l1*m1, l3*m3, etc.)
    term_l1m1 = l1 * m1 * (
        3.0 * L * eval_u_phi * c3 
        - 6.0 * L * x_2 * x_4 * s3 
        - 3.0 * L * x_4**2 * s3 
        - 3.0 * a * eval_u_phi * s3 
        - 6.0 * a * x_2 * x_4 * c3 
        - 3.0 * a * x_4**2 * c3
    )

    term_l3m3 = l3 * m3 * (
        -3.0 * L * eval_u_psi * c5 
        + 6.0 * L * x_2 * x_6 * s5 
        + 3.0 * L * x_6**2 * s5 
        - 3.0 * b * eval_u_psi * s5 
        - 6.0 * b * x_2 * x_6 * c5 
        - 3.0 * b * x_6**2 * c5
    )

    numerator_x_2_p = (
        -6.0 * k * sign_x2 * (L**3 * x_2**2 + kprime)
        - 6.0 * L * N * g * np.sin(x_1)
        + term_l1m1
        + term_l3m3
        - 2.0 * (eval_u_phi * l1**2 * m1 + eval_u_psi * l3**2 * m3)
        + 3.0 * g * (l1 * m1 * np.sin(x_1 + x_3) - l3 * m3 * np.sin(x_1 + x_5))
    )

    x_1_p = x[1]
    x_2_p = numerator_x_2_p / denom_x_2_p
    x_3_p = sys_var.phi_p_fcn(t,sys_var)
    x_4_p = sys_var.phi_pp_fcn(t,sys_var)
    x_5_p = sys_var.psi_p_fcn(t,sys_var)
    x_6_p = sys_var.psi_pp_fcn(t,sys_var)

    dxdt = np.zeros(6)
    dxdt[0] = x_1_p
    dxdt[1] = x_2_p
    dxdt[2] = x_3_p
    dxdt[3] = x_4_p
    dxdt[4] = x_5_p
    dxdt[5] = x_6_p

    return dxdt 


def phi_fcn(t, sys_var):
    
    eval_u_phi = sys_var.phi0 * np.cos(sys_var.omega_n * t + sys_var.alpha_n) + sys_var.phimean
    

    return eval_u_phi

def psi_fcn(t, sys_var):
    
    eval_u_psi = sys_var.psi0 * np.cos(sys_var.omega_n * t + sys_var.alpha_n) + sys_var.psimean

    return eval_u_psi


def phi_pp_fcn(t, sys_var):
    
    #eval_u_phi = -sys_var.omega_n**2 * sys_var.phi0 * np.cos(sys_var.omega_n * t + sys_var.alpha_n)
    return -sys_var.phi0 * (sys_var.omega_n**2) * np.cos(sys_var.omega_n * t + sys_var.alpha_n)

    #return eval_u_phi

def psi_p_fcn(t, sys_var):
    
    eval_u_psi = -sys_var.omega_n * sys_var.psi0 * np.sin(sys_var.omega_n * t + sys_var.alpha_n)

    return eval_u_psi


def phi_p_fcn(t, sys_var):
    
    eval_u_phi = -sys_var.omega_n * sys_var.phi0 * np.sin(sys_var.omega_n * t + sys_var.alpha_n)
    
    return eval_u_phi

def psi_pp_fcn(t, sys_var):
    
    eval_u_psi = -sys_var.omega_n**2 * sys_var.psi0 * np.cos(sys_var.omega_n * t + sys_var.alpha_n)

    return eval_u_psi

sys_var.phi_fcn = phi_fcn
sys_var.psi_fcn = psi_fcn
sys_var.phi_p_fcn = phi_p_fcn
sys_var.psi_p_fcn = psi_p_fcn
sys_var.phi_pp_fcn = phi_pp_fcn
sys_var.psi_pp_fcn = psi_pp_fcn


num_samp = 100
t0, tf = 0.0, 10
ts = np.linspace(t0, tf, num=num_samp) 
Ta = ts[1] - ts[0]

sys_var.ts = ts
sys_var.Ta = Ta
sys_var.num_samp = num_samp
sys_var.t0 = t0
sys_var.tf = tf

# initial state
states = np.zeros((ts.size, 6))
states[0,0] = 0.1
u_phi = np.zeros(ts.size)
u_psi = np.zeros(ts.size)

sgn_u_theta_last = np.sign(states[0,0])


Tn = 2
sys_var.omega_n = 2 * np.pi / Tn
sys_var.alpha_n = 0.0*np.pi

# set initial value of leg and torso angle
states[0,2] = phi_fcn(ts[0], sys_var)
states[0,4] = psi_fcn(ts[0], sys_var)


for i in range(ts.size - 1):

    # # omega_n und alpha_n Bestimmung. Laut Paper geht nicht!
    # if (sgn_u_theta_last != np.sign(states[i,1]) and states[i,0] < 0) or i == 0:
    #     # if i == 0:
    #     #     A_n = 0
    #     # else:
    #     #     A_n = np.abs(states[i,0])
        
    #     # Ip = sys_var.m1 * sys_var.l1 * (- sys_var.L * np.cos(states[i,2]) + sys_var.a * np.sin(states[i,2])) + sys_var.m3 * sys_var.l3 * (sys_var.L * np.cos(states[i,4]) + sys_var.b * np.sin(states[i,4]))
    #     # Cs = sys_var.N - sys_var.m1/2 * sys_var.l1 * np.cos(states[i,2]) + sys_var.m3/2  * sys_var.l3 * np.cos(states[i,4])
    #     # Cc = - sys_var.m1/2 * sys_var.l1 * np.sin(states[i,2]) + sys_var.m3/2 * sys_var.l3 * np.sin(states[i,4])

    #     # Tn = 8 * np.pi * spesh.ellipk(np.sin(A_n / 2)) * np.sqrt((sys_var.I + sys_var.Iprime + Ip) / sys_var.g / np.sqrt(Cs**2 + Cc**2))
        
    #     # sys_var.omega_n = 2 * np.pi / Tn
    #     # sys_var.alpha_n = 0.5*np.pi
    #     # # print(ts[i])
    #     # print(sys_var.omega_n)

    #     Tn = 2
    #     sys_var.omega_n = 2 * np.pi / Tn
    #     sys_var.alpha_n = 0.0*np.pi

        # # set initial value of leg and torso angle
        # if i == 0:
        #     states[0,2] = phi_fcn(ts[0], sys_var)
        #     states[0,4] = psi_fcn(ts[0], sys_var)


    # sgn_u_theta_last = np.sign(states[i,1])

    u_phi[i] = phi_pp_fcn(ts[i], sys_var)
    u_psi[i] = psi_pp_fcn(ts[i], sys_var)
    k1 = Ta * fcn_dxdt_expanded(ts[i], states[i,:], phi_pp_fcn(ts[i], sys_var), psi_pp_fcn(ts[i], sys_var), sys_var)
    k2 = Ta * fcn_dxdt_expanded(ts[i] + Ta/2, states[i,:] + k1/2, phi_pp_fcn(ts[i] + Ta/2, sys_var), psi_pp_fcn(ts[i] + Ta/2, sys_var), sys_var)
    k3 = Ta * fcn_dxdt_expanded(ts[i] + Ta/2, states[i,:] + k2/2, phi_pp_fcn(ts[i] + Ta/2, sys_var), psi_pp_fcn(ts[i] + Ta/2, sys_var), sys_var)
    k4 = Ta * fcn_dxdt_expanded(ts[i] + Ta, states[i,:] + k3, phi_pp_fcn(ts[i] + Ta, sys_var), psi_pp_fcn(ts[i]+ Ta, sys_var), sys_var)

    states[i+1,:] = states[i,:] + (k1 + k2 + k3 + k4) / 6
    states[i+1,2] = sys_var.phi_fcn(ts[i+1],sys_var)
    states[i+1,3] = sys_var.phi_p_fcn(ts[i+1],sys_var)
    states[i+1,4] = sys_var.psi_fcn(ts[i+1],sys_var)
    states[i+1,5] = sys_var.psi_p_fcn(ts[i+1],sys_var)



# Total states = 6, Total controls = 2 -> 8 subplots
fig, axes = plt.subplots(8, 1, sharex=True, figsize=(10, 18))
step = 6  # Since you have 6 state variables (x1 to x6)

# --- THETA (x1, x2) ---
axes[0].plot(ts, states[:,0] * 180/np.pi, 'b-', linewidth=2, marker='o', markersize=4)
axes[0].set_ylabel("$\theta$ [°]")
axes[0].set_title("Optimale Trajektorie", fontsize=14, fontweight='bold')

axes[1].plot(ts, states[:,1], 'r-', linewidth=2)
axes[1].set_ylabel("$\dot{\theta}$ [rad/s]")

# --- PHI (x3, x4) ---
axes[2].plot(ts, states[:,2] * 180/np.pi, 'b-', linewidth=2, marker='o', markersize=4)
axes[2].set_ylabel("$\phi$ [°]")

axes[3].plot(ts, states[:,3], 'r-', linewidth=2)
axes[3].set_ylabel("$\dot{\phi}$ [rad/s]")

# --- PSI (x5, x6) ---
axes[4].plot(ts, states[:,4] * 180/np.pi, 'b-', linewidth=2, marker='o', markersize=4)
axes[4].set_ylabel("$\psi$ [°]")

axes[5].plot(ts, states[:,5], 'r-', linewidth=2)
axes[5].set_ylabel("$\dot{\psi}$ [rad/s]")

# --- CONTROLS (u_phi, u_psi) ---
# Assuming controls are appended at the end or interleaved
# If interleaved at the end of each state vector:
axes[6].plot(ts, u_phi, 'g-', linewidth=2)
axes[6].set_ylabel("$u_{\phi}$ [rad/s²]")

axes[7].plot(ts, u_psi, 'g-', linewidth=2)
axes[7].set_ylabel("$u_{\psi}$ [rad/s²]")
axes[7].set_xlabel("t [s]")

# Formatting cleanup
for ax in axes:
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# TODO: SImulation mit optimale Trajektorie aus paper
# phi_n = 0.5 * pi (maximales Pumpen glaub ich)
# Tn = Formeln
# Phi_0 = 35
# PSI_0 = 50 (eigene schätzung im paper vernachlässigt weil unterbein gewicht gering ist)
# Phi_mean = + - Phi_0
# Psi_mean = + - Psi_0


