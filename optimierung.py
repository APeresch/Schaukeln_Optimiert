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



sys_var = sys()


## Optimierung mit direkter Methode
# num_samp = 151 <= Von guter Lösung 
num_samp = 151
t0, tf = 0.0, 2.5
ts = np.linspace(t0, tf, num=num_samp)

sys_var.t0 = t0
sys_var.tf = tf
sys_var.ts = ts
sys_var.Ta = sys_var.ts[1] - sys_var.ts[0]
sys_var.num_samp = num_samp

# Skalierung 
scale_x = np.ones(7 * num_samp + 1)
# scale_x[0:6*num_samp:6] = .1 * 20    # für Theta[0] == 0°
scale_x[0:6*num_samp:6] = 20/np.sqrt(2)    # für Theta[0] == 20°
scale_x[1:6*num_samp:6] = 1.0      # theta
scale_x[2:6*num_samp:6] = sys_var.phimean      # phi
scale_x[3:6*num_samp:6] = np.sqrt(sys_var.phi_pp_abs_max)      # phi_p,
scale_x[4:6*num_samp:6] = sys_var.psimean      # phi
scale_x[5:6*num_samp:6] = np.sqrt(sys_var.psi_pp_abs_max)      # psi_p,
scale_x[6*num_samp:7*num_samp] = sys_var.phi_pp_abs_max  # psi_pp
scale_x[7*num_samp] = sys_var.psi_pp_abs_max / sys_var.phi_pp_abs_max
sys_var.scale_x = scale_x


upperbounds_physical = np.inf * np.ones(7 * num_samp + 1)
upperbounds_physical[0:6*num_samp:6] = np.repeat(np.pi, num_samp)
upperbounds_physical[1:6*num_samp:6] = np.repeat(10.0, num_samp)
upperbounds_physical[2:6*num_samp:6] = np.repeat(np.radians(70), num_samp) 
upperbounds_physical[3:6*num_samp:6] = np.repeat(10.0, num_samp)   
upperbounds_physical[4:6*num_samp:6] = np.repeat(np.radians(85), num_samp)    
upperbounds_physical[5:6*num_samp:6] = np.repeat(10.0, num_samp)    
upperbounds_physical[6*num_samp:7*num_samp] = np.repeat(sys_var.phi_pp_abs_max, num_samp) # TODO
upperbounds_physical[7*num_samp] = sys_var.psi_pp_abs_max / sys_var.phi_pp_abs_max

lowerbound_physical = -np.inf * np.ones(7 * num_samp + 1)
lowerbound_physical[0:6*num_samp:6] = np.repeat(-np.pi, num_samp)
lowerbound_physical[1:6*num_samp:6] = np.repeat(-10.0, num_samp)
lowerbound_physical[2:6*num_samp:6] = np.repeat(- sys_var.phi0 + sys_var.phimean, num_samp)
lowerbound_physical[3:6*num_samp:6] = np.repeat(-10.0, num_samp) 
lowerbound_physical[4:6*num_samp:6] = np.repeat(- sys_var.psi0 + sys_var.psimean, num_samp)
lowerbound_physical[5:6*num_samp:6] = np.repeat(-10.0, num_samp) 
lowerbound_physical[6*num_samp:7*num_samp] = np.repeat(-sys_var.phi_pp_abs_max, num_samp) # TODO
lowerbound_physical[7*num_samp] = 0

lowerbound = lowerbound_physical / scale_x 
upperbounds = upperbounds_physical / scale_x

bnds = opt.Bounds(lowerbound, upperbounds) 



def fcn_dxdt_expanded(t, x_scaled, sys_var):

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

    # For solve_ivp to work
    if (x_scaled.size % 7 - 1) != 0:
        num_samp = 1
        eval_u_phi = sys_var.test_u_phi(t)
        x = np.hstack([x_scaled * sys_var.scale_x[0:6], eval_u_phi, 1])
    else:
        num_samp = sys_var.num_samp
        x = x_scaled * sys_var.scale_x
    
    # Modell noch einmal anschauen. Da kommt eval_F in x_2_p vor. Sollte so nicht sein.
    x_1 = x[0:6*num_samp:6]
    x_2 = x[1:6*num_samp:6]
    x_3 = x[2:6*num_samp:6]
    x_4 = x[3:6*num_samp:6]
    x_5 = x[4:6*num_samp:6]
    x_6 = x[5:6*num_samp:6]
    eval_u_phi = x[6*num_samp:7*num_samp]
    eval_u_psi = eval_u_phi * x[7*num_samp]
    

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

    x_1_p = x[1:6*num_samp:6]
    x_2_p = numerator_x_2_p / denom_x_2_p
    x_3_p = x[3:6*num_samp:6]
    x_4_p = eval_u_phi
    x_5_p = x[5:6*num_samp:6]
    x_6_p = eval_u_psi

    dxdt = np.zeros(6*x_1_p.size)
    dxdt[0::6] = x_1_p
    dxdt[1::6] = x_2_p
    dxdt[2::6] = x_3_p
    dxdt[3::6] = x_4_p
    dxdt[4::6] = x_5_p
    dxdt[5::6] = x_6_p

    dxdt_scaled = dxdt / sys_var.scale_x[:6*num_samp]

    return dxdt_scaled 


sys_var.fcn_eval_dxdt_min_vec = fcn_dxdt_expanded



def cost_fcn(x_scaled, sys_var):
    theta_end = x_scaled[6*sys_var.num_samp-6] * sys_var.scale_x[6*sys_var.num_samp-6]
    return - theta_end**2 * 100

def cost_fcn_der(x_scaled, sys_var):
    theta_end = x_scaled[6*sys_var.num_samp-6] * sys_var.scale_x[6*sys_var.num_samp-6]
    val = np.zeros(x_scaled.size)
    val[6*sys_var.num_samp-6] = - 2 * theta_end * sys_var.scale_x[6*sys_var.num_samp-6]  * 100
    # val[4*sys_var.num_samp-3] = - 2 * x[4*sys_var.num_samp-3]
    return val


def cons_f_V4(x_scaled, sys_var):

    f_val_arr = sys_var.fcn_eval_dxdt_min_vec(0, x_scaled, sys_var)

    x_ipl1_arr = x_scaled[6:6*sys_var.num_samp]       # Zeitpunkte 1 bis N-1
    x_i_arr = x_scaled[0:6*(sys_var.num_samp-1)]      # Zeitpunkte 0 bis N-2
    
    f_ipl1_arr = f_val_arr[6:6*sys_var.num_samp]      # f bei t=1 bis N-1
    f_i_arr = f_val_arr[0:6*(sys_var.num_samp-1)]     # f bei t=0 bis N-2
    
    # Trapezregel
    trap = x_ipl1_arr - x_i_arr - sys_var.Ta/2 * (f_i_arr + f_ipl1_arr)

    cons = np.hstack((x_scaled[0:6] - sys_var.start_z_0[0:6], trap))

    # # Bewegung von Beine und Oberkörper in entgegengesetzte Richtung
    # cons_legs_torso = np.sign(x_scaled[3:6*num_samp:6]) - np.sign(x_scaled[5:6*num_samp:6])

    # cons = np.hstack((cons, cons_legs_torso))

    return cons

omega_n = np.float64(2.3664137112403987)
phi_0 = np.float64(0.6108652381980153)

# Ip = m1*l1*(-L*np.cos(phi)+a*np.sin(phi))+m3*l3*(L*np.cos(psi)+b*np.sin(psi))
# Cs = N-0.5*m1*l1*np.cos(phi)+0.5*m3*l3*np.cos(psi)
# Cc = -0.5*m1*l1*np.sin(phi)+0.5*m3*l3*np.sin(psi)
# A = abs(theta)
# Tn = 4*np.sp.special.ellipk(np.sin(A/2))*np.sqrt((I+Iprime+Ip)/(g*np.sqrt(Cs*Cs+Cc*Cc)))
# omega = 2*np.pi/Tn

start_u_phi = np.cos(omega_n*sys_var.ts) * sys_var.phi_pp_abs_max
start_u_psi = np.cos(omega_n*sys_var.ts) * sys_var.psi_pp_abs_max
sys_var.test_u_phi = lambda t: np.interp(t, ts, start_u_phi)
sys_var.test_u_psi = lambda t: np.interp(t, ts, start_u_psi)
start_x = np.array([np.radians(20), 0, 0, 0, 0, 0]) / scale_x[0:6]
# start_x = np.array([0, 0, 0, 0, 0, 0])

sol = scpi.solve_ivp(lambda t, x: sys_var.fcn_eval_dxdt_min_vec(t, x, sys_var),
                (t0, tf), start_x, t_eval=ts)

sol.y = sol.y * scale_x[0:6, None]

start_z_0 = np.zeros(7*sys_var.num_samp + 1)
start_z_0[0:6*sys_var.num_samp:6] = sol.y[0,:]
start_z_0[1:6*sys_var.num_samp:6] = sol.y[1,:]
start_z_0[2:6*sys_var.num_samp:6] = sol.y[2,:]
start_z_0[3:6*sys_var.num_samp:6] = sol.y[3,:]
start_z_0[4:6*sys_var.num_samp:6] = sol.y[4,:]
start_z_0[5:6*sys_var.num_samp:6] = sol.y[5,:]
start_z_0[6*sys_var.num_samp:7*sys_var.num_samp] = start_u_phi
start_z_0[7*sys_var.num_samp] = upperbounds_physical[7*num_samp]

start_z_0 = start_z_0 / scale_x
sys_var.start_z_0 = start_z_0

# # Total states = 6, Total controls = 2 -> 8 subplots
# fig, axes = plt.subplots(8, 1, sharex=True, figsize=(10, 18))
# step = 6  # Since you have 6 state variables (x1 to x6)
print(np.sum(np.abs(cons_f_V4(start_z_0, sys_var))))
# x_opt = start_z_0 * scale_x

# # --- THETA (x1, x2) ---
# axes[0].plot(ts, x_opt[0:6*num_samp:6] * 180/np.pi, 'b-', linewidth=2, marker='o', markersize=4)
# axes[0].set_ylabel("$\theta$ [°]")
# axes[0].set_title("Optimale Trajektorie", fontsize=14, fontweight='bold')

# axes[1].plot(ts, x_opt[1:6*num_samp:6], 'r-', linewidth=2)
# axes[1].set_ylabel("$\dot{\theta}$ [rad/s]")

# # --- PHI (x3, x4) ---
# axes[2].plot(ts, x_opt[2:6*num_samp:6] * 180/np.pi, 'b-', linewidth=2, marker='o', markersize=4)
# axes[2].set_ylabel("$\phi$ [°]")

# axes[3].plot(ts, x_opt[3:6*num_samp:6], 'r-', linewidth=2)
# axes[3].set_ylabel("$\dot{\phi}$ [rad/s]")

# # --- PSI (x5, x6) ---
# axes[4].plot(ts, x_opt[4:6*num_samp:6] * 180/np.pi, 'b-', linewidth=2, marker='o', markersize=4)
# axes[4].set_ylabel("$\psi$ [°]")

# axes[5].plot(ts, x_opt[5:6*num_samp:6], 'r-', linewidth=2)
# axes[5].set_ylabel("$\dot{\psi}$ [rad/s]")

# # --- CONTROLS (u_phi, u_psi) ---
# # Assuming controls are appended at the end or interleaved
# # If interleaved at the end of each state vector:
# axes[6].plot(ts, x_opt[6*num_samp:7*num_samp], 'g-', linewidth=2)
# axes[6].set_ylabel("$u_{\phi}$ [rad/s²]")

# axes[7].plot(ts, x_opt[7*num_samp:], 'g-', linewidth=2)
# axes[7].set_ylabel("$u_{\psi}$ [rad/s²]")
# axes[7].set_xlabel("t [s]")

# # Formatting cleanup
# for ax in axes:
#     ax.axhline(0, color='k', linestyle='--', alpha=0.3)
#     ax.grid(True, alpha=0.3)

# plt.tight_layout()
# plt.show()



eq_cons = {'type': 'eq',
             'fun' : lambda z:cons_f_V4(z,sys_var),
}

res = opt.minimize(lambda z:cost_fcn(z,sys_var), start_z_0, method='SLSQP', jac=lambda z:cost_fcn_der(z,sys_var),
                constraints=[eq_cons], options={'disp': True, 'maxiter': 500},
                bounds=bnds)

# res = opt.minimize(lambda z:cost_fcn(z,sys_var), start_z_0, method='SLSQP', jac=lambda z:cost_fcn_der(z,sys_var),
#                 constraints=[eq_cons], options={'ftol': 1e-9, 'disp': True, 'maxiter': 500},
#                 bounds=bnds)

# res = opt.minimize(lambda z:cost_fcn(z,sys_var), start_z_0, method='trust-constr', jac=lambda z:cost_fcn_der(z,sys_var),
#                constraints=[eq_cons], options={'verbose': 2, 'maxiter': 500},
#                bounds=bnds)

x_opt = res.x * scale_x

if save_results:
    with open('D:\\Pers_Projekte\\Schaukel_Sim\\x_opt_fertigesModellV3.npy', 'wb') as f:
        np.save(f, x_opt)

    with open('D:\\Pers_Projekte\\Schaukel_Sim\\ts_fertigesModellV3.npy', 'wb') as f:
        np.save(f, ts)

# np.save('D:\\Pers_Projekte\\Schaukel_Sim\\x_opt.npy', x_opt)
# np.save('D:\\Pers_Projekte\\Schaukel_Sim\\ts.npy', ts)


print("Max bound violation:", np.max(x_opt - upperbounds_physical))
print("Min bound violation:", np.min(x_opt - lowerbound_physical))
print("Equality constraint violation:", np.max(np.abs(cons_f_V4(res.x, sys_var))))


# Total states = 6, Total controls = 2 -> 8 subplots
fig, axes = plt.subplots(8, 1, sharex=True, figsize=(10, 18))
step = 6  # Since you have 6 state variables (x1 to x6)

# --- THETA (x1, x2) ---
axes[0].plot(ts, x_opt[0:6*num_samp:6] * 180/np.pi, 'b-', linewidth=2, marker='o', markersize=4)
axes[0].set_ylabel("$\theta$ [°]")
axes[0].set_title("Optimale Trajektorie", fontsize=14, fontweight='bold')

axes[1].plot(ts, x_opt[1:6*num_samp:6], 'r-', linewidth=2)
axes[1].set_ylabel("$\dot{\theta}$ [rad/s]")

# --- PHI (x3, x4) ---
axes[2].plot(ts, x_opt[2:6*num_samp:6] * 180/np.pi, 'b-', linewidth=2, marker='o', markersize=4)
axes[2].set_ylabel("$\phi$ [°]")

axes[3].plot(ts, x_opt[3:6*num_samp:6], 'r-', linewidth=2)
axes[3].set_ylabel("$\dot{\phi}$ [rad/s]")

# --- PSI (x5, x6) ---
axes[4].plot(ts, x_opt[4:6*num_samp:6] * 180/np.pi, 'b-', linewidth=2, marker='o', markersize=4)
axes[4].set_ylabel("$\psi$ [°]")

axes[5].plot(ts, x_opt[5:6*num_samp:6], 'r-', linewidth=2)
axes[5].set_ylabel("$\dot{\psi}$ [rad/s]")

# --- CONTROLS (u_phi, u_psi) ---
# Assuming controls are appended at the end or interleaved
# If interleaved at the end of each state vector:
axes[6].plot(ts, x_opt[6*num_samp:7*num_samp], 'g-', linewidth=2)
axes[6].set_ylabel("$u_{\phi}$ [rad/s²]")

axes[7].plot(ts, x_opt[6*num_samp:7*num_samp] * x_opt[7*num_samp], 'g-', linewidth=2)
axes[7].set_ylabel("$u_{\psi}$ [rad/s²]")
axes[7].set_xlabel("t [s]")

# Formatting cleanup
for ax in axes:
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


fig, ax = plt.subplots(figsize=(6.4,3.6), dpi=300)
ax.set_aspect('equal')
ax.set_xlim([-1.5,1.5])
ax.set_ylim([-2.5,0])
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
fig.tight_layout()

for ti in range(sys_var.ts.size):
    # start of swing, calibrate period
    phi=0
    psi=0
    theta = x_opt[ti*6]
    phi = x_opt[ti*6 + 2]
    psi = phi * x_opt[7*num_samp]
     
    
    p1 = np.array((sys_var.L*np.sin(theta)-sys_var.a*np.cos(theta), -sys_var.L*np.cos(theta)-sys_var.a*np.sin(theta)))
    p2 = np.array((sys_var.L*np.sin(theta)+sys_var.b*np.cos(theta), -sys_var.L*np.cos(theta)+sys_var.b*np.sin(theta)))
    p3 = p1 + sys_var.l1*np.array((-np.sin(theta+phi), np.cos(theta+phi)))
    p4 = p2 + sys_var.l3*np.array((np.sin(theta+psi), -np.cos(theta+psi)))
    plot0,=ax.plot([0,sys_var.L*np.sin(theta)],[0,-sys_var.L*np.cos(theta)],color='black')
    plot1,=ax.plot([p1[0],p2[0]],[p1[1],p2[1]],color='red')
    plot2,=ax.plot([p1[0],p3[0]],[p1[1],p3[1]],color='green')
    plot3,=ax.plot([p2[0],p4[0]],[p2[1],p4[1]],color='blue')
      
    plt.draw()
    plt.pause(0.001)

    
    plot0.remove()
    plot1.remove()
    plot2.remove()
    plot3.remove()

    ti = ti + 1
