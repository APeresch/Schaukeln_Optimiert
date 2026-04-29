import numpy as np
import scipy.integrate as scpi
import scipy.optimize as opt
import sympy as sm
import sympy.physics.mechanics as me
import matplotlib.pyplot as plt
import os

# Replace 'schaukel_sim' with the actual path if your conda env is elsewhere
os.environ["PATH"] += os.pathsep + r"D:\\anaconda3\\envs\\schaukel_sim\\Library\\bin"
from manim import *


with open('D:\\Pers_Projekte\\Schaukel_Sim\\x_opt_fertigesModellV3.npy', 'rb') as f:
    x_opt = np.load(f)

with open('D:\\Pers_Projekte\\Schaukel_Sim\\ts_fertigesModellV3.npy', 'rb') as f:
    ts = np.load(f)


class sys:
    def __init__(self, x_opt, ts, num_samp):
        self.F_abs_max = 50
        self.g = 9.81
        self.k_psi = np.radians(100) / np.atan(1/2)

        self.M0=5
        self.L=1.81
        self.l1=0.792
        self.l2=0.393
        self.l3=0.395
        self.m1=31.3
        self.m2=12.3
        self.m3=6.4
        self.M=self.m1+self.m2+self.m3
        self.a=(self.m2/2+self.m3)*self.l2/self.M
        self.b=(self.m1+self.m2/2)*self.l2/self.M
        self.N=(self.M0/2+self.M)*self.L
        self.k=0.4
        kprime=7/3
        self.I=(self.M0/3+self.M)*self.L*self.L
        self.Iprime=(self.m1*self.l1*self.l1 + self.m2*self.l2*self.l2 + self.m3*self.l3*self.l3)/3 + (self.m1*self.m3-self.m2*self.m2/4)*self.l2*self.l2/self.M
        self.omega_n = np.float64(2.3664137112403987)
        self.phi_0 = np.float64(0.6108652381980153)
        
        # phi_pp_abs_max = F_abs_max * l1/2 / m1 / (7/12) / l1**2
        self.phi_pp_abs_max = self.omega_n**2 * self.phi_0
        self.psi_pp_abs_max = self.phi_pp_abs_max

        # Wofür brauch ich die?
        self.theta = -np.radians(15)
        self.phi0 = np.radians(35)
        self.psi0 = np.radians(45)
        self.phimean = np.radians(10)
        self.psimean = np.radians(10)
        self.x_opt = x_opt
        self.ts = ts
        self.num_samp = num_samp
        self.theta_fcn = lambda t: np.interp(t, self.ts, self.x_opt[0:6*num_samp:6])
        self.phi_fcn = lambda t: np.interp(t, self.ts, self.x_opt[2:6*num_samp:6])
        self.psi_fcn = lambda t: np.interp(t, self.ts, self.x_opt[4:6*num_samp:6])
       

num_samp = int(x_opt.size/8)
# Flip orientation
# x_opt[:6*num_samp] = - x_opt[:6*num_samp]
sys_par = sys(x_opt, ts, num_samp)



fig, ax = plt.subplots(figsize=(6.4,3.6), dpi=300)
ax.set_aspect('equal')
ax.set_xlim([-1.5,1.5])
ax.set_ylim([-2.5,0])
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
fig.tight_layout()
output = "screen"
ti = 0
for ti in range(sys_par.ts.size):
    # start of swing, calibrate period
    phi=0
    psi=0
    theta = x_opt[ti*6]
    phi = x_opt[ti*6 + 2]
    psi = x_opt[ti*6 + 4]
     
    if 1:
        p1 = np.array((sys_par.L*np.sin(theta)-sys_par.a*np.cos(theta), -sys_par.L*np.cos(theta)-sys_par.a*np.sin(theta)))
        p2 = np.array((sys_par.L*np.sin(theta)+sys_par.b*np.cos(theta), -sys_par.L*np.cos(theta)+sys_par.b*np.sin(theta)))
        p3 = p1 + sys_par.l1*np.array((-np.sin(theta+phi), np.cos(theta+phi)))
        p4 = p2 + sys_par.l3*np.array((np.sin(theta+psi), -np.cos(theta+psi)))
        plot0,=ax.plot([0,sys_par.L*np.sin(theta)],[0,-sys_par.L*np.cos(theta)],color='black')
        plot1,=ax.plot([p1[0],p2[0]],[p1[1],p2[1]],color='red')
        plot2,=ax.plot([p1[0],p3[0]],[p1[1],p3[1]],color='green')
        plot3,=ax.plot([p2[0],p4[0]],[p2[1],p4[1]],color='blue')
    if 1:
        if output == "screen":
            plt.draw()
            plt.pause(0.001)
        elif output == "png":
            fig.savefig("frame%04d.png" % (ti/4))
        else: # none
            pass
    if 1:
        plot0.remove()
        plot1.remove()
        plot2.remove()
        plot3.remove()

    ti = ti + 1





# # sys_par.theta_fcn = lambda t: np.interp(t, ts, x_opt[0:4*num_samp:4])
# # sys_par.path_s_fcn = lambda t: np.interp(t, ts, x_opt[2:4*num_samp:4]) / (np.max(x_opt[2:4*num_samp:4]) - np.min(x_opt[2:4*num_samp:4])) + np.min(x_opt[2:4*num_samp:4])

# # x_opt[2:4*num_samp:4] = (x_opt[2:4*num_samp:4] - np.min(x_opt[2:4*num_samp:4])) / (np.max(x_opt[2:4*num_samp:4]) - np.min(x_opt[2:4*num_samp:4]))

# # Total states = 6, Total controls = 2 -> 8 subplots
# fig, axes = plt.subplots(8, 1, sharex=True, figsize=(10, 18))
# step = 6  # Since you have 6 state variables (x1 to x6)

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


stop = 1

# class schaukel(Scene):
#     def construct(self):
#         self.camera.background_color = WHITE
#         # Wie ist die Farbe von anfang an Scharz und nicht fade in ????
#         rect1 = Rectangle(height = 3, width = 0.5)
#         rect1.set_fill(BLACK, opacity=1)
#         self.add(rect1)
#         self.play(Rotate(rect1, PI/4, about_point=np.array([1.,1.,0]), about_edge=np.array([1.,1.,0])))
        
#         self.wait(3)



# class schaukel(Scene):
#     def construct(self):
#         # 1. Create the Rectangle
#         # We'll use a specific color to see the orientation clearly
#         rect = Rectangle(width=1, height=2, fill_opacity=0.8, color=GREEN)
        
#         # 2. Define the Hinge (Your custom rotation point)
#         # Let's say the hinge is at (0, 2, 0)
#         hinge_point = np.array([0, 2, 0])
#         hinge_dot = Dot(hinge_point, color=RED) # Just for visual reference
#         self.add(rect, hinge_dot)

#         # 3. Parameter Tracker
#         t_param = ValueTracker(0)

#         # 4. The Updater
#         def update_physics(obj):
#             t = t_param.get_value()
            
#             # MATH: Define angle and position
#             current_angle = np.sin(t) * 45 * DEGREES
#             current_pos = np.array([t, 0, 0]) # Moving center of gravity
#             hinge_point = np.array([t, 2, 0])

#             # REDRAW LOGIC:
#             # First, move the object to its "Center of Gravity" position
#             obj.move_to(current_pos)
            
#             # Second, rotate it around the HINGE point
#             # We use 'about_point' to pivot somewhere other than the center
#             obj.set_angle(0) # Reset rotation to 0 first to avoid compounding
#             obj.rotate(current_angle, about_point=hinge_point)

#         rect.add_updater(update_physics)

#         # 5. Play
#         self.play(t_param.animate.set_value(TAU * 2), run_time=6, rate_func=linear)
#         rect.remove_updater(update_physics)

# Sollte noch sehr nützlich für Graphen werden !!!
# class TangentAnimation(Scene):
#     def construct(self):
#         ax = Axes()
#         sine = ax.plot(np.sin, color=RED)
#         alpha = ValueTracker(0)
#         point = always_redraw(
#             lambda: Dot(
#                    # Statt interpolation???
#                 sine.point_from_proportion(alpha.get_value()),
#                 color=BLUE
#             )
#         )
#         tangent = always_redraw(
#             lambda: TangentLine(
#                 sine,
#                 alpha=alpha.get_value(),
#                 color=YELLOW,
#                 length=4
#             )
#         )
#         self.add(ax, sine, point, tangent)
#         self.play(alpha.animate.set_value(1), rate_func=linear, run_time=2)


class schaukel(Scene):
    def construct(self):
        # 1. Create the Rectangle
        t_param = ValueTracker(0)
        hinge_point_start = np.array([-3., 2., 0.])

        def get_schaukel(hinge_point, t, sys):
            chain_end_pnt = np.array([-3,-2,0])
            global chain
            global line_vertical
            line_vertical = DashedLine(hinge_point, chain_end_pnt, color=WHITE)
            chain = Line(hinge_point, chain_end_pnt, color=LIGHT_BROWN)
            seat = Rectangle(width=0.5, height=0.1, fill_opacity=1, color=LIGHT_BROWN)
            seat.move_to(chain_end_pnt, aligned_edge=UP)
            ass = RoundedRectangle(corner_radius=0.05, width=0.45, height=0.3, fill_opacity=1, color=BLUE_E)
            ass.move_to(chain_end_pnt, aligned_edge=DOWN)
            ass.shift(np.array([ass.width - ass.height, 0, 0]))
            hip_joint = Dot(ass.get_right() - np.array([ass.width - ass.height, 0, 0]), fill_opacity = 0)
            schaukel = VGroup(ass, chain, seat, hip_joint)
            # schaukel.rotate(theta, about_point=hinge_point)
            return schaukel

        def get_torso(hinge_point, t, sys):
            torso_cog_angle = sys.phi_fcn(t)
            
            hair = Rectangle(width=0.3, height=0.1, fill_opacity=1, color=DARK_BROWN)
            head = Rectangle(width=0.3, height=0.4, fill_opacity=1, color="#e0ac69")
            corner_radius = 0.15
            upperbody = RoundedRectangle(corner_radius=corner_radius, width=0.3, height=1.35, fill_opacity=1, color=RED_E)
            rotation_pnt = Dot(upperbody.get_bottom(), fill_opacity = 0)
            head.move_to(upperbody.get_top(), aligned_edge=DOWN)
            hair.move_to(head.get_top(), aligned_edge=DOWN)
            shoulder_joint = Dot(upperbody.get_top() - np.array([0,corner_radius - 0.05,0]), fill_opacity = 0)
            
            corner_radius_arm = 0.1
            hand = Dot(upperbody.get_top() - np.array([0,corner_radius + 0.11,0]), radius=corner_radius_arm, fill_opacity = 1, color="#e0ac69")       
            lower_arm = RoundedRectangle(corner_radius=corner_radius_arm, width=0.2, height=0.55, fill_opacity=1, color=RED_E)
            lower_arm.move_to(hand.get_center(), aligned_edge=UP)
            elbow = Dot(lower_arm.get_bottom() + np.array([0,corner_radius,0]), fill_opacity = 0)
            lower_arm = VGroup(elbow, lower_arm, hand)
            lower_arm.rotate(90 * DEGREES - np.atan(1/2) / 2, about_point=lower_arm[2].get_center())
            upper_arm = RoundedRectangle(corner_radius=corner_radius_arm, width=0.2, height=0.75, fill_opacity=1, color=RED_E)
            lower_arm.shift(np.array([-10,-10,0])) # TODO: Wieder wegnehmen und arm überarbeiten (15.2.26)

            cog = Dot(upperbody.get_center() - np.array([0,1.35 / 8.,0]), fill_opacity = 1)

            torso = VGroup(head, hair, upperbody, rotation_pnt, shoulder_joint, cog)
            torso.rotate(torso_cog_angle, about_point=rotation_pnt.get_center())
            torso.add(lower_arm)
            torso.add(hand)
            
            cog_center = cog.get_center()
            distance_cog = Line(cog_center, np.array([0, cog_center[1], 0]), fill_opacity = 1, color= YELLOW)
            distance_cog_text = Tex(r"$\phi$").scale(0.9).next_to(distance_cog, RIGHT)
            torso.add(distance_cog, distance_cog_text)

            return torso
        
        def get_legs(hinge_point, t, sys):
            upper_leg_angle = -90 * DEGREES
            lower_leg_angle = sys.psi_fcn(t)
            
            corner_radius = 0.15
            upper_leg = RoundedRectangle(corner_radius=corner_radius, width=0.3, height=0.75, fill_opacity=1, color=BLUE_E)
            lower_leg = RoundedRectangle(corner_radius=corner_radius, width=0.3, height=0.85, fill_opacity=1, color=BLUE_E)
            shoes = Rectangle(width=0.3, height=corner_radius, fill_opacity=1, color=DARK_BROWN)
            shoes.move_to(lower_leg.get_bottom() + np.array([0,corner_radius,0]), aligned_edge=shoes.get_top())
            hip_joint = Dot(ORIGIN, fill_opacity = 0)
            knee_joint_upper_leg = Dot(upper_leg.get_bottom() + np.array([0,corner_radius,0]), fill_opacity = 0)
            knee_joint_lower_leg = Dot(lower_leg.get_top() - np.array([0,corner_radius,0]), fill_opacity = 0)

            upper_leg = VGroup(upper_leg, knee_joint_upper_leg)
            lower_leg = VGroup(knee_joint_lower_leg, lower_leg, shoes)

            upper_leg.move_to(ORIGIN + np.array([0,corner_radius,0]), aligned_edge=UP)
            lower_leg.move_to(ORIGIN + np.array([0,corner_radius,0]), aligned_edge=UP)
            upper_leg.rotate(upper_leg_angle, about_point=hip_joint.get_center())
            lower_leg.rotate(lower_leg_angle, about_point=hip_joint.get_center())
            lower_leg.shift(upper_leg[1].get_center() - lower_leg[0].get_center())
            
            legs = VGroup(hip_joint, upper_leg,  lower_leg)
            return legs
        
        def angle_arc(theta, line, line_vertical):
            global angle
            global arc_text
 
            if theta > 0:
                angle = Angle(line, line_vertical,quadrant=(1,1), other_angle=True, color=YELLOW, fill_opacity=0)
            elif theta < 0:
                angle = Angle(line, line_vertical, quadrant=(1,1), other_angle=False, color=YELLOW, fill_opacity=0)
            else:
                angle = VectorizedPoint().move_to(10 * RIGHT)
                arc_text = VectorizedPoint().move_to(10 * RIGHT)

            return angle

        def get_system(hinge_point, t, sys):
            theta = sys.theta_fcn(t)
            torso = get_torso(hinge_point, t, sys)
            legs = get_legs(hinge_point, t, sys)
            schaukel = get_schaukel(hinge_point, t, sys)
            #torso.move_to(schaukel[0].get_center(), aligned_edge=torso[3].get_center())
    
            torso.shift(schaukel[3].get_center() - torso[3].get_center())
            legs.shift(schaukel[0].get_center() - legs[0].get_center())
            hand = Dot(torso[7].get_center(), radius=0.1, fill_opacity = 1, color="#e0ac69")

            system = VGroup(torso, legs, schaukel, hand)
            system.rotate(theta, about_point=hinge_point)

            # Angle theta 
            angle = angle_arc(theta, chain, line_vertical)
            arc_text = Tex(r"$\theta$").scale(0.9).next_to(angle, DOWN)
            system.add(angle, arc_text)

            return system

        def get_graphs(t, sys):
            # 2. Create Axes and position them on the RIGHT
            # Graph 1 (Top Right)
            axes1 = Axes(
                x_range=[0, 11, 1],
                y_range=[-90*DEGREES, 90*DEGREES, 0.5],
                axis_config={"include_tip": True},
                tips=False,
                # x_length= 5,
            ).scale(0.45).to_edge(UP + RIGHT, buff=0.5)

            # Graph 2 (Bottom Right)
            axes2 = Axes(
                x_range=[0, 11, 1],
                y_range=[-90*DEGREES, 90*DEGREES, .3],
                axis_config={"include_tip": True},
                tips=False,
                # x_length= 5,
            ).scale(0.45).to_edge(DOWN + RIGHT, buff=0.5)

            # 3. Define LaTeX Labels
            # We use raw strings r"..." so LaTeX backslashes work correctly
            labels1 = axes1.get_axis_labels(
                x_label=MathTex(r"t"), 
                y_label=MathTex(r"\theta")
            )
            labels2 = axes2.get_axis_labels(
                x_label=MathTex(r"t"), 
                y_label=MathTex(r"\phi")
            )
            
            # 4. Static Function Plots
            func1 = axes1.plot(sys_par.theta_fcn, color=BLUE, x_range=[0, 10])
            func2 = axes2.plot(sys_par.phi_fcn, color=BLUE, x_range=[0, 10])

            # 5. Dynamic Dots using always_redraw
            # These will update their position based on the value of 't'
            dot1 = Dot(point=axes1.c2p(t, sys_par.theta_fcn(t)), color=YELLOW)
            dot2 = Dot(point=axes2.c2p(t, sys_par.phi_fcn(t)), color=YELLOW)

            return VGroup(axes1, axes2, func1, func2, labels1, labels2, dot1, dot2)

        # hinge_dot = always_redraw(lambda: get_dot(hinge_point_start, t_param.get_value()))
        # rect = always_redraw(lambda: rect_test(hinge_point_start, 0, t_param.get_value()))   
        # self.add(rect, hinge_dot)
        # schaukel = always_redraw(lambda: get_schaukel(hinge_point_start, t_param.get_value(), sys_par))   
        # torso = always_redraw(lambda: get_torso(hinge_point_start, t_param.get_value(), sys_par))
        system = always_redraw(lambda: get_system(hinge_point_start, t_param.get_value(), sys_par))
        graphs = always_redraw(lambda: get_graphs(t_param.get_value(), sys_par))
        #system = get_system(hinge_point_start, 0.8, sys_par)
        # torso = get_torso(hinge_point_start, 0, sys_par)
        # legs = get_legs(hinge_point_start, 0, sys_par)

        # self.add(schaukel, torso)
        self.add(line_vertical)
        self.add(system)
        self.add(graphs)

        self.play(t_param.animate.set_value(10), run_time=10, rate_func=linear)
