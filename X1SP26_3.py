# Claude (Anthropic) helped write this code
# region imports
from scipy.integrate import solve_ivp
from math import sin
import math
import numpy as np
from matplotlib import pyplot as plt
# endregion

# region class definitions
class circuit():
    def __init__(self, R=10, L=20, C=0.05, A=20, w=20, p=0):
        """
        Constructor for the RLC circuit object.
        Models the circuit: v(t) drives an inductor L in series with a parallel combination
        of resistor R and capacitor C.
        :param R: resistance in Ohms (Ω)
        :param L: inductance in Henries (H)
        :param C: capacitance in Farads (F)
        :param A: amplitude of voltage source v(t) in Volts (V)
        :param w: angular frequency of voltage source in rad/s
        :param p: phase angle of voltage source in radians
        """
        # region attributes
        self.R = R
        self.L = L
        self.C = C
        self.A = A
        self.w = w
        self.p = p
        self.t = None       # time array from simulation
        self.i1 = None      # inductor current (state variable 1)
        self.i2 = None      # resistor current (state variable 2)
        self.vc = None      # voltage across capacitor (state variable 3)
        # endregion

    # region methods
    def ode_system(self, t, X):
        """
        ODE system callback for solve_ivp().
        State variables: X = [i1, vc]
          i1 = total (inductor) current
          vc = voltage across capacitor C
        From KVL and KCL:
          v(t) = L * di1/dt + vc         =>  di1/dt = (v(t) - vc) / L
          i2 (through R) = vc / R
          i_C = i1 - i2 = C * dvc/dt    =>  dvc/dt = (i1 - vc/R) / C
        :param t: current time (s)
        :param X: current state [i1, vc]
        :return: list of derivatives [di1/dt, dvc/dt]
        """
        i1 = X[0]
        vc = X[1]
        v_t = self.A * sin(self.w * t + self.p)    # source voltage at time t
        di1_dt = (v_t - vc) / self.L               # KVL around outer loop
        dvc_dt = (i1 - vc / self.R) / self.C       # KCL at capacitor node
        return [di1_dt, dvc_dt]

    def simulate(self, t=10, pts=500):
        """
        Simulates the transient behavior of the RLC circuit using solve_ivp (RK45).
        :param t: total simulation time in seconds (default 10)
        :param pts: number of time points (default 500)
        :return: nothing; stores results in self.t, self.i1, self.i2, self.vc
        """
        t_span = (0, t)
        t_eval = np.linspace(0, t, pts)
        X0 = [0.0, 0.0]    # initial conditions: i1(0)=0, vc(0)=0

        sol = solve_ivp(self.ode_system, t_span, X0, t_eval=t_eval, method='RK45')

        self.t  = sol.t
        self.i1 = sol.y[0]
        self.vc = sol.y[1]
        self.i2 = self.vc / self.R   # i2 = vc / R  (current through resistor)

    def doPlot(self, ax=None):
        """
        Plots i1(t), i2(t) on left y-axis and vc(t) on right y-axis.
        Matches required formatting: dual y-axes, proper labels, legend, title.
        :param ax: matplotlib Axes object (optional). If None, creates a new figure.
        """
        if ax is None:
            fig, ax = plt.subplots()
            QTPlotting = False  # CLI mode — show the plot
        else:
            QTPlotting = True
            fig = ax.get_figure()

        # region plot i1 and i2 on left axis
        line1, = ax.plot(self.t, self.i1, '-',  color='black', label=r'$i_1(t)$')
        line2, = ax.plot(self.t, self.i2, '--', color='black', label=r'$i_2(t)$')
        ax.set_xlabel('t (s)')
        ax.set_ylabel(r'$i_1, i_2$ (A)')
        ax.tick_params(axis='y', direction='in', left=True, right=False)
        ax.tick_params(axis='x', direction='in')
        # endregion

        # region plot vc on right axis
        ax2 = ax.twinx()
        line3, = ax2.plot(self.t, self.vc, ':', color='black', label=r'$v_c(t)$')
        ax2.set_ylabel(r'$V_c(t)$ (V)')
        ax2.tick_params(axis='y', direction='in', left=False, right=True)
        # endregion

        # region legend (combine handles from both axes)
        lines = [line1, line2, line3]
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='upper right')
        # endregion

        ax.set_title(f'RLC Circuit: R={self.R}Ω, L={self.L}H, C={self.C}F, '
                     f'v(t)={self.A}·sin({self.w}·t+{self.p})')

        if not QTPlotting:
            plt.tight_layout()
            plt.show()
    # endregion

# endregion

# region function definitions

def get_float_input(prompt, default):
    """
    Solicits a float from the user with a default fallback.
    :param prompt: text prompt to display
    :param default: default value used if user presses Enter
    :return: float
    """
    val = input(f"  {prompt} [{default}]: ")
    return float(val) if val.strip() != "" else default

def main():
    """
    Main function for Exam 1, Problem 3 (SP2026).
    Creates a circuit object with default values, simulates and plots.
    Allows user to update parameters and re-simulate in a loop.
    Default: R=10Ω, L=20H, C=0.05F, v(t)=20·sin(20·t+0)
    """
    goAgain = True
    # region create circuit with default values
    Circuit = circuit(R=10, L=20, C=0.05, A=20, w=20, p=0)
    # endregion

    while goAgain:
        # region solicit user input for circuit parameters
        print("\nEnter circuit parameters (press Enter to keep current value):")
        Circuit.R = get_float_input(f"R (Ω)", Circuit.R)
        Circuit.L = get_float_input(f"L (H)", Circuit.L)
        Circuit.C = get_float_input(f"C (F)", Circuit.C)
        Circuit.A = get_float_input(f"Amplitude A (V)", Circuit.A)
        Circuit.w = get_float_input(f"Frequency w (rad/s)", Circuit.w)
        Circuit.p = get_float_input(f"Phase p (rad)", Circuit.p)
        # endregion

        Circuit.simulate(t=10, pts=500)
        Circuit.doPlot()

        # region ask user if they want to run again
        again = input("\nWould you like to change the parameters and simulate again? (Y/N): ")
        goAgain = again.strip().upper() == 'Y'
        # endregion

# endregion

# region function calls
if __name__ == "__main__":
    main()
# endregion
