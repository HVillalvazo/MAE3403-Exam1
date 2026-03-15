# Claude (Anthropic) helped write this code
# region imports
from scipy.integrate import solve_ivp, quad
from math import sin
import numpy as np
from matplotlib import pyplot as plt
# endregion

# region function definitions

def S(x):
    """
    Computes the Fresnel-type integral S(x) = integral from 0 to x of sin(t^2) dt
    using scipy.integrate.quad for numerical integration.
    :param x: upper limit of integration
    :return: S(x) as a float
    """
    s = quad(lambda t: sin(t**2), 0, x)  # numerically integrate sin(t^2) from 0 to x
    return s[0]

def Exact(x):
    """
    Computes the exact solution of the IVP at a given x.
    Exact solution: y = 1 / (2.5 - S(x)) + 0.01*x^2
    :param x: evaluation point
    :return: exact y value at x
    """
    return 1.0 / (2.5 - S(x)) + 0.01 * x**2  # exact solution for i.v.p. at x

def ODE_System(x, y):
    """
    Defines the ODE system (state form) for the IVP:
    y' = (y - 0.01*x^2)^2 * sin(x^2) + 0.02*x,  y(0) = 0.4
    :param x: independent variable
    :param y: list of state variables [Y]
    :return: list of derivatives [Ydot]
    """
    Y = y[0]                                            # rename first state variable into convenient name
    Ydot = (Y - 0.01*x**2)**2 * sin(x**2) + 0.02*x    # calculate derivatives of state variable(s)
    return [Ydot]

def PlotResults(*args):
    """
    Produces the required plot of numerical vs. exact solution for the IVP.
    Plot requirements:
      - Exact: solid line; Numerical: upward-facing triangles ('^') at h=0.2 points
      - x-axis: 0.0 to 6.0, labeled 'x', inward ticks top and bottom
      - y-axis: 0.0 to 1.0, labeled 'y', inward ticks left and right
      - Legend: 'Exact' and 'Numerical'
      - Axis tick labels formatted with one decimal place
      - Title: IVP: y' = (y - 0.01x^2)^2*sin(x^2) + 0.02x, y(0) = 0.4
    :param args: (xRange_Num, y_Num, xRange_Xct, y_Xct)
    """
    xRange_Num, y_Num, xRange_Xct, y_Xct = args  # unpack args containing plottable arrays

    fig, ax = plt.subplots()

    # plot exact solution as solid line
    ax.plot(xRange_Xct, y_Xct, '-', label='Exact')
    # plot numerical solution as upward-facing triangles
    ax.plot(xRange_Num, y_Num, '^', label='Numerical')

    # x-axis formatting
    ax.set_xlim(0.0, 6.0)
    ax.set_xlabel('x')
    ax.xaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    ax.tick_params(axis='x', direction='in', top=True, bottom=True)

    # y-axis formatting
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel('y')
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    ax.tick_params(axis='y', direction='in', left=True, right=True)

    # legend and title
    ax.legend(labels=['Exact', 'Numerical'])
    ax.set_title(r"IVP: $y' = (y - 0.01x^2)^2sin(x^2) + 0.02x,\ y(0) = 0.4$")

    plt.tight_layout()
    plt.show()

def main():
    """
    This function solves the initial value problem of problem 2 of exam 1, Spring 2026.
    y' = (y - 0.01*x^2)^2 * sin(x^2) + 0.02*x
    y(0) = 0.4
    The exact solution is: y = 1/(2.5 - S(x)) + 0.01*x^2
    where S(x) = integral from 0 to x of sin(t^2) dt  (Fresnel integral, computed with quad)
    It then plots the numerical solution (triangles) and the exact solution (solid line)
    according to the formatting criteria.
    """
    xRange = np.arange(0, 5.2, 0.2)            # numpy array for x range at h=0.2 increments
    xRange_xct = np.linspace(0, 5, 500)        # finer x range for smooth exact solution curve
    Y0 = [0.4]                                  # initial condition y(0) = 0.4

    sln = solve_ivp(ODE_System, [0, 5], Y0, t_eval=xRange)         # solve IVP with default RK45
    xctSln = np.array([Exact(x) for x in xRange_xct])              # exact solution array

    PlotResults(xRange, sln.y[0], xRange_xct, xctSln)              # produce required plot

# endregion

# region function calls
if __name__ == "__main__":
    main()
# endregion
