# Claude (Anthropic) helped write this code
# region imports
import numpy as np
# endregion

# region function definitions

def f(x, y, yprime):
    """
    Defines the right-hand side of the 2nd order ODE converted to state form.
    ODE: y'' - y = x  =>  y'' = y + x
    :param x: independent variable
    :param y: current value of y (state variable 1)
    :param yprime: current value of y' (state variable 2)
    :return: (dy/dx, dy'/dx) = (y', y + x)
    """
    return yprime, y + x  # derivatives of both state variables

def improved_euler_step(x, y, yp, h):
    """
    Performs one step of the Improved Euler (Heun's) method for a 2nd order ODE
    expressed as a system: y1' = y2, y2' = y1 + x.
    :param x: current x value
    :param y: current y value
    :param yp: current y' value
    :param h: step size
    :return: (y_new, yp_new) after one step of size h
    """
    # predictor (Euler step)
    k1_y, k1_yp = f(x, y, yp)
    y_pred  = y  + h * k1_y
    yp_pred = yp + h * k1_yp

    # corrector (use derivative at predicted point)
    k2_y, k2_yp = f(x + h, y_pred, yp_pred)

    # corrected values
    y_new  = y  + h * (k1_y  + k2_y)  / 2.0
    yp_new = yp + h * (k1_yp + k2_yp) / 2.0
    return y_new, yp_new

def runge_kutta_step(x, y, yp, h):
    """
    Performs one step of the classic 4th-order Runge-Kutta (RK4) method
    for a 2nd order ODE expressed as a system: y1' = y2, y2' = y1 + x.
    :param x: current x value
    :param y: current y value
    :param yp: current y' value
    :param h: step size
    :return: (y_new, yp_new) after one step of size h
    """
    k1_y,  k1_yp = f(x,         y,              yp)
    k2_y,  k2_yp = f(x + h/2,   y + h*k1_y/2,  yp + h*k1_yp/2)
    k3_y,  k3_yp = f(x + h/2,   y + h*k2_y/2,  yp + h*k2_yp/2)
    k4_y,  k4_yp = f(x + h,     y + h*k3_y,    yp + h*k3_yp)

    y_new  = y  + (h/6) * (k1_y  + 2*k2_y  + 2*k3_y  + k4_y)
    yp_new = yp + (h/6) * (k1_yp + 2*k2_yp + 2*k3_yp + k4_yp)
    return y_new, yp_new

def march_to_x(x_target, y0, yp0, h, method='euler'):
    """
    Marches from x=0 to x_target using the specified numerical method, stepping by h.
    :param x_target: target x value
    :param y0: initial value of y at x=0
    :param yp0: initial value of y' at x=0
    :param h: step size
    :param method: 'euler' for Improved Euler, 'rk4' for Runge-Kutta 4
    :return: (y, yp) at x_target
    """
    x = 0.0
    y  = y0
    yp = yp0
    n_steps = round(x_target / h)

    for _ in range(n_steps):
        if method == 'euler':
            y, yp = improved_euler_step(x, y, yp, h)
        else:
            y, yp = runge_kutta_step(x, y, yp, h)
        x += h
    return y, yp

def exact_solution(x, y0, yp0):
    """
    Exact solution to y'' - y = x with arbitrary initial conditions.
    General solution: y = -x + C1*cosh(x) + C2*sinh(x)
    y(0) = C1 = y0  + 0  => C1 = y0
    y'(0) = C2 - 1 = yp0 => C2 = yp0 + 1
    :param x: evaluation point
    :param y0: y(0)
    :param yp0: y'(0)
    :return: (y, y') at x
    """
    C1 = y0
    C2 = yp0 + 1.0
    y_exact  = -x + C1 * np.cosh(x) + C2 * np.sinh(x)
    yp_exact = -1 + C1 * np.sinh(x) + C2 * np.cosh(x)
    return y_exact, yp_exact

def get_float_input(prompt):
    """
    Solicits a float from the user.
    :param prompt: display string
    :return: float
    """
    return float(input(prompt))

def main():
    """
    Main function for Exam 1, Problem 4 (SP2026).
    Implements Improved Euler and Runge-Kutta (RK4) methods to solve:
    y'' - y = x,  with user-specified initial conditions y(0) and y'(0).
    Allows the user to evaluate at multiple x values until they choose to stop.
    """
    print("For the initial value problem y'' - y = x")

    # region solicit initial conditions and step size
    y0  = get_float_input("Enter the value of y at x=0: ")
    yp0 = get_float_input("Enter the value of y' at x=0: ")
    h   = get_float_input("Enter the step size for the numerical solution: ")
    # endregion

    goAgain = True
    while goAgain:
        # region solicit target x
        x_target = get_float_input("At what value of x do you want to know y and y'? ")
        # endregion

        # region compute numerical solutions
        y_eu,  yp_eu  = march_to_x(x_target, y0, yp0, h, method='euler')
        y_rk4, yp_rk4 = march_to_x(x_target, y0, yp0, h, method='rk4')
        # endregion

        # region output results
        print(f"\nAt x={x_target:.3f}")
        print(f"For the improved Euler method: y={y_eu:.3f}, and y'={yp_eu:.3f}")
        print(f"For the Runge-Kutta method: y={y_rk4:.3f}, and y'={yp_rk4:.3f}")
        # endregion

        # region ask user to continue or stop
        again = input("\nDo you want to compute at a different x? (Y/N): ")
        goAgain = again.strip().upper() == 'Y'
        # endregion

# endregion

# region function calls
if __name__ == "__main__":
    main()
# endregion
