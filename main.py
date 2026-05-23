import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


"""

Solver Navier Stokes equations using Finite Differences, 

Momentum: ∂u/∂t + (u ⋅ ∇) u = − 1/ρ ∇p + ν ∇²u + f

Incompressibility: ∇ ⋅ u = 0n

u:  Velocity (2d vector)
p:  Pressure
f:  Forcing (here =0)
ν:  Kinematic Viscosity
ρ:  Density
t:  Time
∇:  Nabla operator (defining nonlinear convection, gradient and divergence)
∇²: Laplace Operator

"""

def central_difference_x(f):
    diff = np.zeros_like(f)
    diff[1:-1, 1:-1] = (
        f[1:-1, 2:] - 
        f[1:-1, 0:-2]
    ) / (
        2 * element_length
    )
    return diff


def central_difference_y(f):
    diff = np.zeros_like(f)
    diff[1:-1, 1:-1] = (
        f[2:, 1:-1] - 
        f[0:-2, 1:-1]
    ) / (
     2 * element_length   
    )
    return diff


def laplace(f):
    diff = np.zeros_like(f)
    diff[1:-1, 1:-1] = (
        f[1:-1, 0:-2] + f[0:-2, 1:-1]
        - 4 * f[1:-1, 1:-1] + f[1:-1, 2: ] + f[2: , 1:-1]
    ) / (
        element_length**2
    )
    return diff


if __name__ == "__main__":
    N_POINTS = 41
    DOMAIN_SIZE = 1.0
    N_ITERATIONS = 500
    TIME_STEP_LENGTH = 0.001
    KINEMATIC_VISCOCITY = 0.1
    DENSITY = 1.0
    HORIZONTAL_VELOCITY_TOP = 1.0

    N_PRESSURE_POISSON_ITERATIONS = 50
    STABILITY_SAFETY_FACTOR = 0.5

    element_length = DOMAIN_SIZE / (N_POINTS - 1)
    x = np.linspace(0.0, DOMAIN_SIZE, N_POINTS)
    y = np.linspace(0.0, DOMAIN_SIZE, N_POINTS)

    X, Y = np.meshgrid(x, y)

    u_prev = np.zeros_like(X)
    v_prev = np.zeros_like(X)
    p_prev = np.zeros_like(X)

    maximum_possible_time_step_length = (
        0.5 * element_length**2 / KINEMATIC_VISCOCITY
    )

    if TIME_STEP_LENGTH > STABILITY_SAFETY_FACTOR * maximum_possible_time_step_length:
        raise RuntimeError("Stability is not guarenteed")
    

    for _ in tqdm(range(N_ITERATIONS)):
        d_u_prev__d_x = central_difference_x(u_prev)
        d_u_prev__d_y = central_difference_y(u_prev)
        d_v_prev__d_x = central_difference_x(v_prev)
        d_v_prev__d_y = central_difference_y(v_prev)
        laplace__u_prev = laplace(u_prev)
        laplace__v_prev = laplace(v_prev)

        u_tent = (
            u_prev + TIME_STEP_LENGTH * (
                -(
                    u_prev * d_u_prev__d_x + v_prev * d_u_prev__d_y
                )
                + KINEMATIC_VISCOCITY * laplace__u_prev
            )
        )

        v_tent = (
            v_prev + TIME_STEP_LENGTH * (
                -(
                    u_prev * d_v_prev__d_x + v_prev * d_v_prev__d_y
                )
                + KINEMATIC_VISCOCITY * laplace__v_prev
            )
        )

        u_tent[0, :] = 0.0
        u_tent[:, 0] = 0.0
        u_tent[:, -1] = 0.0
        u_tent[-1, :] = HORIZONTAL_VELOCITY_TOP
        v_tent[0, :] = 0.0
        v_tent[:, 0] = 0.0
        v_tent[:, -1] = 0.0
        v_tent[-1, :] = 0.0

        d_u_tent__d_x = central_difference_x(u_tent)
        d_v_tent__d_y = central_difference_y(v_tent)

        rhs = (
            DENSITY / TIME_STEP_LENGTH
            * (d_u_tent__d_x + d_v_tent__d_y)
        )

        p_next = np.copy(p_prev)
        for _ in range(N_PRESSURE_POISSON_ITERATIONS):
            p_next[1:-1, 1:-1] = 1/4 * (
                p_next[1:-1, 0:-2]
                + p_next[0:-2, 1:-1]
                + p_next[1:-1, 2:]
                + p_next[2:, 1:-1]
                - element_length**2 * rhs[1:-1, 1:-1]
            )

            p_next[:, -1] = p_next[:, -2]
            p_next[0, :] = p_next[1, :]
            p_next[:, 0] = p_next[:, 1]
            p_next[-1, :] = 0.0

        d_p_next__d_x = central_difference_x(p_next)
        d_p_next__d_y = central_difference_y(p_next)

        u_next = (
            u_tent - TIME_STEP_LENGTH / DENSITY * d_p_next__d_x
        )

        v_next = (
            v_tent - TIME_STEP_LENGTH / DENSITY * d_p_next__d_y
        )

        u_next[0, :] = 0.0
        u_next[:, 0] = 0.0
        u_next[:, -1] = 0.0
        u_next[-1, :] = HORIZONTAL_VELOCITY_TOP
        v_next[0, :] = 0.0
        v_next[:, 0] = 0.0
        v_next[:, -1] = 0.0
        v_next[-1, :] = 0.0

        u_prev = u_next
        v_prev = v_next
        p_prev = p_next

    plt.style.use("dark_background")
    plt.figure()
    plt.contourf(X[::2, ::2], Y[::2, ::2], p_next[::2, ::2], cmap="coolwarm")
    plt.colorbar()

    plt.quiver(X[::2, ::2], Y[::2, ::2], u_next[::2, ::2], v_next[::2, ::2], color="black")
    # plt.streamplot(X[::2, ::2], Y[::2, ::2], u_next[::2, ::2], v_next[::2, ::2], color="black")
    plt.xlim((0, 1))
    plt.ylim((0, 1))
    plt.show()

