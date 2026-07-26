import numpy as np


class RobotFunctions:
    def __init__(self):
        pass

    def wrap_angle(self, angle):
        """
        Lleva un ángulo al intervalo [-pi, pi].

        Parámetros:
          - angle: Ángulo en radianes.

        Returns:
          - Ángulo normalizado.
        """
        return np.arctan2(np.sin(angle), np.cos(angle))

    def sample_normal_box_muller(self, mu, var):
        """
        Genera una muestra de una normal N(mu, var) usando Box-Muller.

        Parámetros:
          - mu: Media.
          - var: Varianza.

        Returns:
          - Una muestra escalar de la distribución pedida.
        """
        if var <= 0:
            return float(mu)

        u1 = np.random.uniform(0.0, 1.0)
        u2 = np.random.uniform(0.0, 1.0)

        # Evita log(0)
        u2 = max(u2, np.finfo(float).tiny)

        z = np.cos(2.0 * np.pi * u1) * np.sqrt(-2.0 * np.log(u2))

        return float(mu + np.sqrt(var) * z)

    def odometry_motion_model(self, xt, ut, alpha):
        """
        Aplica un modelo de movimiento basado en odometría con ruido.

        Parámetros:
          - xt: Estado actual [x, y, theta].
          - ut: Movimiento [delta_r1, delta_t, delta_r2].
          - alpha: Parámetros de ruido [alpha1, alpha2, alpha3, alpha4].

        Returns:
          - Nuevo estado [x_new, y_new, theta_new].
        """
        x, y, theta = xt
        delta_r1, delta_t, delta_r2 = ut
        alpha1, alpha2, alpha3, alpha4 = alpha

        # Varianzas del ruido
        var_r1 = alpha1 * (delta_r1 ** 2) + alpha2 * (delta_t ** 2)
        var_t = alpha3 * (delta_t ** 2) + alpha4 * ((delta_r1 ** 2) + (delta_r2 ** 2))
        var_r2 = alpha1 * (delta_r2 ** 2) + alpha2 * (delta_t ** 2)

        # Ruido gaussiano
        noise_r1 = self.sample_normal_box_muller(0.0, var_r1)
        noise_t = self.sample_normal_box_muller(0.0, var_t)
        noise_r2 = self.sample_normal_box_muller(0.0, var_r2)

        # Movimiento ruidoso
        delta_r1_hat = delta_r1 - noise_r1
        delta_t_hat = delta_t - noise_t
        delta_r2_hat = delta_r2 - noise_r2

        # Nueva pose
        x_new = x + delta_t_hat * np.cos(theta + delta_r1_hat)
        y_new = y + delta_t_hat * np.sin(theta + delta_r1_hat)
        theta_new = self.wrap_angle(theta + delta_r1_hat + delta_r2_hat)

        return np.array([x_new, y_new, theta_new], dtype=float)