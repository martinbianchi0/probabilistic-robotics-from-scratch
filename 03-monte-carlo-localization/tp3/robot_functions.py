import numpy as np
import random
import copy


def normalize_angle(angle):
    """
    Normaliza un ángulo al rango [-pi, pi].

    Parámetros:
      - angle: Ángulo en radianes.

    Returns:
      - Ángulo normalizado.
    """
    return np.arctan2(np.sin(angle), np.cos(angle))


class particle():

    def __init__(self):
        self.x = (random.random() - 0.5) * 2
        self.y = (random.random() - 0.5) * 2
        self.orientation = random.uniform(-np.pi, np.pi)
        self.weight = 1.0

    def set(self, new_x, new_y, new_orientation):
        """
        Setea la posición y orientación de la partícula.

        Parámetros:
          - new_x: Nueva coordenada x.
          - new_y: Nueva coordenada y.
          - new_orientation: Nueva orientación.
        """
        self.x = float(new_x)
        self.y = float(new_y)
        self.orientation = float(new_orientation)

    def move_odom(self, odom, noise):
        """
        Mueve la partícula usando el modelo odométrico con ruido.

        Parámetros:
          - odom: Dict con 't', 'r1' y 'r2'.
          - noise: Lista [alpha1, alpha2, alpha3, alpha4].
        """
        dist = odom['t']
        delta_rot1 = odom['r1']
        delta_rot2 = odom['r2']

        alpha1, alpha2, alpha3, alpha4 = noise

        std_rot1 = np.sqrt(alpha1 * (delta_rot1 ** 2) + alpha2 * (dist ** 2))
        std_trans = np.sqrt(alpha3 * (dist ** 2) + alpha4 * (delta_rot1 ** 2 + delta_rot2 ** 2))
        std_rot2 = np.sqrt(alpha1 * (delta_rot2 ** 2) + alpha2 * (dist ** 2))

        delta_rot1_hat = delta_rot1 + np.random.normal(0.0, std_rot1)
        dist_hat = dist + np.random.normal(0.0, std_trans)
        delta_rot2_hat = delta_rot2 + np.random.normal(0.0, std_rot2)

        x_new = self.x + dist_hat * np.cos(self.orientation + delta_rot1_hat)
        y_new = self.y + dist_hat * np.sin(self.orientation + delta_rot1_hat)
        theta_new = normalize_angle(self.orientation + delta_rot1_hat + delta_rot2_hat)

        self.set(x_new, y_new, theta_new)

    def set_weight(self, weight):
        """
        Setea el peso de la partícula.

        Parámetros:
          - weight: Nuevo peso.
        """
        self.weight = float(weight)


class RobotFunctions:

    def __init__(self, num_particles=0):
        self.particles = []
        if num_particles != 0:
            self.num_particles = num_particles
            for _ in range(self.num_particles):
                self.particles.append(particle())
        else:
            self.num_particles = 0

    def get_weights(self):
        """
        Devuelve los pesos normalizados.

        Returns:
          - Array de pesos normalizados.
        """
        if self.num_particles == 0 or len(self.particles) == 0:
            return np.array([])

        weights = np.array([p.weight for p in self.particles], dtype=np.float64)
        total = np.sum(weights)

        if total <= 0 or not np.isfinite(total):
            return np.ones(len(weights), dtype=np.float64) / len(weights)

        return weights / total

    def get_particle_states(self):
        """
        Devuelve los estados [x, y, theta] de todas las partículas.

        Returns:
          - Array con estados de partículas.
        """
        if self.num_particles == 0:
            return np.array([])

        return np.array([[p.x, p.y, p.orientation] for p in self.particles], dtype=np.float64)

    def move_particles(self, deltas):
        """
        Mueve todas las partículas según la odometría.

        Parámetros:
          - deltas: Dict con deltas odométricos.
        """
        for part in self.particles:
            part.move_odom(deltas, [0.2, 0.2, 0.002, 0.002])

    def get_selected_state(self):
        """
        Estima el estado del robot a partir de la hipótesis dominante.

        En vez de promediar todo el cloud, se toma la partícula más probable
        y se promedia localmente con sus vecinas cercanas.

        Returns:
          - Lista [x, y, theta].
        """
        if self.num_particles == 0 or len(self.particles) == 0:
            return [0.0, 0.0, 0.0]

        states = self.get_particle_states()
        weights = self.get_weights()

        best_idx = np.argmax(weights)
        best_x = states[best_idx, 0]
        best_y = states[best_idx, 1]

        d2 = (states[:, 0] - best_x) ** 2 + (states[:, 1] - best_y) ** 2

        mask = d2 < (0.25 ** 2)
        if np.sum(mask) < 10:
            mask = d2 < (0.40 ** 2)
        if np.sum(mask) == 0:
            mask = np.ones(len(states), dtype=bool)

        local_states = states[mask]
        local_weights = weights[mask]

        total = np.sum(local_weights)
        if total <= 0 or not np.isfinite(total):
            local_weights = np.ones(len(local_weights), dtype=np.float64) / len(local_weights)
        else:
            local_weights = local_weights / total

        mean_x = np.sum(local_states[:, 0] * local_weights)
        mean_y = np.sum(local_states[:, 1] * local_weights)

        mean_cos = np.sum(np.cos(local_states[:, 2]) * local_weights)
        mean_sin = np.sum(np.sin(local_states[:, 2]) * local_weights)
        mean_theta = np.arctan2(mean_sin, mean_cos)

        return [float(mean_x), float(mean_y), float(mean_theta)]

    def update_particles(self, data, map_data, grid):
        """
        Actualiza pesos usando el LIDAR y luego resamplea.

        Parámetros:
          - data: LaserScan.
          - map_data: OccupancyGrid del mapa de likelihood.
          - grid: Mapa de likelihood como matriz numpy indexada como grid[y, x].
        """
        if self.num_particles == 0 or len(self.particles) == 0:
            return

        resolution = map_data.info.resolution
        origin_x = map_data.info.origin.position.x
        origin_y = map_data.info.origin.position.y
        height, width = grid.shape

        step = 8
        beam_indices = np.arange(0, len(data.ranges), step)
        ranges = np.array(data.ranges, dtype=np.float64)[beam_indices]
        angles = data.angle_min + beam_indices * data.angle_increment

        valid = np.isfinite(ranges) & (ranges >= data.range_min) & (ranges <= data.range_max)
        ranges = ranges[valid]
        angles = angles[valid]

        if len(ranges) == 0:
            return

        eps = 1e-4
        weights = []

        for p in self.particles:
            # Tomo el scan y lo roto 180° al procesarlo
            x_lidar = ranges * np.cos(angles)
            y_lidar = ranges * np.sin(angles)

            x_robot = -x_lidar
            y_robot = -y_lidar

            c = np.cos(p.orientation)
            s = np.sin(p.orientation)

            x_global = p.x + c * x_robot - s * y_robot
            y_global = p.y + s * x_robot + c * y_robot

            ix = np.floor((x_global - origin_x) / resolution).astype(int)
            iy = np.floor((y_global - origin_y) / resolution).astype(int)

            inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)

            if np.any(inside):
                vals = grid[iy[inside], ix[inside]].astype(np.float64) / 100.0
                mean_likelihood = np.mean(vals)
                inside_ratio = np.mean(inside.astype(np.float64))
                weight = (mean_likelihood + eps) * (inside_ratio + eps)
            else:
                weight = eps

            p.set_weight(weight)
            weights.append(weight)

        weights = np.array(weights, dtype=np.float64)
        total = np.sum(weights)

        if total <= 0 or not np.isfinite(total):
            weights = np.ones(len(self.particles), dtype=np.float64) / len(self.particles)
        else:
            weights /= total

        for p, w in zip(self.particles, weights):
            p.set_weight(w)

        indices = np.random.choice(
            np.arange(len(self.particles)),
            size=len(self.particles),
            replace=True,
            p=weights
        )

        new_particles = [copy.deepcopy(self.particles[i]) for i in indices]

        for p in new_particles:
            p.set_weight(1.0)

        self.particles = new_particles

    def scan_refererence(self, ranges, range_min, range_max, angle_min, angle_max, angle_increment, last_odom):
        """
        Convierte el scan a puntos globales usando la transformación
        robot -> global.

        Parámetros:
          - ranges: Rangos del láser.
          - range_min: Rango mínimo válido.
          - range_max: Rango máximo válido.
          - angle_min: Ángulo mínimo.
          - angle_max: Ángulo máximo.
          - angle_increment: Incremento angular.
          - last_odom: Pose [x, y, theta].

        Returns:
          - Array 2xN con puntos globales.
        """
        x_r, y_r, theta = last_odom

        ranges = np.array(ranges, dtype=np.float64)
        angles = angle_min + np.arange(len(ranges)) * angle_increment

        valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
        ranges = ranges[valid]
        angles = angles[valid]

        if len(ranges) == 0:
            return np.array([[], []], dtype=np.float64)

        # Tomo el scan y lo roto 180° al procesarlo
        x_lidar = ranges * np.cos(angles)
        y_lidar = ranges * np.sin(angles)

        x_robot = -x_lidar
        y_robot = -y_lidar

        c = np.cos(theta)
        s = np.sin(theta)

        x_global = x_r + c * x_robot - s * y_robot
        y_global = y_r + s * x_robot + c * y_robot

        return np.vstack((x_global, y_global))