#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Quaternion, PoseArray
from visualization_msgs.msg import Marker, MarkerArray

from scipy.spatial.transform import Rotation as R

from custom_msgs.msg import DeltaOdom


def normalize_angle(angle):
    """
    Normaliza un ángulo al rango [-pi, pi].

    Parámetros:
      - angle: Ángulo en radianes.

    Returns:
      - Ángulo equivalente dentro de [-pi, pi].
    """
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_to_quaternion(yaw):
    """
    Convierte un ángulo yaw a Quaternion.

    Parámetros:
      - yaw: Orientación en radianes.

    Returns:
      - Quaternion equivalente para ROS.
    """
    q = Quaternion()
    q.w = math.cos(yaw * 0.5)
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    return q


class Particle:
    """
    Representa una partícula de FastSLAM.

    Cada partícula guarda:
      - pose: posición estimada del robot [x, y, theta].
      - weight: peso de la partícula.
      - landmarks: mapa estimado de landmarks.
    """

    def __init__(self, pose=None, weight=1.0):
        self.pose = np.array([0.0, 0.0, 0.0], dtype=float) if pose is None else pose.astype(float)
        self.weight = float(weight)
        self.landmarks = {}

    def copy(self):
        """
        Copia profunda de la partícula.

        Returns:
          - Nueva partícula con pose, peso y landmarks copiados.
        """
        new_particle = Particle(self.pose.copy(), self.weight)

        for lm_id, data in self.landmarks.items():
            new_particle.landmarks[lm_id] = {
                "mu": data["mu"].copy(),
                "sigma": data["sigma"].copy(),
            }

        return new_particle


class FastSLAMNode(Node):
    """
    Nodo principal de FastSLAM.

    Escucha:
      - /odom: odometría real de simulación, solo para graficar referencia.
      - /calc_odom: odometría imperfecta, usada para calcular /delta.
      - /observed_landmarks: landmarks observados como rango y ángulo.

    Publica:
      - /delta: delta de odometría.
      - /real_robot_path: trayectoria real.
      - /calc_robot_path: trayectoria por odometría imperfecta.
      - /fastslam_robot_path: trayectoria estimada por FastSLAM.
      - /fastslam_landmarks: landmarks y covarianzas de la mejor partícula.
    """

    def __init__(self):
        super().__init__("fastslam")

        # Parámetros principales del filtro.
        self.num_particles = 80
        self.measurement_std_range = 0.05
        self.measurement_std_bearing = 0.05

        self.r_t = np.diag([
            self.measurement_std_range ** 2,
            self.measurement_std_bearing ** 2,
        ])

        self.particles = [
            Particle(weight=1.0 / self.num_particles)
            for _ in range(self.num_particles)
        ]

        self.last_odom = (0.0, 0.0, 0.0)
        self.read_odom = False

        # Suscripciones.
        self.subscription_odom = self.create_subscription(
            Odometry,
            "/calc_odom",
            self.odom_callback,
            10,
        )

        self.subscription_real_odom = self.create_subscription(
            Odometry,
            "/odom",
            self.real_odom_callback,
            10,
        )

        self.observed_landmarks_sub = self.create_subscription(
            PoseArray,
            "/observed_landmarks",
            self.observed_landmarks_callback,
            10,
        )

        # Publishers base.
        self.delta_pub = self.create_publisher(
            DeltaOdom,
            "/delta",
            10,
        )

        self.real_path_pub = self.create_publisher(Path, "/real_robot_path", 10)
        self.real_path_msg = Path()
        self.real_path_msg.header.frame_id = "map"

        self.calc_path_pub = self.create_publisher(Path, "/calc_robot_path", 10)
        self.calc_path_msg = Path()
        self.calc_path_msg.header.frame_id = "map"

        # Publishers de FastSLAM.
        self.fastslam_path_pub = self.create_publisher(Path, "/fastslam_robot_path", 10)
        self.fastslam_path_msg = Path()
        self.fastslam_path_msg.header.frame_id = "map"

        self.landmark_marker_pub = self.create_publisher(
            MarkerArray,
            "/fastslam_landmarks",
            10,
        )

        self.get_logger().info("FastSLAM iniciado. Esperando datos...")

    def real_odom_callback(self, data: Odometry):
        """
        Publica la trayectoria real del robot para comparar.
        """
        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = "map"
        pose_stamped.header.stamp = self.get_clock().now().to_msg()
        pose_stamped.pose = data.pose.pose

        self.real_path_msg.poses.append(pose_stamped)
        self.real_path_msg.header.stamp = self.get_clock().now().to_msg()
        self.real_path_pub.publish(self.real_path_msg)

    def odom_callback(self, data: Odometry):
        """
        Calcula el delta de odometría desde /calc_odom y propaga partículas.

        Si el robot está prácticamente quieto, no se aplica movimiento.
        Esto evita que las partículas se muevan solas por ruido.
        """
        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = "map"
        pose_stamped.header.stamp = self.get_clock().now().to_msg()
        pose_stamped.pose = data.pose.pose

        self.calc_path_msg.poses.append(pose_stamped)
        self.calc_path_msg.header.stamp = self.get_clock().now().to_msg()
        self.calc_path_pub.publish(self.calc_path_msg)

        x = data.pose.pose.position.x
        y = data.pose.pose.position.y

        q_w = data.pose.pose.orientation.w
        q_x = data.pose.pose.orientation.x
        q_y = data.pose.pose.orientation.y
        q_z = data.pose.pose.orientation.z

        current_rotation = R.from_quat([q_x, q_y, q_z, q_w])
        theta = current_rotation.as_euler("xyz", degrees=False)[2]

        if self.read_odom:
            dx = x - self.last_odom[0]
            dy = y - self.last_odom[1]
            delta_t = np.sqrt(dx ** 2 + dy ** 2)

            if delta_t > 1e-6:
                delta_rot1 = np.arctan2(dy, dx) - self.last_odom[2]
                delta_rot2 = theta - self.last_odom[2] - delta_rot1
            else:
                delta_rot1 = 0.0
                delta_rot2 = theta - self.last_odom[2]

            delta_rot1 = normalize_angle(delta_rot1)
            delta_rot2 = normalize_angle(delta_rot2)

            # Si no hubo movimiento real, no movemos partículas.
            # Esto evita que FastSLAM dibuje trayectoria antes de mover el robot.
            if delta_t > 1e-5 or abs(delta_rot1 + delta_rot2) > 1e-5:
                msg = DeltaOdom()
                msg.dr1 = float(delta_rot1)
                msg.dr2 = float(delta_rot2)
                msg.dt = float(delta_t)
                self.delta_pub.publish(msg)

                self.motion_update(delta_rot1, delta_rot2, delta_t)
                self.publish_fastslam_estimate()

        self.last_odom = (x, y, theta)

        if not self.read_odom:
            self.read_odom = True

    def motion_update(self, dr1, dr2, dt):
        """
        Propaga todas las partículas usando el modelo de movimiento.

        El ruido se escala con el movimiento real. Si el robot se mueve poco,
        el ruido también es chico. Esto evita derivas artificiales grandes.
        """
        rot_noise_std = 0.05 * (abs(dr1) + abs(dr2)) + 1e-4
        trans_noise_std = 0.05 * abs(dt) + 1e-4

        for particle in self.particles:
            noisy_dr1 = dr1 + np.random.normal(0.0, rot_noise_std)
            noisy_dr2 = dr2 + np.random.normal(0.0, rot_noise_std)
            noisy_dt = dt + np.random.normal(0.0, trans_noise_std)

            noisy_dt = max(0.0, noisy_dt)

            x, y, theta = particle.pose
            theta_motion = theta + noisy_dr1

            particle.pose[0] = x + noisy_dt * math.cos(theta_motion)
            particle.pose[1] = y + noisy_dt * math.sin(theta_motion)
            particle.pose[2] = normalize_angle(theta + noisy_dr1 + noisy_dr2)

    def get_mean_particle_pose(self):
        """
        Calcula una pose promedio de las partículas.

        Se usa para publicar una trayectoria estimada más estable.
        """
        weights = np.array([p.weight for p in self.particles], dtype=float)

        if np.sum(weights) <= 1e-15:
            weights = np.ones(len(self.particles)) / len(self.particles)
        else:
            weights = weights / np.sum(weights)

        xs = np.array([p.pose[0] for p in self.particles])
        ys = np.array([p.pose[1] for p in self.particles])

        sin_thetas = np.array([math.sin(p.pose[2]) for p in self.particles])
        cos_thetas = np.array([math.cos(p.pose[2]) for p in self.particles])

        mean_x = float(np.sum(weights * xs))
        mean_y = float(np.sum(weights * ys))
        mean_theta = math.atan2(
            float(np.sum(weights * sin_thetas)),
            float(np.sum(weights * cos_thetas)),
        )

        return np.array([mean_x, mean_y, mean_theta])

    def observed_landmarks_callback(self, msg: PoseArray):
        """
        Corrige landmarks y pesos de partículas con las observaciones recibidas.

        En cada pose de /observed_landmarks:
          - position.x es el rango.
          - position.z es el ángulo.
          - si x, y, z son 0, ese landmark no fue observado.
        """
        observed_any = False

        for lm_id, observed_pose in enumerate(msg.poses):
            if (
                observed_pose.position.x == 0.0
                and observed_pose.position.y == 0.0
                and observed_pose.position.z == 0.0
            ):
                continue

            measured_range = float(observed_pose.position.x)
            measured_bearing = normalize_angle(float(observed_pose.position.z))

            if measured_range <= 0.0:
                continue

            observed_any = True

            for particle in self.particles:
                self.update_particle_landmark(
                    particle,
                    lm_id,
                    measured_range,
                    measured_bearing,
                )

        if not observed_any:
            return

        self.normalize_weights()
        self.resample_particles()
        self.publish_fastslam_estimate()

    def update_particle_landmark(self, particle, lm_id, measured_range, measured_bearing):
        """
        Actualiza un landmark dentro de una partícula.

        Si el landmark es nuevo, se inicializa.
        Si ya existía, se corrige con un EKF local para ese landmark.
        """
        x, y, theta = particle.pose

        if lm_id not in particle.landmarks:
            global_bearing = theta + measured_bearing

            lm_x = x + measured_range * math.cos(global_bearing)
            lm_y = y + measured_range * math.sin(global_bearing)

            landmark_mu = np.array([lm_x, lm_y], dtype=float)

            g_z = np.array([
                [math.cos(global_bearing), -measured_range * math.sin(global_bearing)],
                [math.sin(global_bearing),  measured_range * math.cos(global_bearing)],
            ])

            landmark_sigma = g_z @ self.r_t @ g_z.T

            particle.landmarks[lm_id] = {
                "mu": landmark_mu,
                "sigma": landmark_sigma,
            }

            return

        landmark = particle.landmarks[lm_id]
        mu = landmark["mu"]
        sigma = landmark["sigma"]

        dx = mu[0] - x
        dy = mu[1] - y
        q = dx ** 2 + dy ** 2

        if q < 1e-9:
            return

        sqrt_q = math.sqrt(q)

        z_hat = np.array([
            sqrt_q,
            normalize_angle(math.atan2(dy, dx) - theta),
        ])

        h_t = np.array([
            [dx / sqrt_q, dy / sqrt_q],
            [-dy / q,     dx / q],
        ])

        z = np.array([
            measured_range,
            measured_bearing,
        ])

        innovation = z - z_hat
        innovation[1] = normalize_angle(innovation[1])

        s_t = h_t @ sigma @ h_t.T + self.r_t
        k_t = sigma @ h_t.T @ np.linalg.inv(s_t)

        new_mu = mu + k_t @ innovation
        new_sigma = (np.eye(2) - k_t @ h_t) @ sigma

        landmark["mu"] = new_mu
        landmark["sigma"] = 0.5 * (new_sigma + new_sigma.T)

        particle.weight *= self.measurement_likelihood(innovation, s_t)

    def measurement_likelihood(self, innovation, s_t):
        """
        Calcula qué tan probable fue una medición.

        Returns:
          - Densidad gaussiana de la innovación.
        """
        try:
            det_s = np.linalg.det(s_t)

            if det_s <= 1e-12:
                return 1e-12

            inv_s = np.linalg.inv(s_t)
            exponent = -0.5 * innovation.T @ inv_s @ innovation
            norm = 1.0 / (2.0 * math.pi * math.sqrt(det_s))

            return max(float(norm * math.exp(exponent)), 1e-12)
        except np.linalg.LinAlgError:
            return 1e-12

    def normalize_weights(self):
        """
        Normaliza los pesos de todas las partículas.
        """
        total_weight = sum(p.weight for p in self.particles)

        if total_weight <= 1e-15:
            uniform_weight = 1.0 / self.num_particles
            for particle in self.particles:
                particle.weight = uniform_weight
            return

        for particle in self.particles:
            particle.weight /= total_weight

    def resample_particles(self):
        """
        Re-muestrea partículas usando systematic resampling.
        """
        weights = np.array([p.weight for p in self.particles], dtype=float)
        weights /= np.sum(weights)

        cumulative_sum = np.cumsum(weights)
        cumulative_sum[-1] = 1.0

        step = 1.0 / self.num_particles
        start = np.random.uniform(0.0, step)
        positions = start + step * np.arange(self.num_particles)

        new_particles = []
        index = 0

        for position in positions:
            while position > cumulative_sum[index]:
                index += 1

            new_particle = self.particles[index].copy()
            new_particle.weight = 1.0 / self.num_particles
            new_particles.append(new_particle)

        self.particles = new_particles

    def get_best_particle(self):
        """
        Obtiene la partícula más probable.

        Returns:
          - Partícula con mayor peso.
        """
        return max(self.particles, key=lambda p: p.weight)

    def publish_fastslam_estimate(self):
        """
        Publica trayectoria estimada y landmarks de FastSLAM.

        La trayectoria usa el promedio de partículas.
        Los landmarks y covarianzas se toman de la mejor partícula.
        """
        estimated_pose = self.get_mean_particle_pose()
        best_particle = self.get_best_particle()

        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = "map"
        pose_stamped.header.stamp = self.get_clock().now().to_msg()
        pose_stamped.pose.position.x = float(estimated_pose[0])
        pose_stamped.pose.position.y = float(estimated_pose[1])
        pose_stamped.pose.position.z = 0.0
        pose_stamped.pose.orientation = yaw_to_quaternion(estimated_pose[2])

        self.fastslam_path_msg.poses.append(pose_stamped)
        self.fastslam_path_msg.header.stamp = self.get_clock().now().to_msg()
        self.fastslam_path_pub.publish(self.fastslam_path_msg)

        self.publish_landmark_markers(best_particle)
        
    def publish_landmark_markers(self, best_particle):
        """
        Publica landmarks y covarianzas como MarkerArray.
        """
        marker_array = MarkerArray()

        for lm_id, landmark in best_particle.landmarks.items():
            lm_mu = landmark["mu"]
            lm_sigma = landmark["sigma"]

            marker_array.markers.append(
                self.make_landmark_marker(lm_id * 2, lm_mu[0], lm_mu[1])
            )

            marker_array.markers.append(
                self.make_covariance_marker(lm_id * 2 + 1, lm_mu[0], lm_mu[1], lm_sigma)
            )

        self.landmark_marker_pub.publish(marker_array)

    def make_landmark_marker(self, idx, x, y):
        """
        Crea un marker esférico para un landmark.
        """
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.id = int(idx)
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        marker.pose.position.x = float(x)
        marker.pose.position.y = float(y)
        marker.pose.position.z = 0.0

        marker.scale.x = 0.10
        marker.scale.y = 0.10
        marker.scale.z = 0.10

        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        return marker

    def make_covariance_marker(self, idx, x, y, cov):
        """
        Crea una elipse para visualizar la covarianza de un landmark.
        """
        vals, vecs = np.linalg.eigh(cov)

        vals = np.maximum(vals, 1e-8)

        order = vals.argsort()[::-1]
        vals = vals[order]
        vecs = vecs[:, order]

        angle = math.atan2(vecs[1, 0], vecs[0, 0])

        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.id = int(idx)
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD

        marker.pose.position.x = float(x)
        marker.pose.position.y = float(y)
        marker.pose.position.z = 0.0
        marker.pose.orientation = yaw_to_quaternion(angle)

        # Escala exagerada para que se vea en RViz.
        marker.scale.x = float(30.0 * 2.0 * math.sqrt(vals[0]))
        marker.scale.y = float(30.0 * 2.0 * math.sqrt(vals[1]))
        marker.scale.z = 0.01

        marker.color.r = 0.0
        marker.color.g = 0.0
        marker.color.b = 1.0
        marker.color.a = 0.30

        return marker


def main(args=None):
    rclpy.init(args=args)
    node = FastSLAMNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()