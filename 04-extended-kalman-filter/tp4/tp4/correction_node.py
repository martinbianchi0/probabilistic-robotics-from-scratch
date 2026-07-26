#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseArray
from custom_msgs.msg import Belief


def normalize_angle(angle):
    """
    Normaliza un ángulo al rango [-pi, pi].

    Parámetros:
      - angle: Ángulo en radianes.

    Returns:
      - Ángulo equivalente dentro de [-pi, pi].
    """
    return math.atan2(math.sin(angle), math.cos(angle))


class EKFCorrectionNode(Node):
    """
    Nodo de corrección EKF.

    Escucha:
      - /belief: belief actual del robot.
      - /landmarks: posiciones globales de los landmarks.
      - /observed_landmarks: mediciones relativas de landmarks vistos.

    Publica:
      - /belief: belief corregido usando las mediciones.
    """

    def __init__(self):
        super().__init__("ekf_correction_node")

        self.mu = None
        self.sigma = None
        self.has_belief = False

        self.landmarks = None
        self.has_landmarks = False

        self.warned_no_belief = False
        self.warned_no_landmarks = False

        # Ruido de medición: rango y ángulo.
        self.r_t = np.diag([0.05 ** 2, 0.05 ** 2])

        self.belief_sub = self.create_subscription(
            Belief,
            "/belief",
            self.belief_callback,
            10,
        )

        self.landmarks_sub = self.create_subscription(
            PoseArray,
            "/landmarks",
            self.landmarks_callback,
            10,
        )

        self.observed_landmarks_sub = self.create_subscription(
            PoseArray,
            "/observed_landmarks",
            self.observed_landmarks_callback,
            10,
        )

        self.belief_pub = self.create_publisher(
            Belief,
            "/belief",
            10,
        )

        self.get_logger().info("Nodo de corrección EKF iniciado. Esperando belief y landmarks...")

    def belief_callback(self, msg):
        """
        Guarda el último belief recibido.

        Este belief puede venir del nodo base, del nodo de predicción
        o de una corrección previa.
        """
        self.mu = np.array([
            msg.mu.x,
            msg.mu.y,
            normalize_angle(msg.mu.theta),
        ], dtype=float)

        self.sigma = np.array(msg.covariance, dtype=float).reshape((3, 3))

        if not self.has_belief:
            self.has_belief = True
            self.get_logger().info("Belief recibido. La corrección ya puede usarlo.")

    def landmarks_callback(self, msg):
        """
        Guarda las posiciones globales de los landmarks.

        Cada landmark viene como Pose dentro de un PoseArray.
        Se usa position.x e position.y como coordenadas en mapa.
        """
        self.landmarks = msg.poses
        self.has_landmarks = True
        self.get_logger().info(f"Landmarks recibidos: {len(self.landmarks)}")

    def observed_landmarks_callback(self, msg):
        """
        Aplica corrección EKF usando landmarks observados.

        En /observed_landmarks:
          - position.x: rango observado.
          - position.z: ángulo observado.
          - si x, y, z son 0, el landmark no fue observado.
        """
        if not self.has_belief:
            if not self.warned_no_belief:
                self.get_logger().warn("Llegaron observaciones, pero todavía no hay belief. Se ignoran.")
                self.warned_no_belief = True
            return

        if not self.has_landmarks:
            if not self.warned_no_landmarks:
                self.get_logger().warn("Llegaron observaciones, pero todavía no hay landmarks. Se ignoran.")
                self.warned_no_landmarks = True
            return

        n = min(len(self.landmarks), len(msg.poses))

        corrected = False

        for i in range(n):
            observed_pose = msg.poses[i]

            range_obs = observed_pose.position.x
            angle_obs = observed_pose.position.z

            # Si está todo en cero, la consigna lo define como landmark no detectado.
            if (
                observed_pose.position.x == 0.0
                and observed_pose.position.y == 0.0
                and observed_pose.position.z == 0.0
            ):
                continue

            landmark_pose = self.landmarks[i]
            lx = landmark_pose.position.x
            ly = landmark_pose.position.y

            self.correction_step(range_obs, angle_obs, lx, ly)
            corrected = True

        if corrected:
            self.publish_belief()

    def correction_step(self, range_obs, angle_obs, lx, ly):
        """
        Ejecuta un paso de corrección EKF para un landmark.

        Parámetros:
          - range_obs: Distancia medida al landmark.
          - angle_obs: Ángulo medido al landmark.
          - lx, ly: Posición global del landmark.
        """
        x = self.mu[0]
        y = self.mu[1]
        theta = self.mu[2]

        dx = lx - x
        dy = ly - y

        q = dx ** 2 + dy ** 2

        # Evita dividir por cero si el robot queda prácticamente arriba del landmark.
        if q < 1e-9:
            return

        sqrt_q = math.sqrt(q)

        z = np.array([
            range_obs,
            normalize_angle(angle_obs),
        ])

        z_hat = np.array([
            sqrt_q,
            normalize_angle(math.atan2(dy, dx) - theta),
        ])

        h_t = np.array([
            [-dx / sqrt_q, -dy / sqrt_q, 0.0],
            [ dy / q,      -dx / q,     -1.0],
        ])

        innovation = z - z_hat
        innovation[1] = normalize_angle(innovation[1])

        s_t = h_t @ self.sigma @ h_t.T + self.r_t
        k_t = self.sigma @ h_t.T @ np.linalg.inv(s_t)

        self.mu = self.mu + k_t @ innovation
        self.mu[2] = normalize_angle(self.mu[2])

        identity = np.eye(3)
        self.sigma = (identity - k_t @ h_t) @ self.sigma

        # Mantiene la matriz simétrica, evitando errores numéricos chicos.
        self.sigma = 0.5 * (self.sigma + self.sigma.T)

    def publish_belief(self):
        """
        Publica el belief corregido en /belief.
        """
        msg = Belief()

        msg.mu.x = float(self.mu[0])
        msg.mu.y = float(self.mu[1])
        msg.mu.theta = float(normalize_angle(self.mu[2]))

        msg.covariance = self.sigma.reshape(-1).tolist()

        self.belief_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    node = EKFCorrectionNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()