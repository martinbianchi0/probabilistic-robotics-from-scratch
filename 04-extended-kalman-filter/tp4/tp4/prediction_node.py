#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node

from custom_msgs.msg import Belief, DeltaOdom


def normalize_angle(angle):
    """
    Normaliza un ángulo al rango [-pi, pi].

    Parámetros:
      - angle: Ángulo en radianes.

    Returns:
      - Ángulo equivalente dentro de [-pi, pi].
    """
    return math.atan2(math.sin(angle), math.cos(angle))


class EKFPredictionNode(Node):
    """
    Nodo de predicción EKF.

    Escucha:
      - /belief: estado actual estimado del robot.
      - /delta: movimiento incremental calculado desde odometría.

    Publica:
      - /belief: belief actualizado luego de aplicar la predicción.
    """

    def __init__(self):
        super().__init__("ekf_prediction_node")

        self.mu = None
        self.sigma = None
        self.has_initial_belief = False

        self.q_t = np.diag([0.02, 0.02, 0.02])

        self.belief_sub = self.create_subscription(
            Belief,
            "/belief",
            self.belief_callback,
            10,
        )

        self.delta_sub = self.create_subscription(
            DeltaOdom,
            "/delta",
            self.delta_callback,
            10,
        )

        self.belief_pub = self.create_publisher(
            Belief,
            "/belief",
            10,
        )

        self.get_logger().info("Nodo de predicción EKF iniciado. Esperando belief inicial...")

    def belief_callback(self, msg):
        """
        Guarda el último belief recibido.

        Este callback recibe tanto el belief inicial publicado por my_ekf
        como futuras actualizaciones de predicción/corrección.
        """
        self.mu = np.array([
            msg.mu.x,
            msg.mu.y,
            normalize_angle(msg.mu.theta),
        ], dtype=float)

        self.sigma = np.array(msg.covariance, dtype=float).reshape((3, 3))

        if not self.has_initial_belief:
            self.has_initial_belief = True
            self.get_logger().info("Belief inicial recibido. La predicción ya puede correr.")

    def delta_callback(self, msg):
        """
        Aplica un paso de predicción EKF usando el delta de odometría.

        Modelo de movimiento:
          x'     = x + dt * cos(theta + dr1)
          y'     = y + dt * sin(theta + dr1)
          theta' = theta + dr1 + dr2

        Covarianza:
          Sigma_bar = Gt * Sigma * Gt.T + Qt
        """
        if not self.has_initial_belief:
            self.get_logger().warn("Llegó /delta, pero todavía no llegó el belief inicial. Se ignora.")
            return

        dr1 = msg.dr1
        dr2 = msg.dr2
        dt = msg.dt

        x = self.mu[0]
        y = self.mu[1]
        theta = self.mu[2]

        theta_motion = theta + dr1

        mu_bar = np.array([
            x + dt * math.cos(theta_motion),
            y + dt * math.sin(theta_motion),
            normalize_angle(theta + dr1 + dr2),
        ])

        g_t = np.array([
            [1.0, 0.0, -dt * math.sin(theta_motion)],
            [0.0, 1.0,  dt * math.cos(theta_motion)],
            [0.0, 0.0,  1.0],
        ])

        sigma_bar = g_t @ self.sigma @ g_t.T + self.q_t

        self.mu = mu_bar
        self.sigma = sigma_bar

        self.publish_belief()

    def publish_belief(self):
        """
        Publica el belief actualizado en /belief.
        """
        msg = Belief()

        msg.mu.x = float(self.mu[0])
        msg.mu.y = float(self.mu[1])
        msg.mu.theta = float(normalize_angle(self.mu[2]))

        msg.covariance = self.sigma.reshape(-1).tolist()

        self.belief_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    node = EKFPredictionNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()