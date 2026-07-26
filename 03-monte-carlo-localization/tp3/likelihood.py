import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
import numpy as np
from scipy.ndimage import distance_transform_edt


class LikelihoodMapPublisher(Node):
    def __init__(self):
        super().__init__('likelihood_map_publisher')
        qos = rclpy.qos.QoSProfile(depth=1)
        qos.durability = rclpy.qos.QoSDurabilityPolicy.TRANSIENT_LOCAL
        self.pub = self.create_publisher(OccupancyGrid, '/likelihood_map', qos)
        self.sub = self.create_subscription(
            OccupancyGrid,
            '/map',
            self.map_callback,
            qos
        )

    def map_callback(self, msg):
        prob_msg = OccupancyGrid()
        prob_msg.header = msg.header
        prob_msg.info = msg.info

        width = msg.info.width
        height = msg.info.height
        resolution = msg.info.resolution

        grid = np.array(msg.data, dtype=np.int16).reshape((height, width))

        occupied = (grid == 100)

        distances_cells = distance_transform_edt(~occupied)
        distances_meters = distances_cells * resolution

        sigma = 0.20
        likelihood = 100.0 * np.exp(-(distances_meters ** 2) / (2.0 * sigma ** 2))

        likelihood[occupied] = 100.0
        likelihood[grid == -1] = 0.0

        likelihood = np.clip(np.rint(likelihood), 0, 100).astype(np.int8)
        prob_msg.data = likelihood.flatten().tolist()

        self.pub.publish(prob_msg)
        self.get_logger().info("Published likelihood map")


def main(args=None):
    rclpy.init(args=args)
    node = LikelihoodMapPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()