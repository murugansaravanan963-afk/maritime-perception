"""obstacle_ranger: 2D detections -> obstacle positions on the sea surface (map frame).

Subscribes  /perception/detections   vision_msgs/Detection2DArray   (boxes in the camera image)
            /camera/camera_info      sensor_msgs/CameraInfo         (intrinsics K)
            /tf                      camera pose at the frame's capture time (includes pitch/roll on the waves)
Publishes   /obstacles/measurements  maritime_msgs/ObstacleArray
"""
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from vision_msgs.msg import Detection2DArray
from tf2_ros import Buffer, TransformException, TransformListener

from maritime_msgs.msg import Obstacle, ObstacleArray
from .geometry import quat_to_rot, range_detection

NAMES = ['powered_vessel', 'sailboat', 'small_craft', 'navigation_marker', 'person_in_water', 'other_obstacle']


class ObstacleRanger(Node):
    def __init__(self):
        super().__init__('obstacle_ranger')
        p = self.declare_parameter
        self.map_frame = p('map_frame', 'map').value
        self.water_z = p('water_z', 0.0).value
        self.max_range = p('max_range', 1500.0).value
        self.sigma_px = p('sigma_px', 2.0).value
        self.sigma_height = p('sigma_height', 0.15).value
        self.min_score = p('min_score', 0.25).value
        self.K = None
        self.buf = Buffer()
        self.tfl = TransformListener(self.buf, self, spin_thread=True)
        self.pending = deque(maxlen=20)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.on_info, 10)
        self.create_subscription(Detection2DArray, '/perception/detections', self.on_det, 10)
        self.pub = self.create_publisher(ObstacleArray, '/obstacles/measurements', 10)
        self.create_timer(0.1, self.retry)
        self.n_in = self.n_out = 0
        self.create_timer(10.0, lambda: self.get_logger().info(f'{self.n_in} detection frames in, {self.n_out} obstacles ranged'))

    def on_info(self, msg):
        k = msg.k
        self.K = (k[0], k[4], k[2], k[5])

    def on_det(self, msg):
        self.n_in += 1
        self.pending.append((msg, self.get_clock().now()))
        self.retry()

    def retry(self):
        """Detections can arrive before tf has the camera pose for their (older) capture stamp: keep them briefly."""
        keep = deque(maxlen=20)
        while self.pending:
            msg, t_in = self.pending.popleft()
            if not self.process(msg) and (self.get_clock().now() - t_in).nanoseconds < 2e9:
                keep.append((msg, t_in))
        self.pending = keep

    def process(self, msg):
        if self.K is None:
            return False
        try:
            tf = self.buf.lookup_transform(self.map_frame, msg.header.frame_id, Time.from_msg(msg.header.stamp))
        except TransformException:
            return False
        q, tr = tf.transform.rotation, tf.transform.translation
        R = quat_to_rot(q.x, q.y, q.z, q.w)
        t = (tr.x, tr.y, tr.z)
        out = ObstacleArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.map_frame
        for d in msg.detections:
            if not d.results:
                continue
            hyp = max(d.results, key=lambda r: r.hypothesis.score).hypothesis
            if hyp.score < self.min_score:
                continue
            cx, cy = d.bbox.center.position.x, d.bbox.center.position.y
            box = (cx - d.bbox.size_x / 2, cy - d.bbox.size_y / 2, cx + d.bbox.size_x / 2, cy + d.bbox.size_y / 2)
            cid = NAMES.index(hyp.class_id) if hyp.class_id in NAMES else -1
            m = range_detection(box, self.K, R, t, hyp.class_id, cid, hyp.score, self.water_z, self.max_range,
                                self.sigma_px, self.sigma_height)
            if m is None:
                continue
            o = Obstacle()
            o.class_name, o.class_id, o.score = m.class_name, m.class_id, float(m.score)
            o.position.x, o.position.y, o.position.z = m.x, m.y, self.water_z
            o.radius, o.range, o.bearing = float(m.width / 2), float(m.range), float(m.bearing)
            o.covariance = [float(v) for v in m.cov.reshape(-1)]
            o.hits = 1
            out.obstacles.append(o)
        self.n_out += len(out.obstacles)
        self.pub.publish(out)
        return True


def main():
    rclpy.init()
    node = ObstacleRanger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
