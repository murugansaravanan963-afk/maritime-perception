"""obstacle_tracker: obstacle measurements -> tracks with velocity (Kalman filter per obstacle).

Subscribes  /obstacles/measurements  maritime_msgs/ObstacleArray
Publishes   /obstacles/tracks        maritime_msgs/ObstacleArray        (10 Hz, predicted to the current time)
            /obstacles/markers       visualization_msgs/MarkerArray     (for RViz)
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from visualization_msgs.msg import Marker, MarkerArray

from maritime_msgs.msg import Obstacle, ObstacleArray
from .geometry import Measurement
from .tracker import Tracker

COLORS = {'powered_vessel': (1.0, 0.55, 0.0), 'sailboat': (0.2, 0.8, 1.0), 'small_craft': (0.3, 1.0, 0.3),
          'navigation_marker': (1.0, 0.2, 1.0), 'person_in_water': (1.0, 0.15, 0.15), 'other_obstacle': (0.85, 0.85, 0.85)}


class ObstacleTracker(Node):
    def __init__(self):
        super().__init__('obstacle_tracker')
        p = self.declare_parameter
        self.map_frame = p('map_frame', 'map').value
        self.trk = Tracker(accel_std=p('accel_std', 0.25).value, gate_chi2=p('gate_chi2', 13.8).value,
                           confirm_hits=p('confirm_hits', 3).value, max_age=p('max_age', 20.0).value,
                           tentative_age=p('tentative_age', 3.0).value)
        self.create_subscription(ObstacleArray, '/obstacles/measurements', self.on_meas, 10)
        self.pub = self.create_publisher(ObstacleArray, '/obstacles/tracks', 10)
        self.pub_m = self.create_publisher(MarkerArray, '/obstacles/markers', 10)
        self.create_timer(0.1, self.publish)
        self.last_t = None

    def on_meas(self, msg):
        t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self.last_t is not None and t < self.last_t:
            return                                   # out of order: skip
        self.last_t = t
        ms = [Measurement(o.class_name, o.class_id, o.score, o.position.x, o.position.y, o.range, o.bearing,
                          2 * o.radius, np.array(o.covariance, float).reshape(2, 2)) for o in msg.obstacles]
        self.trk.update(t, ms)

    def publish(self):
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        out = ObstacleArray()
        out.header.stamp = now.to_msg()
        out.header.frame_id = self.map_frame
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        for s in self.trk.snapshot(t):
            o = Obstacle()
            o.id, o.class_name, o.score = s['id'], s['class_name'], float(s['score'])
            o.position.x, o.position.y = float(s['x']), float(s['y'])
            o.velocity.x, o.velocity.y = float(s['vx']), float(s['vy'])
            o.radius, o.range, o.bearing = float(s['radius']), float(s['range']), float(s['bearing'])
            o.covariance = [float(v) for v in np.asarray(s['cov']).reshape(-1)]
            o.hits, o.confirmed = int(s['hits']), bool(s['confirmed'])
            out.obstacles.append(o)
            col = COLORS.get(o.class_name, (1, 1, 1))
            for kind in ('body', 'label', 'velocity'):
                m = Marker()
                m.header = out.header
                m.ns, m.id = kind, o.id
                m.color.r, m.color.g, m.color.b, m.color.a = (*col, 1.0 if o.confirmed else 0.35)
                m.pose.position.x, m.pose.position.y = o.position.x, o.position.y
                m.pose.orientation.w = 1.0
                if kind == 'body':
                    m.type = Marker.CYLINDER
                    m.scale.x = m.scale.y = max(1.0, 2 * o.radius)
                    m.scale.z = 1.0
                elif kind == 'label':
                    m.type = Marker.TEXT_VIEW_FACING
                    m.pose.position.z = 4.0
                    m.scale.z = 3.0
                    m.text = f'{o.id} {o.class_name} {o.velocity.x:.1f},{o.velocity.y:.1f} m/s'
                else:
                    m.type = Marker.ARROW
                    m.scale.x, m.scale.y, m.scale.z = max(0.1, 10 * float(np.hypot(o.velocity.x, o.velocity.y))), 0.6, 0.6
                    m.pose.orientation.z = float(np.sin(np.arctan2(o.velocity.y, o.velocity.x) / 2))
                    m.pose.orientation.w = float(np.cos(np.arctan2(o.velocity.y, o.velocity.x) / 2))
                markers.markers.append(m)
        self.pub.publish(out)
        self.pub_m.publish(markers)


def main():
    rclpy.init()
    node = ObstacleTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
