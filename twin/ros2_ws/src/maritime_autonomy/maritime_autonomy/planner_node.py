"""avoidance_planner: route following + COLREGs-aware collision avoidance -> /cmd_vel.

Subscribes  /odom                    nav_msgs/Odometry          (boat pose and speed)
            /mission/route           nav_msgs/Path              (waypoints, map frame)
            /mission/cruise_speed    std_msgs/Float32           (optional, m/s)
            /obstacles/tracks        maritime_msgs/ObstacleArray
Publishes   /cmd_vel                 geometry_msgs/Twist        (linear.x m/s forward, angular.z rad/s yaw rate)
            /planner/status          maritime_msgs/PlannerStatus
            /planner/markers         visualization_msgs/MarkerArray
Safety: without a fresh pose the planner commands zero speed; the boat side also stops when /cmd_vel stops.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker, MarkerArray

from maritime_msgs.msg import ObstacleArray, PlannerStatus
from .geometry import yaw_from_quat
from .planner import LOSGuidance, Obstacle, VOPlanner, heading_control


class AvoidancePlanner(Node):
    def __init__(self):
        super().__init__('avoidance_planner')
        p = self.declare_parameter
        self.map_frame = p('map_frame', 'map').value
        self.cruise = p('cruise_speed', 2.0).value
        self.use_unconfirmed = p('use_unconfirmed_tracks', False).value
        self.k_heading = p('k_heading', 0.8).value
        self.max_yaw_rate = p('max_yaw_rate', 0.35).value
        self.los = LOSGuidance(p('lookahead', 25.0).value, p('accept_radius', 15.0).value, p('loop_route', True).value)
        self.vo = VOPlanner(own_radius=p('own_radius', 2.5).value, horizon=p('horizon', 90.0).value,
                            span_deg=p('span_deg', 100).value, step_deg=p('step_deg', 5).value,
                            w_heading=p('w_heading', 1.0).value, w_speed=p('w_speed', 2.0).value,
                            w_risk=p('w_risk', 12.0).value, w_colreg=p('w_colreg', 3.0).value,
                            w_change=p('w_change', 1.2).value, w_side=p('w_side', 2.0).value, person_slow_radius=p('person_slow_radius', 60.0).value)
        self.odom = self.tracks = None
        self.odom_t = self.tracks_t = None
        self.decision = None
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(Path, '/mission/route', self.on_route, 10)
        self.create_subscription(Float32, '/mission/cruise_speed', lambda m: setattr(self, 'cruise', float(m.data)), 10)
        self.create_subscription(ObstacleArray, '/obstacles/tracks', self.on_tracks, 10)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_st = self.create_publisher(PlannerStatus, '/planner/status', 10)
        self.pub_m = self.create_publisher(MarkerArray, '/planner/markers', 10)
        self.create_timer(1.0 / p('plan_rate', 5.0).value, self.plan)
        self.create_timer(0.1, self.control)

    def on_odom(self, msg):
        self.odom, self.odom_t = msg, self.get_clock().now()

    def on_route(self, msg):
        pts = [(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses]
        x, y = (self.odom.pose.pose.position.x, self.odom.pose.pose.position.y) if self.odom else (None, None)
        self.los.set_route(pts, x, y)

    def on_tracks(self, msg):
        self.tracks, self.tracks_t = msg, self.get_clock().now()

    def _fresh(self, t, limit_s):
        return t is not None and (self.get_clock().now() - t).nanoseconds < limit_s * 1e9

    def _pose(self):
        o = self.odom.pose.pose
        q = o.orientation
        return o.position.x, o.position.y, yaw_from_quat(q.x, q.y, q.z, q.w)

    def plan(self):
        st = PlannerStatus()
        st.header.stamp = self.get_clock().now().to_msg()
        st.header.frame_id = self.map_frame
        st.critical_track_id = -1
        if not self._fresh(self.odom_t, 1.0) or not self.los.route:
            self.decision = None
            st.mode = 'WAIT'
            self.pub_st.publish(st)
            return
        x, y, psi = self._pose()
        chi_d, wp, e = self.los.step(x, y)
        obs = []
        if self._fresh(self.tracks_t, 2.0):
            obs = [Obstacle(o.id, o.class_name, o.position.x, o.position.y, o.velocity.x, o.velocity.y, o.radius)
                   for o in self.tracks.obstacles if o.confirmed or self.use_unconfirmed]
        d = self.vo.decide(x, y, psi, self.cruise, chi_d, obs)
        self.decision = d
        st.mode, st.waypoint_index = d.mode, wp
        st.desired_heading, st.commanded_heading, st.commanded_speed = float(chi_d), float(d.heading), float(d.speed)
        st.cross_track_error = float(e)
        st.critical_track_id, st.critical_class = int(d.critical_id), d.critical_class
        st.cpa_distance = float(d.cpa) if math.isfinite(d.cpa) else -1.0
        st.cpa_time = float(d.tcpa) if math.isfinite(d.tcpa) else -1.0
        st.colreg_situation, st.tracks_considered = d.situation, len(obs)
        self.pub_st.publish(st)
        self._markers(x, y, chi_d, d)

    def control(self):
        cmd = Twist()
        if self.decision is not None and self._fresh(self.odom_t, 1.0):
            x, y, psi = self._pose()
            u, r = heading_control(self.decision.heading, psi, self.decision.speed, self.k_heading, self.max_yaw_rate)
            cmd.linear.x, cmd.angular.z = float(u), float(r)
        self.pub_cmd.publish(cmd)

    def _markers(self, x, y, chi_d, d):
        ma = MarkerArray()
        for i, (ang, col, length) in enumerate(((chi_d, (0.4, 0.4, 1.0), 30.0), (d.heading, (1.0, 0.55, 0.1), 40.0))):
            m = Marker()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = self.map_frame
            m.ns, m.id, m.type = 'planner', i, Marker.ARROW
            m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, 1.0
            m.pose.orientation.z, m.pose.orientation.w = math.sin(ang / 2), math.cos(ang / 2)
            m.scale.x, m.scale.y, m.scale.z = length, 1.2, 1.2
            m.color.r, m.color.g, m.color.b, m.color.a = (*col, 0.9)
            ma.markers.append(m)
        self.pub_m.publish(ma)


def main():
    rclpy.init()
    node = AvoidancePlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub_cmd.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
