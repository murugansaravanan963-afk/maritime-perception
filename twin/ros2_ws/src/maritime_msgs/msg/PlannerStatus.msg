# State of avoidance_planner, published every planning cycle.
std_msgs/Header header
string mode                       # WAIT, TRANSIT, AVOID, STOP
uint32 waypoint_index
float32 desired_heading           # rad, from line-of-sight route guidance
float32 commanded_heading         # rad, after collision avoidance
float32 commanded_speed           # m/s
float32 cross_track_error         # m
int32 critical_track_id           # -1 if none
string critical_class
float32 cpa_distance              # m, closest point of approach to the critical track on the chosen velocity
float32 cpa_time                  # s
string colreg_situation           # none, head_on, crossing_give_way, crossing_stand_on, overtaking, static
uint32 tracks_considered
