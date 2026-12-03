# One obstacle on the sea surface, in the map frame (ENU: x east, y north, z up).
# Published by obstacle_ranger as single measurements and by obstacle_tracker as filtered tracks.
uint32 id                         # track id (0 for a single measurement)
string class_name                 # detector class, e.g. person_in_water
int32 class_id                    # detector class index, -1 if unknown
float32 score                     # detector confidence (tracks: mean of the associated detections)
geometry_msgs/Point position      # m, on the water surface
geometry_msgs/Vector3 velocity    # m/s over ground (zero for single measurements)
float32 radius                    # m, half of the estimated width
float32 range                     # m, from the camera
float32 bearing                   # rad, direction from the camera in the map frame (from +x, counter-clockwise)
float64[4] covariance             # 2x2 position covariance, row major (xx, xy, yx, yy), m^2
uint32 hits                       # number of detections associated with this track
bool confirmed                    # track confirmed (enough hits)
