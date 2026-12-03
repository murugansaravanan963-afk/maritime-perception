"""Scenarios: sea state, light, weather, robot route and the objects around it.

Every class appears in at least two scenarios; 'all_classes' and 'sea_state_sweep' contain all six.
Positions are in metres in a local frame (x east, y north); the robot starts at (0, 0) heading north.
Objects are placed with (bearing from north in degrees, distance) relative to points on the route,
so they always appear in front of the camera at some point.
"""
import math
import random

from .objects import NAMES

CLASS = {n: n for n in NAMES}


def ring(rng, name, n, dist, bearing=(-40, 40), center=(0, 0), heading=None, speed=(0.0, 0.0)):
    out = []
    for _ in range(n):
        b = math.radians(rng.uniform(*bearing))
        d = rng.uniform(*dist)
        x, y = center[0] + d * math.sin(b), center[1] + d * math.cos(b)
        hd = rng.uniform(0, 360) if heading is None else heading + rng.uniform(-20, 20)
        out.append(dict(name=name, x=x, y=y, heading=hd, speed=rng.uniform(*speed)))
    return out


def build(name, seed=0):
    rng = random.Random(seed)
    s = SCENARIOS[name]
    objs = []
    for spec in s['objects']:
        if 'x' in spec:                      # placed exactly (encounter scenarios)
            objs.append(dict(dict(heading=0.0, speed=0.0), **spec))
        else:
            objs += ring(rng, **spec)
    return dict(name=name, title=s['title'], beaufort=s['beaufort'], lighting=s['lighting'], rain=s.get('rain', 0.0),
                route=s['route'], speed=s.get('speed', 2.0), coast=s.get('coast', []), objects=objs,
                sweep=s.get('sweep'))


N = lambda d: (0, d)
SCENARIOS = {
    'open_sea_traffic': dict(
        title='Open sea traffic: ships and sailboats crossing', beaufort=3, lighting='day',
        route=[N(400), (150, 900), (-150, 1400)], speed=3.0,
        objects=[dict(name='powered_vessel', n=6, dist=(250, 1400), heading=270, speed=(2, 7)),
                 dict(name='sailboat', n=6, dist=(150, 900), heading=90, speed=(1, 3)),
                 dict(name='navigation_marker', n=3, dist=(120, 600))]),
    'regatta': dict(
        title='Regatta: many sailboats, support boats and marks', beaufort=4, lighting='day',
        route=[N(300), (200, 700), (-200, 1000)], speed=2.5,
        objects=[dict(name='sailboat', n=16, dist=(80, 700), heading=45, speed=(1.5, 3.5)),
                 dict(name='small_craft', n=4, dist=(60, 400), speed=(0, 2)),
                 dict(name='navigation_marker', n=4, dist=(100, 500))]),
    'harbour_approach': dict(
        title='Harbour approach: channel markers, small craft, moored vessels', beaufort=2, lighting='golden',
        route=[N(300), N(700), N(1000)], speed=2.0, coast=[(0, 1600, 2600, 45)],
        objects=[dict(name='navigation_marker', n=10, dist=(60, 900), bearing=(-12, 12)),
                 dict(name='small_craft', n=6, dist=(50, 600), speed=(0, 1.5)),
                 dict(name='powered_vessel', n=3, dist=(500, 1200), bearing=(-30, 30))]),
    'search_and_rescue': dict(
        title='Search and rescue: people in the water in a rough sea', beaufort=5, lighting='overcast', rain=0.3,
        route=[N(200), (120, 400), (-120, 600)], speed=1.5,
        objects=[dict(name='person_in_water', n=8, dist=(25, 300)),
                 dict(name='other_obstacle', n=6, dist=(30, 300)),
                 dict(name='small_craft', n=2, dist=(80, 400))]),
    'debris_field': dict(
        title='Debris field: floating obstacles and markers', beaufort=3, lighting='day',
        route=[N(250), (100, 500)], speed=1.5,
        objects=[dict(name='other_obstacle', n=14, dist=(20, 350)),
                 dict(name='navigation_marker', n=3, dist=(60, 400)),
                 dict(name='person_in_water', n=2, dist=(40, 250))]),
    'fog_patrol': dict(
        title='Fog patrol: everything appears late', beaufort=2, lighting='fog',
        route=[N(400), (100, 800)], speed=2.0,
        objects=[dict(name='powered_vessel', n=3, dist=(150, 600), speed=(1, 4)),
                 dict(name='small_craft', n=3, dist=(60, 300)),
                 dict(name='navigation_marker', n=4, dist=(60, 400)),
                 dict(name='person_in_water', n=2, dist=(30, 150))]),
    'storm_dusk': dict(
        title='Storm at dusk: high sea, low light, rain', beaufort=7, lighting='dusk', rain=0.8,
        route=[N(300), (150, 600)], speed=1.5,
        objects=[dict(name='powered_vessel', n=4, dist=(200, 900), speed=(2, 5)),
                 dict(name='sailboat', n=2, dist=(150, 500)),
                 dict(name='navigation_marker', n=3, dist=(80, 400)),
                 dict(name='person_in_water', n=2, dist=(40, 200))]),
    'all_classes': dict(
        title='All six classes around the route', beaufort=4, lighting='day', coast=[(20, 2200, 3000, 60)],
        route=[N(300), (150, 650), (-150, 1000)], speed=2.0,
        objects=[dict(name=n, n=4, dist=(40 if n in ('person_in_water', 'other_obstacle') else 100,
                                         250 if n in ('person_in_water', 'other_obstacle') else 900)) for n in NAMES]),
    # ---- autonomy tests: objects placed exactly on the route (use with the ROS 2 avoidance planner) ----
    'avoid_static': dict(
        title='Avoidance: obstacle, marker, person and boat right on the route', beaufort=2, lighting='day',
        route=[N(700)], speed=2.0,
        objects=[dict(name='other_obstacle', x=0.0, y=120.0), dict(name='navigation_marker', x=4.0, y=230.0),
                 dict(name='person_in_water', x=-3.0, y=340.0), dict(name='small_craft', x=2.0, y=450.0),
                 dict(name='other_obstacle', x=-2.0, y=560.0)]),
    # robot runs north at 3 m/s; each vessel is timed to meet it (heading: 0 = east, 90 = north)
    'colregs_encounters': dict(
        title='COLREGs: crossing from starboard, head-on, crossing from port, overtaking', beaufort=3, lighting='day',
        route=[N(1600)], speed=3.0,
        objects=[dict(name='powered_vessel', x=350.0, y=350.0, heading=180.0, speed=3.0),    # crossing, we give way
                 dict(name='powered_vessel', x=0.0, y=1300.0, heading=270.0, speed=3.0),    # head-on, meets near y 650
                 dict(name='sailboat', x=-666.0, y=1000.0, heading=0.0, speed=2.0),         # crossing from port, we stand on
                 dict(name='small_craft', x=0.0, y=900.0, heading=90.0, speed=1.0)]),       # slower boat ahead: overtake
    'sea_state_sweep': dict(
        title='Sea-state sweep: Beaufort 1 to 8, same scene', beaufort=1, lighting='day',
        route=[N(200), (100, 400), (-100, 600)], speed=1.5, sweep=dict(levels=list(range(1, 9)), seconds=25),
        objects=[dict(name=n, n=2, dist=(40 if n in ('person_in_water', 'other_obstacle') else 80,
                                         200 if n in ('person_in_water', 'other_obstacle') else 600)) for n in NAMES]),
}
