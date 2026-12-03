from glob import glob
from setuptools import setup

package = 'maritime_autonomy'
setup(
    name=package,
    version='0.1.0',
    packages=[package],
    data_files=[('share/ament_index/resource_index/packages', [f'resource/{package}']),
                (f'share/{package}', ['package.xml']),
                (f'share/{package}/launch', glob('launch/*.py')),
                (f'share/{package}/config', glob('config/*.yaml') + glob('config/*.rviz'))],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Maritime Perception Team',
    description='Obstacle ranging, tracking and COLREGs-aware collision avoidance',
    license='MIT',
    entry_points={'console_scripts': [
        'obstacle_ranger = maritime_autonomy.ranger_node:main',
        'obstacle_tracker = maritime_autonomy.tracker_node:main',
        'avoidance_planner = maritime_autonomy.planner_node:main',
    ]},
)
