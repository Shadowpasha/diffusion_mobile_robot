import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'diffuser_nav'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='Shadowpasha',
    maintainer_email='ameranas1923@gmail.com',
    description='ROS 2 Nav2 data collection and Diffuser navigation deployment with RViz2 visualization.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'nav2_collector = diffuser_nav.nav2_collector_node:main',
            'diffuser_policy = diffuser_nav.diffuser_policy_node:main',
        ],
    },
)
