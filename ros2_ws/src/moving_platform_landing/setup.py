from setuptools import find_packages, setup

package_name = 'moving_platform_landing'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='suraj',
    maintainer_email='suraj@todo.todo',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'pad_controller = moving_platform_landing.pad_controller:main',
            'aruco_tracker = moving_platform_landing.aruco_tracker:main',
            'precision_lander = moving_platform_landing.precision_lander:main',
            'pad_gui = moving_platform_landing.pad_gui:main',
        ],
    },
)
