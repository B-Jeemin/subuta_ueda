from setuptools import setup, find_packages

package_name = 'yolo_ros2'

setup(
    name=package_name,
    version='0.0.2',
    packages=find_packages(exclude=['test']),
    install_requires=[
        'opencv-python',
        'ultralytics',          
        'torch',                
        'deep_sort_realtime',   
        'boxmot',               
        # 'torchvision',        
    ],
    zip_safe=True,
    maintainer='keisoku',
    maintainer_email='keisoku@todo.todo',
    description='YOLOv8 + DeepSORT / BoxMOT (Strong/BoT-SORT) ROS2 integration with color-aided diagnostics',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'node_rt_pose = yolo_ros2.node_rt_pose:main',
            'node_unified_tid_color = yolo_ros2.node_unified_tid_color:main',
            'realsense_node  = yolo_ros2.realsense_node:main',
            'video_cap       = yolo_ros2.video_cap:main',
            'video_cap_twin       = yolo_ros2.video_cap_twin:main',
            'video_pub       = yolo_ros2.video_pub:main',
            'pose_ocsort     = yolo_ros2.pose_ocsort:main',
            'pose_deepsort   = yolo_ros2.pose_deepsort:main',  
            'pose_strong     = yolo_ros2.pose_strong:main',
            'csv_logger      = yolo_ros2.csv_logger:main',
            'detect_track      = yolo_ros2.detect_track:main',
            'detect_depth     = yolo_ros2.detect_depth:main',
            
        ],
    },
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/yolo_ros2']),
        ('share/yolo_ros2', ['package.xml']),
    ],
)
