# launch/pipeline.launch.py
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node

def generate_launch_description():
    # 1) 動画パブリッシャ（/camera/color/image_raw）
    video_pub = ExecuteProcess(
        cmd=[
            'python3', '-m', 'yolo_ros2.video_pub',
            '--ros-args',
              '-r', '__node:=video_file_pub',
              '-r', '/camera/color/image_raw:=/camera/color/image_raw',
        ],
        output='screen',
    )

    # 2) 推論（YOLOv8-Pose + DeepSORT 統一ID, 録画/CSVなし）
    #    ※ ここだけOC-SORT版から差し替え
    core_node = ExecuteProcess(
        cmd=[
            'python3', '-m', 'yolo_ros2.pose_deepsort',
            '--ros-args',
              '-r', '__node:=skeleton_pose_core',
              '-r', '/camera/color/image_raw:=/camera/color/image_raw',
              '-r', '/skeleton/annotated_image:=/skeleton/annotated_image',
              '-p', 'color_only:=true',        # 深度なし運用を明示
              '-p', 'detection_interval:=1',   # 負荷に応じて 2,3... に調整可
        ],
        output='screen',
    )

    # 3) 録画（/skeleton/annotated_image → annotated.avi）
    recorder = ExecuteProcess(
        cmd=[
            'python3', '-m', 'yolo_ros2.video_cap',
            '--ros-args',
              '-r', '__node:=video_file_rec',
              '-r', '/skeleton/annotated_image:=/skeleton/annotated_image',
        ],
        output='screen',
    )

    # 4) 表示（rqt）
    rqt = Node(
        package='rqt_image_view',
        executable='rqt_image_view',
        name='camera_view',
        output='screen',
        remappings=[('image', '/skeleton/annotated_image')],
    )

    return LaunchDescription([
        TimerAction(period=0.0,actions=[video_pub]),
        TimerAction(period=0.5,actions=[core_node]),
        TimerAction(period=1.0,actions=[recorder]),
        TimerAction(period=1.5,actions=[rqt]),
    ])
