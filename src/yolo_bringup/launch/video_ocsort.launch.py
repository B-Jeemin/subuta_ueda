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

    # 2) 推論（OC-SORT + 外観ReID）
    core_node = ExecuteProcess(
        cmd=[
            'python3', '-m', 'yolo_ros2.pose_ocsort',
            '--ros-args',
              '-r', '__node:=skeleton_pose_core',
              '-r', '/camera/color/image_raw:=/camera/color/image_raw',
              '-r', '/skeleton/annotated_image:=/skeleton/annotated_image',
              '-p', 'detection_interval:=1',
              '-p', 'imgsz:=480',
              '-p', 'conf_thr:=0.35',
              '-p', 'iou_thr:=0.5',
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
        TimerAction(period=0.0, actions=[video_pub]),   # まず供給
        TimerAction(period=0.7, actions=[core_node]),   # 次に推論
        TimerAction(period=1.1, actions=[recorder]),    # 推論が出始めたら録画
        TimerAction(period=1.6, actions=[rqt]),         # 最後にビューア
    ])
