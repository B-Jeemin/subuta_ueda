# launch/pipeline.launch.py
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node
import os

#このコードは変えない

def generate_launch_description():
    PY = os.environ.get('YOLO_PYTHON', 'python3')

    # 1) 動画供給（パラメータは video_pub ノード内で宣言＆既定化）
    video_pub = ExecuteProcess(
        cmd=[
            PY, '-m', 'yolo_ros2.video_pub',
            '--ros-args',
              '-r', '__node:=video_file_pub',
              '-r', '/camera/color/image_raw:=/camera/color/image_raw',
        ],
        output='screen',
    )

    # 2) 推論（YOLO11 + StrongSORT、深度なし）
    core_node = ExecuteProcess(
        cmd=[
            PY, '-m', 'yolo_ros2.detect_track',   # ← 深度なし用ノードに変更
            '--ros-args',
              '-r', '__node:=detect_track_core',
              '-r', '/camera/color/image_raw:=/camera/color/image_raw',

              # YOLO11検出設定
              '--param', 'yolo_weights:=yolo11n.pt',
              '--param', 'imgsz:=640',
              '--param', 'conf:=0.25',
              '--param', 'max_det:=50',

              # StrongSORT設定
              '--param', 'tracker_backend:=strongsort',
              '--param', 'reid_model:=osnet_x0_25_msmt17.pt',
              '--param', 'tracker_max_age:=30',
              '--param', 'tracker_n_init:=3',
              '--param', 'tracker_max_cosine_distance:=0.2',
              '--param', 'tracker_nn_budget:=100',

              # 深度利用は無効
              '--param', 'use_depth:=False',
        ],
        output='screen',
    )

    # 3) 録画（CFR・AVI）— QoS/出力設定はノード内パラメータで制御
    recorder = ExecuteProcess(
        cmd=[
            PY, '-m', 'yolo_ros2.video_cap',
            '--ros-args',
              '-r', '__node:=video_file_rec',
              '-r', '/skeleton/annotated_image:=/skeleton/annotated_image',
        ],
        output='screen',
    )

    # 4) プレビュー（BEST_EFFORTの可視化）
    rqt = Node(
        package='rqt_image_view',
        executable='rqt_image_view',
        name='camera_view',
        output='screen',
        remappings=[('image', '/skeleton/annotated_image')],
    )

    # 起動タイミング（余裕を持たせる）
    return LaunchDescription([
        TimerAction(period=0.0, actions=[video_pub]),
        TimerAction(period=0.5, actions=[core_node]),
        TimerAction(period=1.0, actions=[recorder]),
        TimerAction(period=1.5, actions=[rqt]),
    ])
