# launch/pipeline.launch.py
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node
import os

def generate_launch_description():
    # もし venv を使うなら下を有効化（例）
    # PY = os.path.expanduser('~/yolo_dev_ws/.venv/bin/python')
    PY = 'python3'  # システム python を使う場合

    return LaunchDescription([

        # ─────────── RealSense ノード ───────────
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.realsense_node',
                '--ros-args',
                  '-r', '__node:=realsense_node',
                  # RealSense 出力設定（あなたの realsense_node に合わせて調整）
                  '--param', 'color_width:=640',
                  '--param', 'color_height:=480',
                  '--param', 'depth_width:=640',
                  '--param', 'depth_height:=480',
                  '--param', 'color_fps:=30',
                  '--param', 'depth_fps:=30',
            ],
            output='screen',
        ),

        # ─────────── Core ノード（YOLOv8-Pose + DeepSORT：カラーのみ購読） ───────────
        # pose_deepsort 側の仕様：
        #  - 入力:  /camera/color/image_raw (bgr8)  ※深度は不要（color_only=True で確実に無効）
        #  - 出力:  /skeleton/annotated_image (rgb8)
        #  - 主要param: color_only, detection_interval, pose_weights(任意)
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.pose_deepsort',
                '--ros-args',
                  '-r', '__node:=skeleton_pose_core',
                  # 入力トピック（カラーのみ）
                  '-r', '/camera/color/image_raw:=/camera/color/image_raw',
                  # 出力トピック（アノテ画像）
                  '-r', '/skeleton/annotated_image:=/skeleton/annotated_image',
                  # パラメータ
                  '--param', 'color_only:=true',            # 深度を見ない運用を明示
                  '--param', 'detection_interval:=1',       # 負荷に応じて 2,3... に
                  # '--param', 'pose_weights:=yolov8n-pose.pt',  # 任意：モデル切替したい場合に使用
            ],
            output='screen',
        ),

        # ─────────── 録画ノード（annotated_image を保存） ───────────
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.video_cap',
                '--ros-args',
                  '-r', '__node:=video_file_rec',
                  '-r', '/skeleton/annotated_image:=/skeleton/annotated_image',
            ],
            output='screen',
        ),

        # ─────────── rqt_image_view（アノテ画像のプレビュー） ───────────
        Node(
            package='rqt_image_view',
            executable='rqt_image_view',
            name='camera_view',
            output='screen',
            remappings=[('image', '/skeleton/annotated_image')],
        ),
    ])

 # ─────────── Logger ノード（CSV/動画の保存のみ担当） ───────────
        # ※ Core の出力を購読してディスクへ保存。fourcc設定は csv_logger 側を調整。
        #ExecuteProcess(
          #  cmd=[
           #     'python3', '-m', 'yolo_ros2.csv_logger',
            #    '--ros-args',
             #     '-r', '__node:=skeleton_logger',
                # Core 出力をそのまま購読
            #      '-r', '/skeleton/annotated_image:=/skeleton/annotated_image',
            #      '-r', '/skeleton/tracking_metrics_csv:=/skeleton/tracking_metrics_csv',
            #      '-r', '/skeleton/kp_color_features_csv:=/skeleton/kp_color_features_csv',
                  # 保存先・FPSなど（必要に応じて変更）
           #       '-p', 'video_path:=output.avi',           # mp4を使う場合は csv_logger 側で fourcc='mp4v' 等に対応
           #       '-p', 'metrics_path:=tracking_metrics.csv',
           #       '-p', 'color_path:=kp_color_features.csv',
            #      '-p', 'fps:=30.0',
           # ],
           # output='screen',
       # ),


