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

        # ─────────── Core ノード（YOLOv8-Pose + OC-SORT + 描画 + 録画） ───────────
        # ※ CSV出力はコード側で削除済みなので、CSVトピックのリマップは不要
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.pose_ocsort',
                '--ros-args',
                  '-r', '__node:=skeleton_pose_core',
                  # カメラ入力（OC-SORTノードは以下2トピックを購読）
                  # 1) カラー画像
                  '-r', '/camera/color/image_raw:=/camera/color/image_raw',
                  # 2) カラーにアライン済みのデプス
                  '-r', '/camera/aligned_depth_to_color/image_raw:=/camera/depth/image_raw',
                  # パラメータ（検出の間引き）
                  '--param', 'detection_interval:=1',
            ],
            output='screen',
        ),

        # ─────────── 録画ノード ───────────
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.video_cap',
                '--ros-args',
                  '-r', '__node:=video_file_rec',
                  '-r', '/skeleton/annotated_image:=/skeleton/annotated_image',
            ],
            output='screen',
        ),  # ★ ここにカンマが必須（これが無いと次の Node と連結されて構文壊れ）

        # ─────────── rqt_image_view（アノテ画像のプレビュー） ───────────
        Node(
            package='rqt_image_view',
            executable='rqt_image_view',
            name='camera_view',
            output='screen',
            remappings=[
                ('image', '/skeleton/annotated_image'),  # ★ remappingsの方が明確
            ],
        ),
    ])
