# strong_det_depth.launch.py
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node
import sys

def generate_launch_description():
    PY = sys.executable or 'python3'

    return LaunchDescription([
        # 1) RealSense 起動（aligned_depth_to_color を出す前提）
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.realsense_node',
                '--ros-args',
                  '-r', '__node:=realsense_node',
                  '--param', 'color_width:=640',
                  '--param', 'color_height:=480',
                  '--param', 'depth_width:=640',
                  '--param', 'depth_height:=480',
                  '--param', 'color_fps:=30',
                  '--param', 'depth_fps:=30',
            ],
            output='screen',
        ),

        # 2) 検出+追跡（深度補助あり）
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.detect_depth',
                '--ros-args',
                  '-r', '__node:=det_track_depth',
                  '-r', '/camera/color/image_raw:=/camera/color/image_raw',
                  '-r', '/camera/aligned_depth_to_color/image_raw:=/camera/aligned_depth_to_color/image_raw',

                  '--param', 'det_weights:=yolo11n.pt',
                  '--param', 'det_imgsz:=640',
                  '--param', 'det_conf:=0.25',
                  '--param', 'max_det:=50',

                  '--param', 'tracker_backend:=strongsort',
                  '--param', 'reid_model:=osnet_x0_25_msmt17.pt',
                  '--param', 'tracker_max_age:=30',
                  '--param', 'tracker_n_init:=3',
                  '--param', 'tracker_max_cosine_distance:=0.20',
                  '--param', 'tracker_nn_budget:=100',

                  '--param', 'use_depth:=True',
                  '--param', 'far_depth_thresh_m:=2.5',
                  '--param', 'det_imgsz_far:=832',
                  '--param', 'det_conf_far:=0.15',
                  '--param', 'far_roi_expand:=0.15',
                  '--param', 'far_roi_min_area:=800',
                  '--param', 'far_roi_max_area:=120000',
                  '--param', 'far_max_rois:=6',
                  '--param', 'far_mask_downscale:=2',
                  '--param', 'far_mask_min_contour:=60',
            ],
            output='screen',
        ),

        # 3) CFR録画（BEST_EFFORTに統一）
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.video_cap_twin',
                '--ros-args',
                '-r', '__node:=video_file_rec',
                # ★ 余計な ) を除去
                '-p', "topics:=['/camera/color/image_raw','/detected/annotated_image']",
                '-p', "outfiles:=['det_color1.avi','det_depth1.avi']",
                '-p', "out_fps:=[30.0,10.0]",
                '-p', "fourcc:=['XVID','XVID']",
                '-p', "stamp_overlay:=[false,true]",
                '-p', "reliable_qos:=[false,false]",    # ★ 発行側BEST_EFFORTに合わせる
                '-p', "segment_seconds:=[0,0]",
                '-p', "min_free_mb:=[500,500]",
            ],
            output='screen',
        ),

        # 4) rqt_image_view（表示トピックを実出力に合わせる）
        Node(
            package='rqt_image_view', executable='rqt_image_view',
            name='viewer', output='screen',
            remappings=[('image', '/detected/annotated_image')],  # ★ 修正
        ),
    ])
