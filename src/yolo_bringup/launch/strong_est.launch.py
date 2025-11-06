#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

def generate_launch_description():
    PY = 'python3'
    return LaunchDescription([
        # RealSense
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

        # RT3D コア
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.node_rt_pose',
                '--ros-args',
                  '-r', '__node:=pose_track_rt3d',
                  '-r', '/camera/color/image_raw:=/camera/color/image_raw',
                  '-r', '/camera/aligned_depth_to_color/image_raw:=/camera/aligned_depth_to_color/image_raw',
                  '--param', 'use_depth:=True',
                  '--param', 'detection_interval:=1',
                  '--param', 'tracker_backend:=strongsort',
                  '--param', 'reid_model:=osnet_x0_25_msmt17.pt',
                  '--param', 'center_gate:=0.48',
                  '--param', 'depth_gate_m:=0.60',
                  '--param', 'depth_kp_gate_m:=0.80',
                  '--param', 'score_depth_w:=1.0',
                  '--param', 'score_color_w:=1.0',
            ],
            output='screen',
        ),

        # CFR 録画（AVI/MJPG）
        ExecuteProcess(
            cmd=[
                PY, '-m', 'yolo_ros2.video_cap_twin',
                '--ros-args',
                '-r', '__node:=video_file_rec',
                "-p", "topics:=['/camera/color/image_raw','/skeleton/annotated_image']",
                "-p", "outfiles:=['strong_color1.avi','strong_rt3.avi']",
                "-p", "out_fps:=[30.0,10.0]",
                "-p", "fourcc:=['MJPG','MJPG']",
                "-p", "stamp_overlay:=[false,true]",
                "-p", "reliable_qos:=[false,true]",
                "-p", "segment_seconds:=[0,0]",
                "-p", "min_free_mb:=[500,500]",
            ],
            output='screen',
        ),

        # 監視表示
        Node(
            package='rqt_image_view', executable='rqt_image_view', name='camera_view', output='screen',
            remappings=[('image', '/skeleton/annotated_image')],
        ),
    ])
