#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped, PointStamped
from cv_bridge import CvBridge
import cv2
import numpy as np
from tf2_ros import TransformBroadcaster, Buffer, TransformListener
from tf2_geometry_msgs import do_transform_point
import tf2_ros

COLOR_RANGES = {
    'azurite': {
        'lower1': np.array([90, 70, 40]),    'upper1': np.array([135, 255, 255]),
        'lower2': None,                      'upper2': None,
        'bgr': (255, 0, 0)
    },
    'malachite': {
        'lower1': np.array([35, 50, 40]),    'upper1': np.array([85, 255, 255]),
        'lower2': None,                      'upper2': None,
        'bgr': (0, 255, 0)
    },
    'vanadinite': {
        'lower1': np.array([5, 150, 150]),   'upper1': np.array([18, 255, 255]),
        'lower2': None,                      'upper2': None,
        'bgr': (0, 140, 255)
    }
}

MIN_CONTOUR_AREA = 80
MAX_CONTOUR_AREA = 2000 

X_MIN, X_MAX = 0.3, 1.0
Z_MAX = 1.9

class OreDetector(Node):
    def __init__(self):
        super().__init__('ore_detector')
        self.bridge = CvBridge()
        self.depth_image = None
        self.camera_info = None
        self.annotated_saved = False

        self.tf_broadcaster = TransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(
            Image, '/camera/camera/color/image_raw', self.color_callback, 10)
        self.create_subscription(
            Image, '/camera/camera/aligned_depth_to_color/image_raw', self.depth_callback, 10)
        self.create_subscription(
            CameraInfo, '/camera/camera/color/camera_info', self.info_callback, 10)

        self.get_logger().info('ore_detector started with depth filtering + full debug logging.')

    def depth_callback(self, msg):
        self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    def info_callback(self, msg):
        self.camera_info = msg

    def deproject(self, u, v, depth):
        fx = self.camera_info.k[0]
        fy = self.camera_info.k[4]
        cx = self.camera_info.k[2]
        cy = self.camera_info.k[5]

        z = float(depth)
        if z > 100.0:  # convert mm -> m if needed
            z = z / 1000.0

        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        return x, y, z

    def get_robust_depth(self, cx, cy):
        h, w = self.depth_image.shape[:2]
        y_min = max(0, cy - 3)
        y_max = min(h, cy + 4)
        x_min = max(0, cx - 3)
        x_max = min(w, cx + 4)

        patch = self.depth_image[y_min:y_max, x_min:x_max]
        valid_depths = patch[patch > 0]

        if len(valid_depths) == 0:
            return None
        return np.median(valid_depths)

    def color_callback(self, msg):
        if self.depth_image is None or self.camera_info is None:
            return

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        annotated = frame.copy()
        detections_this_frame = 0

        for ore_type, cfg in COLOR_RANGES.items():
            mask1 = cv2.inRange(hsv, cfg['lower1'], cfg['upper1'])
            if cfg['lower2'] is not None:
                mask2 = cv2.inRange(hsv, cfg['lower2'], cfg['upper2'])
                mask = cv2.bitwise_or(mask1, mask2)
            else:
                mask = mask1

            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            detected_ores = []
            for c in contours:
                area = cv2.contourArea(c)
                if MIN_CONTOUR_AREA < area < MAX_CONTOUR_AREA:
                    M = cv2.moments(c)
                    if M['m00'] != 0:
                        cx_px = int(M['m10'] / M['m00'])
                        cy_px = int(M['m01'] / M['m00'])

                        if cy_px < self.depth_image.shape[0] and cx_px < self.depth_image.shape[1]:
                            depth_val = self.get_robust_depth(cx_px, cy_px)
                            if depth_val is not None and depth_val > 0:
                                ox, oy, oz = self.deproject(cx_px, cy_px, depth_val)

                                if not (X_MIN < ox < X_MAX and oz < Z_MAX):
                                    continue
                               
                                detected_ores.append({
                                    'cx_px': cx_px,
                                    'cy_px': cy_px,
                                    'ox': ox,
                                    'oy': oy,
                                    'oz': oz,
                                    'contour': c,
                                    'area': cv2.contourArea(c)
                                })

            # Keep the 2 largest-area contours (real ores, not noise), then order left-to-right
            detected_ores = sorted(detected_ores, key=lambda item: item['area'], reverse=True)[:2]
            detected_ores = sorted(detected_ores, key=lambda item: item['cx_px'])

            self.get_logger().info(
                f'{ore_type}: {len(detected_ores)} found (raw contours: {len(contours)})',
                throttle_duration_sec=1.0)

            for idx, ore in enumerate(detected_ores, start=1):
                frame_name = f'{ore_type}_ore_{idx}'

                # Full debug print for every detection, no throttling, so both ore_1 and ore_2 show
                self.get_logger().info(
                    f'{frame_name}: pixel=({ore["cx_px"]},{ore["cy_px"]}) '
                    f'xyz=({ore["ox"]:.3f}, {ore["oy"]:.3f}, {ore["oz"]:.3f}) area={ore["area"]:.0f}')

                self.publish_transform(frame_name, ore['ox'], ore['oy'], ore['oz'])

                x, y, w, h = cv2.boundingRect(ore['contour'])
                cv2.rectangle(annotated, (x, y), (x + w, y + h), cfg['bgr'], 2)
                cv2.putText(annotated, frame_name, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, cfg['bgr'], 2)
                detections_this_frame += 1

    def publish_transform(self, child_frame, x, y, z):
        point_in_camera = PointStamped()
        point_in_camera.header.frame_id = 'camera_color_optical_frame'
        point_in_camera.header.stamp = rclpy.time.Time().to_msg()
        point_in_camera.point.x = float(x)
        point_in_camera.point.y = float(y)
        point_in_camera.point.z = float(z)

        try:
            t = self.tf_buffer.lookup_transform(
                'base_link', 'camera_color_optical_frame', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.5))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return

        point_in_base = do_transform_point(point_in_camera, t)

        transform_msg = TransformStamped()
        transform_msg.header.stamp = self.get_clock().now().to_msg()
        transform_msg.header.frame_id = 'base_link'
        transform_msg.child_frame_id = child_frame
        transform_msg.transform.translation.x = point_in_base.point.x
        transform_msg.transform.translation.y = point_in_base.point.y
        transform_msg.transform.translation.z = point_in_base.point.z
        transform_msg.transform.rotation.w = 1.0

        self.tf_broadcaster.sendTransform(transform_msg)


def main(args=None):
    rclpy.init(args=args)
    node = OreDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
