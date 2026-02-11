import sys
import os
import time
import numpy as np
import cv2
import xml.etree.ElementTree as ET

# Ensure tycam_sdk is in path
sdk_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tycam_sdk")
if sdk_path not in sys.path:
    sys.path.append(sdk_path)

try:
    import pcammls
    from pcammls import *
except ImportError:
    print("Error: Could not import pcammls.")
    class pcammls:
        class DeviceEvent: pass

class TycamDeviceEvent(pcammls.DeviceEvent):
    def __init__(self):
        pcammls.DeviceEvent.__init__(self)
        self.offline = False

    def run(self, handle, eventID):
        if eventID == TY_EVENT_DEVICE_OFFLINE:
            print('=== Camera Status: Device Offline! ===')
            self.offline = True
        return 0

class TycamInterface:
    def __init__(self):
        self.cl = None
        self.handle = None
        self.is_streaming = False
        self.event_handler = None
        
        self.calib_color = None
        self.calib_depth = None
        self.scale_unit = 1.0
        self.width = 1280
        self.height = 960

        self.intrinsic_matrix = np.eye(3)
        self.distortion_coeffs = np.zeros(5)
        # self._load_intrinsics_from_xml() -> Moved to open() via SDK

        # SDK Data Buffers
        self.rgb_image = image_data()
        self.depth_render = image_data()
        self.img_registration_depth = image_data()
        self.pointcloud_arr = pointcloud_data_list()
        
        # Mirror Correction:
        # 1 = Horizontal Flip (Mirror)
        # -1 = Both/180 Rotation (Upside Down)
        self.flip_code = None 

    def open(self):
        try:
            self.cl = PercipioSDK()
            dev_list = self.cl.ListDevice()
            if len(dev_list) == 0:
                print("Tycam: No device found.")
                return False

            self.handle = self.cl.Open(dev_list[0].id)
            if not self.cl.isValidHandle(self.handle):
                print(f"Tycam: Open failed - {self.cl.TYGetLastErrorCodedescription()}")
                return False

            self.event_handler = TycamDeviceEvent()
            self.cl.DeviceRegiststerCallBackEvent(self.event_handler)

            color_fmts = self.cl.DeviceStreamFormatDump(self.handle, PERCIPIO_STREAM_COLOR)
            if color_fmts:
                # Find 1280x960 format
                selected_fmt = color_fmts[0] # Default
                for fmt in color_fmts:
                    if self.cl.Width(fmt) == 1280 and self.cl.Height(fmt) == 960:
                        selected_fmt = fmt
                        break
                
                self.cl.DeviceStreamFormatConfig(self.handle, PERCIPIO_STREAM_COLOR, selected_fmt)
                self.width = self.cl.Width(selected_fmt)
                self.height = self.cl.Height(selected_fmt)
                print(f"Tycam: Selected Color Format {self.width}x{self.height}")
            
            depth_fmts = self.cl.DeviceStreamFormatDump(self.handle, PERCIPIO_STREAM_DEPTH)
            if depth_fmts:
                # Find 1280x960 format
                selected_fmt = depth_fmts[0] # Default
                for fmt in depth_fmts:
                    if self.cl.Width(fmt) == 1280 and self.cl.Height(fmt) == 960:
                        selected_fmt = fmt
                        break
                self.cl.DeviceStreamFormatConfig(self.handle, PERCIPIO_STREAM_DEPTH, selected_fmt)
                print(f"Tycam: Selected Depth Format {self.cl.Width(selected_fmt)}x{self.cl.Height(selected_fmt)}")

            self.cl.DeviceLoadDefaultParameters(self.handle)
            self.scale_unit = self.cl.DeviceReadCalibDepthScaleUnit(self.handle)

            # === Configure Camera Parameters for Optimal Depth ===
            print("Tycam: Configuring sensor parameters...")
            
            def set_param_safe(component, param_id, value, name):
                try:
                    p = self.cl.DeviceGetParameter(self.handle, component, param_id)
                    if not p.isEmpty():
                        # Clamp value to supported range
                        v_min = p.mMin()
                        v_max = p.mMax()
                        clamped_val = max(v_min, min(v_max, value))
                        
                        if clamped_val != value:
                            print(f"Tycam: {name} value {value} out of range ({v_min}-{v_max}), clamped to {clamped_val}")
                        
                        new_val = self.cl.DevParamFromInt(clamped_val)
                        err = self.cl.DeviceSetParameter(self.handle, component, param_id, new_val)
                        if err == 0:
                            print(f"Tycam: {name} set to {clamped_val}")
                        else:
                            print(f"Tycam: Failed to set {name} (Error: {err})")
                    else:
                        print(f"Tycam: {name} is NOT supported by this device.")
                except Exception as e:
                    print(f"Tycam: Exception setting {name}: {e}")

            # 1. IR Exposure Time (Crucial for depth signal strength)
            set_param_safe(TY_COMPONENT_IR_CAM_LEFT, TY_INT_EXPOSURE_TIME, 10000, "IR Exposure")
            
            # 2. Laser Power (Ensures enough light for structural sensors)
            set_param_safe(TY_COMPONENT_LASER, TY_INT_LASER_POWER, 100, "Laser Power")
            
            # =====================================================
            
            # === Load Intrinsics & Distortion from SDK ===
            self.calib_color = self.cl.DeviceReadCalibData(self.handle, PERCIPIO_STREAM_COLOR)
            self.calib_depth = self.cl.DeviceReadCalibData(self.handle, PERCIPIO_STREAM_DEPTH)

            if self.calib_color:
                # Intrinsic: Returns tuple of 9 floats
                intr_data = self.calib_color.Intrinsic()
                if intr_data:
                    self.intrinsic_matrix = np.array(intr_data).reshape(3, 3)
                    print(f"Tycam: Loaded Intrinsics from SDK:\n{self.intrinsic_matrix}")
                
                # Distortion: Returns tuple (typically 12 floats for full model)
                dist_data = self.calib_color.Distortion()
                if dist_data:
                    self.distortion_coeffs = np.array(dist_data)
                    print(f"Tycam: Loaded Distortion from SDK: {len(self.distortion_coeffs)} coeffs")
            # =============================================

            # Enable ISP for better color quality
            self.cl.DeviceColorStreamIspEnable(self.handle, True)
            
            self.cl.DeviceStreamEnable(self.handle, PERCIPIO_STREAM_COLOR | PERCIPIO_STREAM_DEPTH)
            self.cl.DeviceStreamOn(self.handle)
            self.is_streaming = True
            print(f"Tycam: Connected ({self.width}x{self.height}), Scale: {self.scale_unit}")
            return True
        except Exception as e:
            print(f"Tycam: Open Exception - {e}")
            return False

    def close(self):
        if self.handle:
            try:
                print("Tycam: Stopping stream and closing device...")
                if self.is_streaming:
                    self.cl.DeviceStreamOff(self.handle)
                self.cl.Close(self.handle)
            except Exception as e:
                print(f"Tycam: Error during close: {e}")
            finally:
                self.handle = None
                self.is_streaming = False
                self.cl = None
                print("Tycam: Camera resources released.")

    def get_intrinsic_matrix(self):
        return self.intrinsic_matrix

    def get_distortion_coeffs(self):
        return self.distortion_coeffs


    def get_frame(self):
        if not self.is_streaming or (self.event_handler and self.event_handler.offline):
            return None, None, None

        try:
            image_list = self.cl.DeviceStreamRead(self.handle, 2000)
            if len(image_list) < 2:
                return None, None, None

            color_frame = None
            depth_frame = None
            for f in image_list:
                if f.streamID == PERCIPIO_STREAM_COLOR: color_frame = f
                elif f.streamID == PERCIPIO_STREAM_DEPTH: depth_frame = f

            if color_frame and depth_frame:
                # 1. Map depth to color coordinate system
                self.cl.DeviceStreamMapDepthImageToColorCoordinate(
                    self.calib_depth, depth_frame, self.scale_unit,
                    self.calib_color, color_frame.width, color_frame.height,
                    self.img_registration_depth
                )

                # 2. Decode RGB image
                self.cl.DeviceStreamImageDecode(color_frame, self.rgb_image)
                
                # === Raw Image ===
                color_arr = self.rgb_image.as_nparray().copy()
                # =================

                # 3. Map registered depth to Point3D using color calibration
                # Registration result is already in color space, so we use scale=1.0 and color_calib
                self.cl.DeviceStreamMapDepthImageToPoint3D(
                    self.img_registration_depth, self.calib_color, 1.0, self.pointcloud_arr
                )

                # 4. Render depth for visualization
                self.cl.DeviceStreamDepthRender(self.img_registration_depth, self.depth_render)
                depth_arr = self.depth_render.as_nparray().copy()
                
                # === Mirror Correction (Flip RGB Only) ===
                if self.flip_code is not None:
                    # cv2.flip code: 1=Horizontal, 0=Vertical, -1=Both
                    color_arr = cv2.flip(color_arr, self.flip_code)
                    # Note: We do NOT flip depth/p3d here, we handle coordinate mapping in get_3d_point
                # =========================================

                return color_arr, depth_arr, self.pointcloud_arr

            return None, None, None
        except Exception as e:
            print(f"Tycam: Frame Exception - {e}")
            return None, None, None

    def get_3d_point(self, u, v, p3d_obj=None):
        p3d_list = p3d_obj if p3d_obj is not None else self.pointcloud_arr
        if p3d_list is None:
            return None

        u, v = int(u), int(v)
        
        # === Handle Coordinate Mapping for Flipped Image ===
        if self.flip_code is not None:
            if self.flip_code == 1: # Horizontal Flip
                u = self.width - 1 - u
            elif self.flip_code == 0: # Vertical Flip
                v = self.height - 1 - v
            elif self.flip_code == -1: # Both
                u = self.width - 1 - u
                v = self.height - 1 - v
        # ===================================================

        if u < 0 or u >= self.width or v < 0 or v >= self.height:
            return None

        index = v * self.width + u
        if index < 0 or index >= p3d_list.size():
            return None

        try:
            p3d = p3d_list.get_value(index)
            x, y, z = p3d.getX(), p3d.getY(), p3d.getZ()

            if z == 0 or np.isnan(z) or z > 10000:
                return None
            
            return (x, y, z)
        except:
            return None
