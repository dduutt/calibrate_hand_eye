import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R

class HandEyeCalibration:
    def __init__(self):
        self.R_gripper2base = []
        self.t_gripper2base = []
        self.R_target2cam = []
        self.t_target2cam = []

    def add_sample(self, robot_pos, rvec, tvec):
        """
        robot_pos: dict {'X', 'Y', 'Z', 'A', 'B', 'C'} in mm and degrees
        rvec, tvec: from cv2.solvePnP (target to camera)
        """
        # ✅ 1. Robot: Gripper -> Base (directly from $POS_ACT)
        # KUKA Euler A=Z, B=Y, C=X
        euler_abc = [robot_pos['A'], robot_pos['B'], robot_pos['C']]
        R_g2b = R.from_euler('ZYX', euler_abc, degrees=True).as_matrix()
        t_g2b = np.array([robot_pos['X'], robot_pos['Y'], robot_pos['Z']])

        self.R_gripper2base.append(R_g2b)
        self.t_gripper2base.append(t_g2b)

        # ✅ 2. Vision: Target -> Camera
        # tvec is usually (3,1), flatten to (3,) for consistency
        R_t2c, _ = cv2.Rodrigues(rvec)
        self.R_target2cam.append(R_t2c)
        self.t_target2cam.append(tvec.flatten())

    def calibrate(self, method=cv2.CALIB_HAND_EYE_TSAI):
        if len(self.R_gripper2base) < 3:
            raise ValueError("Need at least 3 samples.")

        # cv2.calibrateHandEye returns R_cam2gripper, t_cam2gripper
        R_c2g, t_c2g = cv2.calibrateHandEye(
            self.R_gripper2base,
            self.t_gripper2base,
            self.R_target2cam,
            self.t_target2cam,
            method=method
        )

        # --- Calculate RMSE (Consistency Check) ---
        # Theory: T_base2target = T_base2gripper * T_gripper2camera * T_camera2target
        # Since the target (checkerboard) is fixed in the world, T_base2target should be constant for all samples.
        # We compute T_base2target for each sample and check the deviation of the translation part.
        
        T_g2c = np.eye(4)
        T_g2c[:3, :3] = R_c2g
        T_g2c[:3, 3] = t_c2g.flatten()
        
        t_base_targets = []
        
        for i in range(len(self.R_gripper2base)):
            # T_base2gripper
            T_b2g = np.eye(4)
            T_b2g[:3, :3] = self.R_gripper2base[i]
            T_b2g[:3, 3] = self.t_gripper2base[i].flatten()
            
            # T_camera2target (This is T_t2c from PnP directly)
            # P_cam = R_t2c * P_target + t_t2c => T_camera_from_target
            T_c2t = np.eye(4) # Actually T_camera_from_target (transforms point in Target to Camera)
            T_c2t[:3, :3] = self.R_target2cam[i]
            T_c2t[:3, 3] = self.t_target2cam[i].flatten()
            
            # Chain: Base <- Gripper <- Camera <- Target
            T_b2t = T_b2g @ T_g2c @ T_c2t
            t_base_targets.append(T_b2t[:3, 3])

        t_base_targets = np.array(t_base_targets)
        mean_t = np.mean(t_base_targets, axis=0)
        errors = np.linalg.norm(t_base_targets - mean_t, axis=1)
        rmse = np.sqrt(np.mean(errors**2))
        
        # --- 详细偏差报告 ---
        print("\n" + "="*30)
        print("样本偏差报告 (Sample Error Report)")
        print("-" * 30)
        for i, err in enumerate(errors):
            print(f"样本 {i+1}: 偏差 = {err:.4f} mm")
        
        worst_idx = np.argmax(errors)
        print("-" * 30)
        print(f"提示: 样本 {worst_idx + 1} 误差最大 ({errors[worst_idx]:.4f} mm)")
        print("="*30 + "\n")

        # Optional: Print result for debug
        euler_cam2gripper = R.from_matrix(R_c2g).as_euler('ZYX', degrees=True)
        print(f"Calibrated Camera-to-Gripper (A,B,C): {euler_cam2gripper}")
        print(f"Overall RMSE: {rmse:.4f} mm")

        return R_c2g, t_c2g, rmse

    def rotation_matrix_to_kuka_euler(self, R_matrix):
        """
        Convert 3x3 rotation matrix to KUKA Euler angles (A, B, C) in degrees.
        KUKA convention: Z(A) -> Y(B) -> X(C) intrinsic rotations.
        """
        return R.from_matrix(R_matrix).as_euler('ZYX', degrees=True)
