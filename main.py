import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
import numpy as np
import time
import json
import os

from camera_interface import TycamInterface
from kuka_interface import KukaEKIInterface
from calibration_logic import HandEyeCalibration

class CalibrationApp:
    def __init__(self, window):
        self.window = window
        self.window.title("图漾-库卡手眼标定工具 (检测 -> 确认 -> 保存)")
        self.window.geometry("1280x850")

        self.cam = TycamInterface()
        self.kuka = KukaEKIInterface()
        
        self.samples = [] 
        self.pending_sample = None # Store the temporarily located sample
        self.user_editing = False # Flag to pause auto-updates when typing

        self._setup_ui()
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.status_loop() 
        
        # 创建图片保存目录
        if not os.path.exists("captures"):
            os.makedirs("captures")

    def on_closing(self):
        """Handle application exit: safely close camera and robot connections"""
        if messagebox.askokcancel("退出", "确定要退出标定工具吗?"):
            print("Tycam: Shutting down safely...")
            
            # 1. 隐藏窗口，让用户感觉程序已关闭，并停止 UI 循环
            self.window.withdraw()
            
            # 2. 在后台尝试释放硬件
            try:
                if hasattr(self, 'cam') and self.cam.is_streaming:
                    self.cam.close()
                if hasattr(self, 'kuka') and self.kuka.running:
                    self.kuka.disconnect()
            except: 
                pass
            
            print("Tycam: All resources released. Exiting.")
            # 3. 彻底退出进程，防止后台线程残留导致卡住
            import os
            os._exit(0)

    def _on_entry_focus_in(self, event):
        self.user_editing = True

    def _on_entry_focus_out(self, event):
        self.user_editing = False

    def _setup_ui(self):
        self.main_paned = ttk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        self.main_paned.pack(fill=tk.BOTH, expand=True)

        # Left: Image Display (Static)
        self.left_frame = ttk.Frame(self.main_paned)
        self.main_paned.add(self.left_frame, weight=3)
        self.canvas = tk.Canvas(self.left_frame, bg="#333333")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Info Overlay
        self.lbl_info = tk.Label(self.left_frame, text="No Data", bg="black", fg="lime", font=("Consolas", 10), justify=tk.LEFT)
        self.lbl_info.place(relx=0.02, rely=0.02, anchor=tk.NW)

        # 鼠标点击绑定
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # Right: Controls
        self.right_frame = ttk.Frame(self.main_paned)
        self.main_paned.add(self.right_frame, weight=1)

        # 1. Connection
        conn_group = ttk.LabelFrame(self.right_frame, text="系统连接")
        conn_group.pack(fill=tk.X, padx=5, pady=5)
        
        btn_frame = ttk.Frame(conn_group)
        btn_frame.pack(fill=tk.X)
        self.btn_cam = ttk.Button(btn_frame, text="连接相机", command=self.toggle_camera)
        self.btn_cam.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        self.btn_rob = ttk.Button(btn_frame, text="连接机器人", command=self.toggle_robot)
        self.btn_rob.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        self.lbl_status = ttk.Label(conn_group, text="状态: 未连接", foreground="gray")
        self.lbl_status.pack(pady=2)

        # === Manual Robot Pose Input ===
        pose_group = ttk.LabelFrame(self.right_frame, text="机器人位姿输入 (手动)")
        pose_group.pack(fill=tk.X, padx=5, pady=5)
        
        self.ent_pose = {}
        pose_frame = ttk.Frame(pose_group)
        pose_frame.pack(padx=2, pady=2)
        
        row1 = ttk.Frame(pose_frame); row1.pack(fill=tk.X)
        row2 = ttk.Frame(pose_frame); row2.pack(fill=tk.X)
        
        # X, Y, Z
        for i, axis in enumerate(['X', 'Y', 'Z']):
            f = ttk.Frame(row1)
            f.pack(side=tk.LEFT, padx=2, expand=True)
            ttk.Label(f, text=axis).pack(side=tk.LEFT)
            e = ttk.Entry(f, width=10)
            e.insert(0, "0.0")
            e.pack(side=tk.LEFT)
            e.bind("<FocusIn>", self._on_entry_focus_in)
            e.bind("<FocusOut>", self._on_entry_focus_out)
            self.ent_pose[axis] = e
            
        # A, B, C
        for i, axis in enumerate(['A', 'B', 'C']):
            f = ttk.Frame(row2)
            f.pack(side=tk.LEFT, padx=2, expand=True)
            ttk.Label(f, text=axis).pack(side=tk.LEFT)
            e = ttk.Entry(f, width=10)
            e.insert(0, "0.0")
            e.pack(side=tk.LEFT)
            e.bind("<FocusIn>", self._on_entry_focus_in)
            e.bind("<FocusOut>", self._on_entry_focus_out)
            self.ent_pose[axis] = e
        # ================================

        # 1.5 Chessboard Config
        board_group = ttk.LabelFrame(self.right_frame, text="棋盘格配置 (内角点数量)")
        board_group.pack(fill=tk.X, padx=5, pady=5)
        cfg_frame = ttk.Frame(board_group)
        cfg_frame.pack(padx=5, pady=5)
        ttk.Label(cfg_frame, text="角点数量 (宽 x 高):").grid(row=0, column=0, sticky=tk.W)
        self.ent_w = ttk.Entry(cfg_frame, width=5); self.ent_w.insert(0, "11"); self.ent_w.grid(row=0, column=1, padx=2)
        ttk.Label(cfg_frame, text="x").grid(row=0, column=2)
        self.ent_h = ttk.Entry(cfg_frame, width=5); self.ent_h.insert(0, "8"); self.ent_h.grid(row=0, column=3, padx=2)
        ttk.Label(cfg_frame, text="格子尺寸 (mm):").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.ent_size = ttk.Entry(cfg_frame, width=12); self.ent_size.insert(0, "30.0"); self.ent_size.grid(row=1, column=1, columnspan=3, sticky=tk.W, padx=2)

        # 2. Data Collection
        data_group = ttk.LabelFrame(self.right_frame, text="标定采样数据")
        data_group.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Step 1: Locate
        self.btn_locate = ttk.Button(data_group, text="1. 检测标定板 (拍摄快照)", command=self.locate_board)
        self.btn_locate.pack(fill=tk.X, padx=5, pady=5)
        
        # Step 2: Add
        self.btn_add = ttk.Button(data_group, text="2. 添加到列表 (确认为有效点)", command=self.add_pending_sample, state=tk.DISABLED)
        self.btn_add.pack(fill=tk.X, padx=5, pady=5)

        # Robot Control (Step 3)
        ctrl_frame = ttk.Frame(data_group)
        ctrl_frame.pack(fill=tk.X, padx=5, pady=5)
        self.btn_next = ttk.Button(ctrl_frame, text="3. 下一个标定点 (Cmd 50)", command=self.move_to_next)
        self.btn_next.pack(fill=tk.X)

        cols = ("id", "rx", "ry", "rz", "ra", "rb", "rc")
        self.tree = ttk.Treeview(data_group, columns=cols, show="headings", height=8)
        self.tree.heading("id", text="#"); self.tree.column("id", width=30)
        for c in cols[1:]: self.tree.heading(c, text=c.upper()); self.tree.column(c, width=50)
        self.tree.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        sub_ctrl = ttk.Frame(data_group)
        sub_ctrl.pack(fill=tk.X)
        ttk.Button(sub_ctrl, text="加载历史数据", command=self.load_samples).pack(side=tk.LEFT, padx=5, pady=2, expand=True)
        ttk.Button(sub_ctrl, text="删除选中", command=self.delete_sample).pack(side=tk.LEFT, padx=5, pady=2, expand=True)
        ttk.Button(sub_ctrl, text="清空全部", command=self.clear_samples).pack(side=tk.LEFT, padx=5, pady=2, expand=True)

        # 3. Calculation & Verification
        res_group = ttk.LabelFrame(self.right_frame, text="结果计算与验证")
        res_group.pack(fill=tk.X, padx=5, pady=5)
        
        # --- Add Safety Offsets ---
        verify_cfg = ttk.Frame(res_group)
        verify_cfg.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(verify_cfg, text="执行器长度(mm):").grid(row=0, column=0, sticky=tk.W)
        self.ent_tool_l = ttk.Entry(verify_cfg, width=10); self.ent_tool_l.insert(0, "0.0"); self.ent_tool_l.grid(row=0, column=1, padx=2)
        ttk.Label(verify_cfg, text="安全Z偏移(mm):").grid(row=1, column=0, sticky=tk.W)
        self.ent_z_safe = ttk.Entry(verify_cfg, width=10); self.ent_z_safe.insert(0, "50.0"); self.ent_z_safe.grid(row=1, column=1, padx=2)
        # --------------------------

        ttk.Button(res_group, text="计算手眼标定矩阵", command=self.calculate).pack(fill=tk.X, padx=5, pady=2)
        self.txt_result = tk.Text(res_group, height=6, width=40, font=("Consolas", 9))
        self.txt_result.pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(res_group, text="保存结果 (Result.json)", command=self.save_result).pack(fill=tk.X, padx=5, pady=2)

    def get_board_cfg(self):
        try: return (int(self.ent_w.get()), int(self.ent_h.get())), float(self.ent_size.get())
        except: return None, None

    def toggle_camera(self):
        if not self.cam.is_streaming:
            if self.cam.open(): self.btn_cam.config(text="断开相机"); self.lbl_status.config(text="相机已连接", foreground="green")
            else: messagebox.showerror("错误", "相机打开失败")
        else: self.cam.close(); self.btn_cam.config(text="连接相机"); self.lbl_status.config(text="相机已断开", foreground="gray")

    def toggle_robot(self):
        if not self.kuka.running:
            if self.kuka.connect(): 
                self.btn_rob.config(text="停止服务")
                self.lbl_status.config(text="服务已启动 (等待机器人连接...)", foreground="orange")
            else: 
                messagebox.showerror("错误", "机器人服务器启动失败")
        else: 
            self.kuka.disconnect()
            self.btn_rob.config(text="连接机器人")
            self.lbl_status.config(text="状态: 未连接", foreground="gray")

    def _get_transform_matrix(self, x, y, z, a, b, c):
        """
        Convert KUKA pose (X, Y, Z, A, B, C) to a 4x4 transformation matrix.
        KUKA convention: A->Z, B->Y, C->X (Intrinsic ZYX)
        """
        from scipy.spatial.transform import Rotation as R
        # KUKA A, B, C are in degrees. Order: A=Z, B=Y, C=X
        # Note: Scipy's 'ZYX' matches KUKA's A, B, C order
        rotation = R.from_euler('ZYX', [a, b, c], degrees=True)
        T = np.eye(4)
        T[:3, :3] = rotation.as_matrix()
        T[:3, 3] = [x, y, z]
        return T

    def _fetch_clean_image(self):
        if not self.cam.is_streaming: return None
        color, depth, p3d = self.cam.get_frame()
        if color is None: 
            return None
        
        try:
            # Ensure the image is in the correct shape
            if color.ndim == 1:
                color = color.reshape((self.cam.height, self.cam.width, 3))
            
            return np.ascontiguousarray(color, dtype=np.uint8)
        except Exception as e:
            print(f"Fetch Image Error: {e}")
            return None

    def _display_image(self, img_bgr):
        if img_bgr is None: return
        img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw>1 and ch>1: img = img.resize((cw, ch), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(image=img)
        self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)

    def locate_board(self):
        """第 1 步：拍照 + 检测 + 深度校验 (暂不保存)"""
        self.pending_sample = None
        self.btn_add.config(state=tk.DISABLED)
        self.lbl_info.config(text="")

        # 1. 获取图像和配准后的点云
        color, depth, p3d_obj = self.cam.get_frame()
        if color is None: 
            messagebox.showwarning("失败", "获取图像失败")
            return
        
        # 保存当前点云数据，供鼠标点击查询使用
        self.last_p3d_data = p3d_obj 

        pattern, psize = self.get_board_cfg()
        if not pattern: return

        # 2. 棋盘格检测
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
        ret, corners = cv2.findChessboardCorners(gray, pattern, flags)
        
        if not ret:
            self._display_image(color)
            self.lbl_info.config(text="未发现棋盘格", fg="red")
            return

        corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        
        # 3. 位姿解算 (PnP) - 使用 SDK 硬件内参
        objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2); objp *= psize
        K = self.cam.get_intrinsic_matrix()
        D = self.cam.get_distortion_coeffs()
        ret_pnp, rvec, tvec = cv2.solvePnP(objp, corners_sub, K, D)
        
        if not ret_pnp: return

        # 4. 深度校验 (核心优化：利用 SDK 配准后的 3D 数据)
        # 获取标定板原点 (Top-Left) 的像素坐标，与 solvePnP 的 tvec 对齐
        mid_idx = 0 
        u_mid, v_mid = corners_sub[mid_idx][0]
        # 从配准的点云中直接提取 3D 坐标
        real_p3d = self.cam.get_3d_point(u_mid, v_mid, p3d_obj)
        
        z_pnp = tvec[2][0]
        z_sensor = real_p3d[2] if real_p3d else 0
        diff = abs(z_pnp - z_sensor)

        # 暂存原始图像供后续保存
        self.raw_color_to_save = color.copy()

        # 5. UI 显示与状态更新
        cv2.drawChessboardCorners(color, pattern, corners_sub, True)
        
        # === 仅标记用于深度比对的原点 (第0点) ===
        try:
            pt_origin = tuple(corners_sub[0][0].astype(int))
            cv2.circle(color, pt_origin, 10, (0, 0, 255), -1) # 实心红点
            cv2.putText(color, "Origin(0)", (pt_origin[0]+15, pt_origin[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        except: pass
        # ==========================================

        self._display_image(color)

        # Read from Manual Input
        try:
            rob_pos = {
                'X': float(self.ent_pose['X'].get()),
                'Y': float(self.ent_pose['Y'].get()),
                'Z': float(self.ent_pose['Z'].get()),
                'A': float(self.ent_pose['A'].get()),
                'B': float(self.ent_pose['B'].get()),
                'C': float(self.ent_pose['C'].get())
            }
        except ValueError:
            messagebox.showwarning("输入错误", "请输入有效的机器人位姿数值 (XYZABC)")
            return

        info = f"检测成功!\n"
        info += f"PnP 深度: {z_pnp:.1f} mm\n"
        info += f"传感器深度: {z_sensor:.1f} mm\n"
        info += f"偏差: {diff:.2f} mm\n"
        
        if diff > 5.0 and z_sensor > 0: # 偏差超过 5mm 预警
            self.lbl_info.config(text=info + "【警告：偏差过大】", fg="orange")
        else:
            self.lbl_info.config(text=info, fg="lime")
        
        # 暂存样本
        self.pending_sample = {"robot": rob_pos, "rvec": rvec, "tvec": tvec}
        self.btn_add.config(state=tk.NORMAL)

    def add_pending_sample(self):
        """Step 2: Confirm and Save"""
        if self.pending_sample:
            # Re-read Robot Pose from UI to capture any manual edits made after "Locate"
            try:
                current_rob_pos = {
                    'X': float(self.ent_pose['X'].get()),
                    'Y': float(self.ent_pose['Y'].get()),
                    'Z': float(self.ent_pose['Z'].get()),
                    'A': float(self.ent_pose['A'].get()),
                    'B': float(self.ent_pose['B'].get()),
                    'C': float(self.ent_pose['C'].get())
                }
                # Update the pending sample with the latest UI values
                self.pending_sample['robot'] = current_rob_pos
            except ValueError:
                messagebox.showwarning("输入错误", "机器人位姿数值无效，无法保存。")
                return

            # --- 保存原始图片 ---
            sample_id = len(self.samples) + 1
            img_filename = f"captures/sample_{sample_id}_{time.strftime('%H%M%S')}.png"
            if hasattr(self, 'raw_color_to_save'):
                cv2.imwrite(img_filename, self.raw_color_to_save)
                self.pending_sample['image_path'] = img_filename
            # --------------------

            self.samples.append(self.pending_sample)
            self._refresh_list()
            self.pending_sample = None
            self.btn_add.config(state=tk.DISABLED)
            self.lbl_info.config(text="Sample Saved!", fg="cyan")

    def move_to_next(self):
        """控制机器人前往下一个预设点"""
        if self.kuka.is_connected:
            if self.kuka.send_next_point_cmd():
                self.lbl_info.config(text="指令发送成功: 机器人正在移动...", fg="orange")
            else:
                messagebox.showerror("错误", "指令发送失败，请检查通讯。")
        else:
            messagebox.showwarning("警告", "机器人未连接。")

    def load_samples(self):
        """从 JSON 加载历史采集数据"""
        file_path = "hand_eye_data.json"
        if not os.path.exists(file_path):
            messagebox.showwarning("提示", f"未找到历史数据文件: {file_path}")
            return
        
        try:
            with open(file_path, "r", encoding='utf-8') as f:
                data = json.load(f)
            
            loaded_samples = []
            for item in data.get("samples", []):
                s = {
                    "robot": item["robot_pose"],
                    "rvec": np.array(item["camera_3d"]["rvec"]).reshape(3, 1),
                    "tvec": np.array([
                        [item["camera_3d"]["x"]],
                        [item["camera_3d"]["y"]],
                        [item["camera_3d"]["z"]]
                    ])
                }
                loaded_samples.append(s)
            
            self.samples = loaded_samples
            self._refresh_list()
            
            # 如果文件里有标定结果，也顺便加载
            if "calibration_result" in data:
                res = data["calibration_result"]
                self.last_res = {"R": np.array(res["R"]), "T": np.array(res["T"]), "rmse": res["rmse"]}
                msg = f"已加载 {len(self.samples)} 组数据及历史标定结果。"
            else:
                msg = f"已成功加载 {len(self.samples)} 组数据。"
            
            self.lbl_info.config(text=msg, fg="lime")
            messagebox.showinfo("加载成功", msg)
            
        except Exception as e:
            messagebox.showerror("加载失败", f"数据解析错误: {e}")

    def delete_sample(self):
        sel = self.tree.selection()
        if not sel: return
        idx = int(self.tree.item(sel[0])['values'][0]) - 1
        if 0 <= idx < len(self.samples): self.samples.pop(idx); self._refresh_list()

    def clear_samples(self): self.samples = []; self._refresh_list()

    def _refresh_list(self):
        for item in self.tree.get_children(): self.tree.delete(item)
        for i, s in enumerate(self.samples):
            rp = s['robot']
            # Use full precision string representation instead of .1f truncation
            v = (i+1, str(rp['X']), str(rp['Y']), str(rp['Z']), str(rp['A']), str(rp['B']), str(rp['C']))
            self.tree.insert("", tk.END, values=v)

    def calculate(self):
        if len(self.samples) < 3: messagebox.showwarning("Warn", "Need 3+ samples."); return
        solver = HandEyeCalibration()
        for s in self.samples: solver.add_sample(s['robot'], s['rvec'], s['tvec'])
        try:
            R, t, rmse = solver.calibrate()
            res = f"RMSE: {rmse:.4f} mm\n"
            res += f"T (G->C):\n{t.flatten()}\n"
            res += f"R (G->C):\n{R}"
            self.txt_result.delete(1.0, tk.END); self.txt_result.insert(tk.END, res)
            self.last_res = {"R": R.tolist(), "T": t.flatten().tolist(), "rmse": float(rmse)}
        except Exception as e: messagebox.showerror("Error", f"Failed: {e}")

    def save_result(self):
        """保存采集到的 3D 点对数据和标定结果"""
        if not self.samples:
            messagebox.showwarning("警告", "没有可保存的样本数据。")
            return

        # 准备导出数据
        export_data = {
            "metadata": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "sample_count": len(self.samples),
                "camera_intrinsics": {
                    "K": self.cam.get_intrinsic_matrix().tolist(),
                    "D": self.cam.get_distortion_coeffs().tolist()
                }
            },
            "samples": []
        }

        for i, s in enumerate(self.samples):
            # 将 numpy 数组转为 list 方便 JSON 序列化
            sample_item = {
                "id": i + 1,
                "image_path": s.get('image_path', ""),
                "camera_3d": {
                    "x": float(s['tvec'][0][0]),
                    "y": float(s['tvec'][1][0]),
                    "z": float(s['tvec'][2][0]),
                    "rvec": s['rvec'].flatten().tolist()
                },
                "robot_pose": s['robot'] # 已经是 dict 格式 {'X':..., 'Y':...}
            }
            export_data["samples"].append(sample_item)

        # 如果已经计算过结果，也一并存入
        if hasattr(self, 'last_res'):
            export_data["calibration_result"] = {
                "R": self.last_res["R"],
                "T": self.last_res["T"],
                "rmse": self.last_res["rmse"]
            }

        file_path = "hand_eye_data.json"
        try:
            with open(file_path, "w", encoding='utf-8') as f:
                json.dump(export_data, f, indent=4, ensure_ascii=False)
            messagebox.showinfo("保存成功", f"采样数据已保存至: {file_path}")
        except Exception as e:
            messagebox.showerror("保存失败", f"无法写入文件: {e}")

    def status_loop(self):
        if self.kuka.is_connected and "Waiting" in self.lbl_status['text']:
            self.lbl_status.config(text="SUCCESS: Robot Connected!", foreground="green")
            messagebox.showinfo("Connected", "KUKA Robot is now connected to the PC via EKI.")
        
        if self.kuka.running and not self.kuka.is_connected and "SUCCESS" in self.lbl_status['text']:
            self.lbl_status.config(text="Server Started (Waiting for Robot...)", foreground="orange")
            
        # === Auto-update Pose UI from Robot ===
        if self.kuka.is_connected and not self.user_editing:
            pos = self.kuka.get_current_pos()
            # Only update if values are non-zero (valid)
            if any(v != 0 for v in pos.values()):
                for axis, val in pos.items():
                    if axis in self.ent_pose:
                        # Check if user is currently editing? (Hard to detect simply, so we just overwrite for now or check focus)
                        # For simplicity in this CLI context, we overwrite. 
                        # Ideally, we might check if the widget has focus.
                        current_val = self.ent_pose[axis].get()
                        new_val = str(val) # Use full precision
                        # Update only if changed to reduce flickering
                        try:
                            if abs(float(current_val) - val) > 0.0001: # Tighter tolerance check
                                self.ent_pose[axis].delete(0, tk.END)
                                self.ent_pose[axis].insert(0, new_val)
                        except:
                            self.ent_pose[axis].delete(0, tk.END)
                            self.ent_pose[axis].insert(0, new_val)
        # ======================================

        self.window.after(500, self.status_loop)

    def on_canvas_click(self, event):
        """鼠标点击事件：像素 -> 相机 3D -> 机器人基坐标"""
        # 使用最近一次拍摄保存的点云数据，如果没有则尝试获取实时的
        p3d_source = getattr(self, 'last_p3d_data', None)
        
        # 1. 坐标缩放处理 (Canvas -> 原始图像)
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        u = int(event.x * self.cam.width / cw)
        v = int(event.y * self.cam.height / ch)

        # 2. 调用转换逻辑
        res = self.pixel_to_robot_base(u, v, p3d_source)
        
        if res:
            msg = f"点击坐标 (像素): U={u}, V={v}\n"
            msg += f"点云坐标 (相机): X:{res['cam_3d'][0]:.1f}, Y:{res['cam_3d'][1]:.1f}, Z:{res['cam_3d'][2]:.1f} mm\n"
            msg += "----------------------------\n"
            msg += f"机器人基坐标 (Robot Base):\n"
            
            if res['base_3d'] is not None:
                msg += f"X: {res['base_3d'][0]:.2f} mm\n"
                msg += f"Y: {res['base_3d'][1]:.2f} mm\n"
                msg += f"Z: {res['base_3d'][2]:.2f} mm"
            else:
                msg += "X: -- (未标定)\n"
                msg += "Y: -- (未标定)\n"
                msg += "Z: -- (未标定)"
            
            self.lbl_info.config(text=msg, fg="yellow")
            # 在点击处画个小圆圈
            self.canvas.delete("click_mark")
            self.canvas.create_oval(event.x-5, event.y-5, event.x+5, event.y+5, outline="yellow", width=2, tags="click_mark")
        else:
            self.lbl_info.config(text=f"该位置无有效深度数据 (U:{u}, V:{v})", fg="red")

    def pixel_to_robot_base(self, u, v, p3d_obj=None):
        """执行完整的坐标转换链"""
        # A. 获取相机 3D 点 (依靠图漾双目深度)
        p_cam_raw = self.cam.get_3d_point(u, v, p3d_obj)
        if p_cam_raw is None:
            return None
        
        p_cam = np.array([p_cam_raw[0], p_cam_raw[1], p_cam_raw[2], 1.0])
        
        debug_info = []
        debug_info.append(f"\n--- Coordinate Transform Debug ({time.strftime('%H:%M:%S')}) ---")
        debug_info.append(f"1. Pixel ({u}, {v}) -> Cam 3D: {p_cam_raw}")
        
        # B. 检查并加载标定结果
        if not hasattr(self, 'last_res'):
            if os.path.exists("hand_eye_data.json"):
                try:
                    with open("hand_eye_data.json", "r") as f:
                        data = json.load(f)
                        if "calibration_result" in data:
                            res = data["calibration_result"]
                            self.last_res = {
                                "R": np.array(res["R"]), 
                                "T": np.array(res["T"]).flatten()
                            }
                            debug_info.append("2. Loaded Calibration Matrix from JSON.")
                except Exception as e:
                    debug_info.append(f"2. Error loading JSON: {e}")

        # C. 计算机器人坐标 (如果具备条件)
        if hasattr(self, 'last_res'):
            try:
                # 1. 构建手眼矩阵 T_c2g (Cam -> Gripper)
                T_c2g = np.eye(4)
                T_c2g[:3, :3] = self.last_res['R']
                T_c2g[:3, 3] = self.last_res['T']
                debug_info.append(f"3. Hand-Eye Matrix (T_c2g):\n{T_c2g}")

                # 2. 获取当前机器人位姿 T_b2g (Gripper -> Base)
                try:
                    rp = {
                        'X': float(self.ent_pose['X'].get()),
                        'Y': float(self.ent_pose['Y'].get()),
                        'Z': float(self.ent_pose['Z'].get()),
                        'A': float(self.ent_pose['A'].get()),
                        'B': float(self.ent_pose['B'].get()),
                        'C': float(self.ent_pose['C'].get())
                    }
                    debug_info.append(f"4. Current Robot Pose (UI): {rp}")
                except ValueError:
                    debug_info.append("4. UI Error: Invalid numeric values.")
                    return {"cam_3d": p_cam_raw, "base_3d": None}

                T_b2g = self._get_transform_matrix(rp['X'], rp['Y'], rp['Z'], rp['A'], rp['B'], rp['C'])
                debug_info.append(f"5. Robot Base-to-Gripper Matrix (T_b2g):\n{T_b2g}")

                # 3. 级联变换: Base = T_b2g * T_c2g * P_cam
                p_gripper = T_c2g @ p_cam
                debug_info.append(f"6. Point in Gripper Frame: {p_gripper[:3]}")
                
                p_base = T_b2g @ p_gripper
                debug_info.append(f"7. Final Point in Robot Base (Object Position): {p_base[:3]}")
                
                # 4. 计算建议的机器人移动位置 (考虑执行器和安全高度)
                try:
                    tool_l = float(self.ent_tool_l.get())
                    z_safe = float(self.ent_z_safe.get())
                    
                    # 建议位置：X, Y 与物体一致，Z 需要减去执行器长度并加上安全偏移
                    # 注意：如果执行器向下，则 Z_target = Z_object + tool_l + z_safe (取决于坐标系定义，这里先给出物理位置)
                    suggested_z = p_base[2] + tool_l + z_safe
                    debug_info.append(f"8. Suggested Move Z (with tool {tool_l} and safe {z_safe}): {suggested_z:.2f}")
                except:
                    suggested_z = "Error"

                debug_info.append(f"-----------------------------------\n")

                # 将调试信息写入文件
                with open("debug_log.txt", "a", encoding="utf-8") as f:
                    f.write("\n".join(debug_info) + "\n")
                
                print("\n".join(debug_info))

                # 更新 UI 显示 (增加安全提示)
                ui_msg = f"物体基座坐标:\nX:{p_base[0]:.1f} Y:{p_base[1]:.1f} Z:{p_base[2]:.1f}\n"
                if isinstance(suggested_z, float):
                    ui_msg += f"建议移动 Z: {suggested_z:.1f} (含补偿)"
                
                self.lbl_info.config(text=ui_msg, fg="yellow")

                return {"cam_3d": p_cam_raw, "base_3d": p_base[:3]}
            except Exception as e:
                print(f"Transform computation error: {e}")
                import traceback
                traceback.print_exc()
                return {"cam_3d": p_cam_raw, "base_3d": None}
        
        print("2. No calibration result found. Cannot compute Base 3D.")
        return {"cam_3d": p_cam_raw, "base_3d": None}

if __name__ == "__main__":
    root = tk.Tk(); app = CalibrationApp(root); root.mainloop()
