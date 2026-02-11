import socket
import threading
import time
import xml.etree.ElementTree as ET


class KukaEKIInterface:
    def __init__(self, ip="0.0.0.0", port=54610):
        self.ip = ip
        self.port = port
        self.server_socket = None
        self.client_socket = None
        self.is_connected = False
        self.running = False

        self.current_pos = {"X": 0.0, "Y": 0.0, "Z": 0.0, "A": 0.0, "B": 0.0, "C": 0.0}
        self.last_xml_data = ""

    def connect(self):
        if self.running:
            return True

        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind((self.ip, self.port))
            self.server_socket.listen(1)
            self.running = True

            # Start accept thread
            self.accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
            self.accept_thread.start()

            return True
        except Exception as e:
            print(f"KUKA Server Error: {e}")
            return False

    def disconnect(self):
        self.running = False
        self.is_connected = False
        if self.client_socket:
            try:
                self.client_socket.close()
            except:
                pass
        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass
        self.client_socket = None
        self.server_socket = None

    def _accept_loop(self):
        print(f"Listening on {self.ip}:{self.port}...")
        while self.running:
            try:
                if self.server_socket:
                    client, addr = self.server_socket.accept()
                    print(f"KUKA connected: {addr}")
                    self.client_socket = client
                    self.is_connected = True
                    self._receive_loop()
            except Exception as e:
                # print(f"Accept Error: {e}")
                time.sleep(1)

    def _receive_loop(self):
        while self.running and self.is_connected:
            try:
                data = self.client_socket.recv(4096)
                if not data:
                    break
                self._parse_xml(data)
            except:
                break

        print("KUKA disconnected")
        self.is_connected = False
        if self.client_socket:
            self.client_socket.close()
        self.client_socket = None

    def _parse_xml(self, data):
        # 匹配新版 krl.src 发送的 <Robot><CurrentPos>... 结构
        try:
            xml_str = data.decode("utf-8").strip()
            # 有时 EKI 会在 XML 前后加一些非字符数据，过滤掉
            start_idx = xml_str.find("<")
            if start_idx == -1:
                return
            xml_str = xml_str[start_idx:]

            root = ET.fromstring(xml_str)

            # 寻找 CurrentPos 节点
            pos_node = root.find(".//CurrentPos")
            if pos_node is not None:
                for axis in ["X", "Y", "Z", "A", "B", "C"]:
                    val = pos_node.find(axis)
                    if val is not None:
                        self.current_pos[axis] = float(val.text)

                # 收到位置数据后，可以认为是一次成功的通讯同步
                self.last_xml_data = xml_str

        except Exception as e:
            # print(f"XML Parse Error: {e}")
            pass

    def request_position(self):
        # Send Cmd=1 to ask robot to send position
        # XML structure to send: <PC><Cmd>1</Cmd></PC>
        if not self.is_connected:
            return

        xml = "<PC><Cmd>1</Cmd></PC>"
        try:
            self.client_socket.sendall(xml.encode("utf-8"))
        except:
            self.is_connected = False

    def send_next_point_cmd(self):
        """发送命令 50，通知机器人移动到下一个标定点"""
        if not self.is_connected:
            return False

        xml = "<PC><Cmd>50</Cmd></PC>"
        try:
            self.client_socket.sendall(xml.encode("utf-8"))
            return True
        except:
            self.is_connected = False
            return False

    def get_current_pos(self):
        return self.current_pos

    def get_target_pos(self):
        return self.target_pos
