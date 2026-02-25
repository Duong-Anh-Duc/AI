import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import os
import threading
import sys

face_proc = None
behavior_proc = None
is_dark_mode = False  # Tracks current theme state

def run_face_detection(btn_face=None):
    global face_proc
    script = "face-try.py"
    if not os.path.exists(script):
        messagebox.showerror("Error", f"Script '{script}' not found.")
        return
    if btn_face:
        btn_face.config(state=tk.DISABLED)
    try:
        face_proc = subprocess.Popen([sys.executable, script], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        def check_proc():
            try:
                stdout, stderr = face_proc.communicate()
                exit_code = face_proc.returncode
                if exit_code != 0:
                    error_msg = stderr.decode() if stderr else "Unknown error"
                    messagebox.showerror("Face Detection Error", f"face-try.py exited with code {exit_code}:\n{error_msg}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to run face detection:\n{e}")
            finally:
                if btn_face:
                    btn_face.config(state=tk.NORMAL)
        threading.Thread(target=check_proc, daemon=True).start()
    except Exception as e:
        messagebox.showerror("Error", f"Failed to start face detection:\n{e}")
        if btn_face:
            btn_face.config(state=tk.NORMAL)

def run_blink_detection(btn_blink=None):
    script = "blinkDetect.py"
    if not os.path.exists(script):
        messagebox.showerror("Error", f"Script '{script}' not found.")
        return
    if btn_blink:
        btn_blink.config(state=tk.DISABLED)
    def call_script():
        try:
            subprocess.call([sys.executable, script])
        except Exception as e:
            messagebox.showerror("Error", f"Failed to run blink detection:\n{e}")
        finally:
            if btn_blink:
                btn_blink.config(state=tk.NORMAL)
    threading.Thread(target=call_script, daemon=True).start()


def run_behavior_detector(btn=None, use_yolo=True):
    """Chạy Behavior Detector tích hợp YOLO + MediaPipe + Dlib"""
    global behavior_proc
    script = "behavior_detector.py"
    if not os.path.exists(script):
        messagebox.showerror("Error", f"Script '{script}' not found.")
        return
    # Dừng process cũ nếu đang chạy
    if behavior_proc and behavior_proc.poll() is None:
        behavior_proc.terminate()
    if btn:
        btn.config(state=tk.DISABLED)
    args = [sys.executable, script]
    if not use_yolo:
        args.append("--no-yolo")
    try:
        behavior_proc = subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        def check_proc():
            try:
                stdout, stderr = behavior_proc.communicate()
                if behavior_proc.returncode not in (0, None):
                    err = stderr.decode(errors='replace') if stderr else "Unknown error"
                    # Chỉ hiện lỗi nếu không phải do người dùng tắt
                    if "KeyboardInterrupt" not in err and behavior_proc.returncode != -15:
                        messagebox.showerror("Behavior Detector Error",
                            f"Thoát với code {behavior_proc.returncode}:\n{err[-600:]}")
            except Exception as e:
                messagebox.showerror("Error", f"Lỗi:\n{e}")
            finally:
                if btn:
                    btn.config(state=tk.NORMAL)
        threading.Thread(target=check_proc, daemon=True).start()
    except Exception as e:
        messagebox.showerror("Error", f"Không thể khởi động:\n{e}")
        if btn:
            btn.config(state=tk.NORMAL)

def toggle_theme(root, frame, toggle_btn):
    global is_dark_mode

    if is_dark_mode:
        # Switch to light mode
        root.configure(bg="#f0f0f0")
        frame.configure(style="Light.TFrame")
        toggle_btn.config(text="Switch to Dark Mode")
        ttk.Style().configure('TButton', background="#ffffff", foreground="#000000")
    else:
        # Switch to dark mode
        root.configure(bg="#2e2e2e")
        frame.configure(style="Dark.TFrame")
        toggle_btn.config(text="Switch to Light Mode")
        ttk.Style().configure('TButton', background="#444444", foreground="#ffffff")

    is_dark_mode = not is_dark_mode

def on_quit(root):
    if face_proc and face_proc.poll() is None:
        face_proc.terminate()
    if behavior_proc and behavior_proc.poll() is None:
        behavior_proc.terminate()
    root.destroy()

def main():
    root = tk.Tk()
    root.title("Classroom Attention Monitor – CAM")
    root.geometry("580x520")
    root.configure(bg="#f0f0f0")

    style = ttk.Style()
    style.theme_use("clam")

    # Frame styles
    style.configure("Light.TFrame", background="#f0f0f0")
    style.configure("Dark.TFrame", background="#2e2e2e")
    style.configure("TButton",
                    font=('Segoe UI', 12, 'bold'),
                    padding=10,
                    borderwidth=1,
                    relief="raised")
    style.configure("Accent.TButton",
                    font=('Segoe UI', 13, 'bold'),
                    padding=12)

    frame = ttk.Frame(root, padding=20, style="Light.TFrame")
    frame.pack(expand=True)

    # ── Tiêu đề ───────────────────────────────────────────────────
    lbl_title = tk.Label(frame,
        text="🎓  Classroom Attention Monitor",
        font=('Segoe UI', 15, 'bold'),
        bg="#f0f0f0", fg="#222222")
    lbl_title.grid(row=0, column=0, columnspan=2, pady=(0, 10))

    # ── Nút cũ ────────────────────────────────────────────────────
    lbl_basic = tk.Label(frame, text="Basic Detectors",
        font=('Segoe UI', 9), bg="#f0f0f0", fg="#666666")
    lbl_basic.grid(row=1, column=0, columnspan=2)

    btn_face = ttk.Button(frame, text="👤  Face Detection")
    btn_face.config(command=lambda: run_face_detection(btn_face))
    btn_face.grid(row=2, column=0, padx=10, pady=8, sticky="ew")

    btn_blink = ttk.Button(frame, text="👁  Blink / Drowsy")
    btn_blink.config(command=lambda: run_blink_detection(btn_blink))
    btn_blink.grid(row=2, column=1, padx=10, pady=8, sticky="ew")

    # ── Dấu phân cách ─────────────────────────────────────────────
    sep = ttk.Separator(frame, orient='horizontal')
    sep.grid(row=3, column=0, columnspan=2, sticky="ew", pady=10)

    # ── Nút Behavior Detector mới ──────────────────────────────────
    lbl_adv = tk.Label(frame, text="Advanced – Student Behavior Detector (YOLO + Dlib)",
        font=('Segoe UI', 9), bg="#f0f0f0", fg="#333399")
    lbl_adv.grid(row=4, column=0, columnspan=2)

    btn_behavior = ttk.Button(frame,
        text="🔍  Behavior Detector  (YOLO + Dlib)",
        style="Accent.TButton")
    btn_behavior.config(command=lambda: run_behavior_detector(btn_behavior, use_yolo=True))
    btn_behavior.grid(row=5, column=0, columnspan=2,
                      padx=10, pady=6, sticky="ew")

    btn_behavior_noyolo = ttk.Button(frame,
        text="🔍  Behavior Detector  (Dlib only, no YOLO)")
    btn_behavior_noyolo.config(
        command=lambda: run_behavior_detector(btn_behavior_noyolo, use_yolo=False))
    btn_behavior_noyolo.grid(row=6, column=0, columnspan=2,
                             padx=10, pady=4, sticky="ew")

    # Mở giao diện app_gui.py (camera + dashboard tích hợp)
    def open_app_gui():
        import subprocess, sys
        subprocess.Popen([sys.executable, "app_gui.py"])

    btn_gui = ttk.Button(frame,
        text="🖥  Mở Giao Diện Giám Sát (UI Dashboard)",
        style="Accent.TButton")
    btn_gui.config(command=open_app_gui)
    btn_gui.grid(row=7, column=0, columnspan=2,
                 padx=10, pady=6, sticky="ew")

    # Chú thích hành vi phát hiện
    note = (
        "Phát hiện học sinh: 😴 Ngủ gật  💤 Microsleep  🥱 Ngáp  "
        "👇 Cúi đầu  👀 Quay đầu  📱 Điện thoại  👥 Nhiều người"
    )
    lbl_note = tk.Label(frame, text=note,
        font=('Segoe UI', 8), bg="#f0f0f0", fg="#555555",
        wraplength=500, justify="center")
    lbl_note.grid(row=8, column=0, columnspan=2, pady=(4, 0))

    sep2 = ttk.Separator(frame, orient='horizontal')
    sep2.grid(row=9, column=0, columnspan=2, sticky="ew", pady=10)

    # ── Controls ──────────────────────────────────────────────────
    btn_toggle = ttk.Button(frame, text="🌙  Switch to Dark Mode")
    btn_toggle.config(command=lambda: toggle_theme(root, frame, btn_toggle))
    btn_toggle.grid(row=10, column=0, padx=10, pady=4, sticky="ew")

    btn_quit = ttk.Button(frame, text="✖  Quit",
                          command=lambda: on_quit(root))
    btn_quit.grid(row=10, column=1, padx=10, pady=4, sticky="ew")

    root.mainloop()

if __name__ == "__main__":
    main()