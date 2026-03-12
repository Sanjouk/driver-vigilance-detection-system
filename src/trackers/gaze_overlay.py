import cv2
import mediapipe as mp
import tkinter as tk
import threading

# --- SETTINGS ---
CIRCLE_SIZE = 30
CIRCLE_COLOR = "red"
SMOOTHING = 8  # Increase this if the circle is too "jumpy"


class GazeOverlay:
    def __init__(self):
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)

        # Cross-platform transparency fix
        try:
            # Try macOS/Linux transparency
            self.root.attributes("-transparent", True)
        except tk.TclError:
            # Fallback: make the window slightly transparent overall
            self.root.attributes("-alpha", 0.8)

        # Set background to a color we won't use, or black
        self.root.config(bg="systemTransparent" if "darwin" in self.root.tk.call("tk", "windowingsystem") else "black")

        # Create the circle drawing
        self.canvas = tk.Canvas(self.root, width=CIRCLE_SIZE, height=CIRCLE_SIZE,
                                bg="black", highlightthickness=0)
        # On macOS, "systemTransparent" allows the canvas to be clear
        if "darwin" in self.root.tk.call("tk", "windowingsystem"):
            self.canvas.config(bg="systemTransparent")
            self.root.config(bg="systemTransparent")

        self.canvas.pack()
        self.canvas.create_oval(2, 2, CIRCLE_SIZE - 2, CIRCLE_SIZE - 2, fill=CIRCLE_COLOR, outline="white", width=2)

        self.current_x, self.current_y = 0, 0

        self.thread = threading.Thread(target=self.track_eyes, daemon=True)
        self.thread.start()
        self.update_position()
        self.root.mainloop()

    def track_eyes(self):
        cam = cv2.VideoCapture(0)
        face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()

        while True:
            success, frame = cam.read()
            if not success: continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            output = face_mesh.process(rgb_frame)

            if output.multi_face_landmarks:
                landmarks = output.multi_face_landmarks[0].landmark

                # The iris landmark
                iris = landmarks[474]

                # These coordinates are normalized (0.0 to 1.0)
                # We multiply by screen dimensions to get the pixel location
                target_x = screen_w * iris.x
                target_y = screen_h * iris.y

                # Exponential Moving Average for smoothing
                self.current_x += (target_x - self.current_x) / SMOOTHING
                self.current_y += (target_y - self.current_y) / SMOOTHING

    def update_position(self):
        # Center the window on the coordinates
        pos_x = int(self.current_x - (CIRCLE_SIZE / 2))
        pos_y = int(self.current_y - (CIRCLE_SIZE / 2))
        self.root.geometry(f"{CIRCLE_SIZE}x{CIRCLE_SIZE}+{pos_x}+{pos_y}")
        self.root.after(10, self.update_position)


if __name__ == "__main__":
    GazeOverlay()