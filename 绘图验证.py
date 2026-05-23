import sys
from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QWidgetItem
from PySide6.QtCore import QTimer
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
import matplotlib
matplotlib.use('QtAgg')
class MatplotlibDemo(QMainWindow):
    def __init__(self, data, data2):
        super().__init__()

        self.fig_interactive = None
        self.ax_interactive = None
        self.canvas_interactive = None
        self.fig = None
        self.ax = None
        self.canvas = None
        self.ani = None

        self.data = data
        self.data2 = data2
        self.current_idx = 0
        self.prd_len = len(data2)
        self.canvas_interactive = None

        self.setWindowTitle("Matplotlib Demo")
        self.setGeometry(100, 100, 800, 600)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.layout = QVBoxLayout(self.central_widget)
        self.setLayout(self.layout)

        self.create_animation()

    def create_animation(self):
        self.fig_anim, self.ax_anim = plt.subplots()
        self.canvas_anim = FigureCanvas(self.fig_anim)
        self.layout.addWidget(self.canvas_anim)

        self.animation_timer = QTimer(self)
        self.animation_timer.timeout.connect(self.update_animation)
        self.animation_timer.start(100)  # 每100毫秒更新一次

    def update_animation(self):
        if self.current_idx < len(self.data):
            # 更新動畫
            x = np.arange(0, self.current_idx + 1, 1)
            y = self.data[:self.current_idx + 1]
            self.ax_anim.clear()
            self.ax_anim.plot(x, y)
            self.canvas_anim.draw()
            self.current_idx += 1
        else:
            # 動畫結束，刪除動畫部件
            self.animation_timer.stop()
            self.layout.removeWidget(self.canvas_anim)
            self.canvas_anim.deleteLater()
            self.create_interactive_plot()

    def create_interactive_plot(self):
        if self.fig_interactive is None:
            self.fig_interactive, self.ax_interactive = plt.subplots()
            self.canvas_interactive = FigureCanvas(self.fig_interactive)
            self.layout.addWidget(self.canvas_interactive)

        # Create interactive plot
        x = np.arange(len(self.data))
        self.ax_interactive.plot(x, self.data)
        self.ax_interactive.set_title("Interactive Plot")
        self.ax_interactive.set_xlabel("X")
        self.ax_interactive.set_ylabel("Y")

        self.canvas_interactive.draw()

        self.plotanimal()

    def create_interactive_plot2(self):
        if self.fig_interactive is None:
            self.create_interactive_plot()

        # Create interactive plot with additional data
        x = np.arange(len(self.data))
        self.ax_interactive.plot(x, self.data2)
        self.ax_interactive.set_title("Interactive Plot")
        self.ax_interactive.set_xlabel("X")
        self.ax_interactive.set_ylabel("Y")

        self.canvas_interactive.draw()

    def plotanimal(self):
        if self.fig_interactive is None:
            self.create_interactive_plot()

        # Create a subplot on the same canvas
        if self.fig is None:
            self.fig = self.fig_interactive
            self.canvas = self.canvas_interactive
            self.ax = self.fig.add_subplot(111)

        # Specify legend labels
        self.ax.plot([], [], 'r-', label='Predicted')
        self.ax.plot(self.data, 'b-', label='Original')
        self.ax.legend()

        # Create animation
        self.ani = FuncAnimation(self.fig, self.update, frames=range(len(self.data2)), blit=True, interval=60)

    def update(self, frame):
        # Simulate progressively adding data
        self.data2[frame] = np.random.rand()

        if not hasattr(self, 'ln2'):
            # Create ln2 on first update call
            self.ln2, = self.ax.plot([], [], 'r-', animated=True, label='Predicted')

        # Update ln2 with updated data and x-axis range
        self.ln2.set_data(range(frame + 1), self.data2[:frame + 1])

        # Stop updating when reaching the end frame
        if frame == len(self.data2) - 1:
            self.layout.removeWidget(self.canvas)
            self.ani.event_source.stop()
            self.ani = None
            self.create_interactive_plot2()

        return self.ln2,


def main():
    app = QApplication(sys.argv)

    # 假設呢度嘅 data 係一個包含要繪製嘅數據點嘅列表
    prd_data = np.random.rand(100)
    org_data = np.random.rand(100) 
    prd_data = prd_data.tolist()
    org_data = org_data.tolist()
    demo = MatplotlibDemo(org_data, prd_data)
    demo.show()

    sys.exit(app.exec())

if __name__ == "__main__":
    main()
