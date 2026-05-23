import sys
from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QWidgetItem
from PySide6.QtCore import QTimer
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
import matplotlib
import mplcyberpunk
import pandas as pd

import os
import argparse
import random
from datetime import datetime
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from exp.exp_large_fewshot_forecast import Exp_Large_Fewshot_forecast
from datetime import datetime, timedelta
import mplcyberpunk
from matplotlib.figure import Figure
from matplotlib.ticker import AutoLocator, MaxNLocator
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QLabel, QHBoxLayout

matplotlib.use('QtAgg')
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.style.use("cyberpunk")
timer = QTimer()
class MatplotlibDemo(QWidget):

    file_dropped = Signal(str)

    def __init__(self, date_list, prd_len, org_data = None, prd_data = None, pred_len=0):
        super().__init__()

        self.fig_interactive = None
        self.ax_interactive = None
        self.canvas_interactive = None
        self.fig = None
        self.ax = None
        self.canvas = None
        self.ani = None
        self.pred_len = pred_len
        self.date_list = date_list
        self.org_data = org_data
        self.prd_data = prd_data
        self.current_idx = 0
        self.prd_len = prd_len
        self.canvas_interactive = None
        self.org_line = None
        self.prd_line = None
        self.animating = False
        self.setWindowTitle("Matplotlib Demo")
        self.setGeometry(100, 100, 800, 600)

        self.initUI()

    def initUI(self):
        self.setAcceptDrops(True)
        self.label = QLabel("拖拽数据文件至此(只支持csv和TXT文件)", self)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setScaledContents(True)

        self.mainlayout = QVBoxLayout(self)
        self.mainlayout.addWidget(self.label)

        self.setLayout(self.mainlayout)
        self.setWindowTitle('文件拖拽示例')
        self.setGeometry(300, 300, 300, 200)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls:
            e.accept()
        else:
            e.ignore()

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls:
            e.accept()
        else:
            e.ignore()

    def dropEvent(self, e):
        if e.mimeData().hasUrls:
            e.setDropAction(Qt.CopyAction)
            e.accept()
            # 获取文件路径
            for url in e.mimeData().urls():
                file_path = url.toLocalFile()
                file_extension = os.path.splitext(file_path)[1].lower()
                if file_extension in [".csv", ".txt"]:
                    self.label.hide()
                    self.file_dropped.emit(file_path)
        else:
            e.ignore()

    def create_plot(self):
        self.animating = False
        if self.fig_interactive is None:
            self.fig_interactive, self.ax_interactive = plt.subplots()
            self.canvas_interactive = FigureCanvas(self.fig_interactive)
            self.mainlayout.addWidget(self.canvas_interactive)
        elif self.canvas_interactive.isHidden():
            self.canvas_interactive.show()

        # Create interactive plot
        x = np.arange(self.prd_len)
        self.ax_interactive.set_title("Timer")
        self.ax_interactive.set_xlabel('time(s)', color='black')
        self.ax_interactive.set_ylabel('data(m)', color='black')
        

        if self.org_data is not None and self.org_line is None:
            self.org_line, = self.ax_interactive.plot(x, self.org_data, label='Original')
        elif self.org_data is not None and self.org_line:
            self.org_line.set_data(x, self.org_data)

        if self.prd_data is not None and self.prd_line is None:
            # Create interactive plot with additional data
            self.prd_line, = self.ax_interactive.plot(x, self.prd_data, label='Predicted')
            self.ax_interactive.legend()
        elif self.prd_data is not None and self.prd_line:
            self.prd_line.set_data(x, self.prd_data)

        # Clear previous cross lines and labels
        if hasattr(self, 'cross_line_label'):
            self.cross_line_label.remove()
        if hasattr(self, 'vertical_line'):
            self.vertical_line.remove()
        if hasattr(self, 'horizontal_line'):
            self.horizontal_line.remove()


        # 十字线标签
        self.cross_line_label = self.ax_interactive.text(0.5, 0.5, '', color='white', fontsize=10, ha='center', va='center', bbox=dict(facecolor='black', edgecolor='none', alpha=0.8))

        # 十字线
        self.vertical_line = self.ax_interactive.axvline(x=0, color='white', linestyle='--', alpha=0.5)
        self.horizontal_line = self.ax_interactive.axhline(y=0, color='white', linestyle='--', alpha=0.5)

        self.fig_interactive.canvas.mpl_connect('scroll_event', self.handle_event)
        self.fig_interactive.canvas.mpl_connect('button_press_event', self.handle_event)
        self.fig_interactive.canvas.mpl_connect('button_release_event', self.handle_event)
        self.fig_interactive.canvas.mpl_connect('motion_notify_event', self.handle_event)

        self.canvas_interactive.draw()


    def create_animation(self):
        if self.animating:
            # 如果动画正在进行中，直接返回，不执行下面的代码
            return
        
        self.animating = True  # 设置动画状态为True，表示动画开始
        if self.canvas_interactive:
            self.canvas_interactive.hide()

        if not self.label.isHidden():
            self.label.hide()
        self.fig_anim, self.ax_anim = plt.subplots()
        self.canvas_anim = FigureCanvas(self.fig_anim)
        self.mainlayout.addWidget(self.canvas_anim)

        self.current_idx = 0  # 初始化动画的当前索引
        self.animation_timer = QTimer(self)
        self.animation_timer.timeout.connect(self.update_animation)
        self.animation_timer.start(10)  # 每100毫秒更新一次

    def update_animation(self):
        if self.current_idx < len(self.org_data):
            # 更新動畫
            x = np.arange(0, self.current_idx + 1, 1)
            if self.prd_data:
                org_y = self.org_data[:self.current_idx + 1]
                prd_y = self.prd_data[:self.current_idx + 1]
                self.ax_anim.clear()
                self.ax_anim.plot(x, org_y)
                self.ax_anim.plot(x, prd_y)
            else:
                y = self.org_data[:self.current_idx + 1]
                self.ax_anim.clear()
                self.ax_anim.plot(x, y)
            self.canvas_anim.draw()
            self.current_idx += 1
        else:
            self.animation_finished()  # 动画结束，调用结束处理方法

    def animation_finished(self):
        # 動畫結束，刪除動畫部件
        self.animating = False
        self.animation_timer.stop()
        self.mainlayout.removeWidget(self.canvas_anim)
        self.canvas_anim.deleteLater()
        self.create_plot()  # 创建新的静态图形


    def handle_event(self, event):
        axtemp = event.inaxes
        if event.name == 'motion_notify_event':
            if axtemp:
                # 更新鼠标位置
                mx = int(event.xdata)
                if mx is not None and 0 <= mx < len(self.date_list):  # 检查鼠标位置是否在DataFrame的范围内
                    my = event.ydata
                    # 更新十字线位置
                    self.vertical_line.set_xdata(mx)
                    self.horizontal_line.set_ydata(my)
                    # 显示时间和数值
                    time = self.date_list[mx]
                    if self.org_data:
                        org_value = self.org_data[mx] if len(self.org_data) >= mx else None
                    else:
                        org_value = None
                    if self.prd_data:
                        prd_value = self.prd_data[mx-self.pred_len] if mx-self.pred_len >= 0 else None
                    else:
                        prd_value = None
                    self.cross_line_label.set_text(f'Time: {time}\noriginal: {org_value}\npredicted: {prd_value}')
                    self.cross_line_label.set_position((mx, my))
                    self.fig_interactive.canvas.draw_idle()
        elif event.button == 'up' or event.button == 'down':
            ax = event.inaxes
            if ax:
                ax.set_xticks([])
                x_min, x_max = ax.get_xlim()
                w = x_max - x_min
                curx = event.xdata
                curXposition = (curx - x_min) / w
                if event.button == 'down':
                    w = w * 1.1
                elif event.button == 'up':
                    w = w / 1.1
                newx = curx - w * curXposition
                ax.set(xlim=(newx, newx + w))
                self.fig_interactive.canvas.draw_idle()

def main():
    app = QApplication(sys.argv)

    # 假设这里的 data 是一个包含要绘制的数据点的列表
    df = pd.read_csv(r"F:\外包服务\毕设\Transformer实现商品价格预测\Timer\dataset\electricity\electricity.csv")
    date_list = df['date'][-100:].tolist()
    prd_data = np.random.rand(100).tolist()
    org_data = np.random.rand(100).tolist()


    num_infer = 672
    org_date = df['date'].tail(num_infer).tolist()
    org_OT = df['OT'].tail(num_infer).tolist()
    demo = MatplotlibDemo(prd_len=num_infer, date_list=org_date, org_data=org_OT)
    demo.show()

     # 创建一个 QTimer
    # 连接 QTimer 的 timeout 信号到 delayed_function
    timer.timeout.connect(demo.create_animation)
    # 设置延迟执行的时间，这里是3秒
    timer.start(10000)

    #demo.prd_data = prd_data

    sys.exit(app.exec())

if __name__ == "__main__":
    main()
