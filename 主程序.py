import os
import sys

import torch
import random
import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QWidget, QStackedWidget, QVBoxLayout, QHBoxLayout, QLabel
from datetime import datetime, timedelta
from qfluentwidgets import Pivot, setTheme, Theme, ComboBox

from qframelesswindow import AcrylicWindow
import mplcyberpunk
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import AutoLocator, MaxNLocator
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PySide6.QtCore import QTimer, QThread
import numpy as np
from exp.exp_large_fewshot_forecast import Exp_Large_Fewshot_forecast

class InferThread(QThread):
    result = Signal(list, list, list)

    def __init__(self, args, model_name, parent=None):
        super().__init__(parent)
        self.args = args
        self.Exp = Exp_Large_Fewshot_forecast
        self.best_model_path = "./model_files/" + model_name

    def run(self):
        self.exp = self.Exp(self.args)
        original, predicted, date_list = self.exp.inference(self.best_model_path)
        
        self.result.emit(original, predicted, date_list)

class MatplotlibDemo(QWidget):

    file_dropped = Signal(str)

    def __init__(self, prd_len, date_list = None,  org_data = None, prd_data = None, pred_len=0):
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
        self.args = None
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
        # 隐藏 x 轴标签
        # 隐藏 x 轴标签
        self.ax_interactive.tick_params(axis='x', labelbottom=False)
        self.ax_interactive.xaxis.set_visible(False)
        # 使用AutoLocator自动选择刻度位置
        self.ax_interactive.yaxis.set_major_locator(AutoLocator())
        self.ax_interactive.xaxis.set_major_locator(MaxNLocator(10))
        

        if self.org_data is not None and self.org_line is None:
            self.org_line, = self.ax_interactive.plot(self.date_list[:len(self.org_data)], self.org_data, label='Original')
        elif self.org_data is not None and self.org_line:
            self.org_line.set_data(self.date_list[:len(self.org_data)], self.org_data)

        if self.prd_data is not None and self.prd_line is None:
            # Create interactive plot with additional data
            self.prd_line, = self.ax_interactive.plot(self.date_list[self.args['pred_len']:], self.prd_data, label='Predicted')
            self.ax_interactive.legend()
        elif self.prd_data is not None and self.prd_line:
            self.prd_line.set_data(self.date_list[self.args['pred_len']:], self.prd_data)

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
        self.animation_timer.start(30)  # 每100毫秒更新一次

    def update_animation(self):
        if self.current_idx < len(self.org_data):
            # 更新動畫
            x = np.arange(0, self.current_idx + 1, 1)
            if self.prd_data:
                org_y = self.org_data[:self.current_idx + 1]
                prd_y = self.prd_data[:self.current_idx + 1]
                self.ax_anim.clear()
                self.ax_anim.plot(x, org_y)
                self.ax_anim.plot(x + 96, prd_y)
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
                if mx is not None and 0 <= mx < len(self.org_data) + 96:  # 检查鼠标位置是否在DataFrame的范围内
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
                        prd_value = self.prd_data[mx-96] if mx-96 >= 0 else None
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

class Demo(AcrylicWindow):
    def __init__(self):
        super().__init__()
        self.windowEffect.setMicaEffect(self.winId(), isDarkMode=True)
        self.setContentsMargins(7, 32, 7, 7)
        setTheme(Theme.DARK)
        
        self.resize(800, 600)

        self.pivot = Pivot(self)
        self.pivot.hBoxLayout.setAlignment(Qt.AlignLeft)
        self.stackedWidget = QStackedWidget(self)
        self.vBoxLayout = QVBoxLayout(self)

        self.predictedpage_Widget = QWidget()
        self.finetuningpage_Widget = QWidget()

        # add items to pivot
        self.addSubInterface(self.predictedpage_Widget, 'predictedpage', '预测结果')
        #self.addSubInterface(self.finetuningpage_Widget, 'finetuningpage', '微调模型')

        self.vBoxLayout.addWidget(self.pivot, 0, Qt.AlignHCenter)
        self.vBoxLayout.addWidget(self.stackedWidget)
        self.vBoxLayout.setContentsMargins(30, 0, 30, 30)

        self.stackedWidget.currentChanged.connect(self.onCurrentIndexChanged)
        self.stackedWidget.setCurrentWidget(self.predictedpage_Widget)
        self.pivot.setCurrentItem(self.predictedpage_Widget.objectName())

        self.create_predictedpage()

    def create_predictedpage(self):
        self.predictedpage_layout = QVBoxLayout()
        self.predictedpage_Widget.setLayout(self.predictedpage_layout)

        self.predictedpage_workspace = QVBoxLayout()
        self.predictedpage_workspace.setAlignment(Qt.AlignTop)

        self.predictedpage_toolbar = QVBoxLayout()
        self.predictedpage_toolbar.setAlignment(Qt.AlignTop)

        self.predictedpage_layout.addLayout(self.predictedpage_workspace)
        self.predictedpage_layout.addLayout(self.predictedpage_toolbar)
        

        plt.rcParams["font.family"] = "Microsoft YaHei"
        plt.style.use("cyberpunk")

        # 创建一个新的画布
        fig = Figure(figsize=(10, 6))
        ax = fig.add_subplot(111)

        fig.patch.set_alpha(0.8)  # 设置整个图表的背景透明度
        ax.patch.set_alpha(0.8)   # 设置子图(ax)的背景透明度

        self.predicted_chart = FigureCanvas(fig)
        self.premodel_comboBox = ComboBox(self)

        self.premodel_comboBox.setPlaceholderText("请选择推理模型")

        items = self.find_files_in_directory("./model_files", ".pth")
        self.premodel_comboBox.addItems(items)
        self.premodel_comboBox.setCurrentIndex(-1)

        self.premodel_comboBox.currentTextChanged.connect(self.infer)

        self.dropprefiled_widget = MatplotlibDemo(prd_len=672)
        self.dropprefiled_widget.file_dropped.connect(self.loaddata)

        self.predictedpage_workspace.addWidget(self.dropprefiled_widget, 10)

        self.predictedpage_workspace.addWidget(self.premodel_comboBox)



    def addSubInterface(self, widget: QWidget, objectName, text):
        widget.setObjectName(objectName)
        self.stackedWidget.addWidget(widget)
        self.pivot.addItem(
            routeKey=objectName,
            text=text,
            onClick=lambda: self.stackedWidget.setCurrentWidget(widget)
        )

    def onCurrentIndexChanged(self, index):
        widget = self.stackedWidget.widget(index)
        self.pivot.setCurrentItem(widget.objectName())

    def find_files_in_directory(self, folder_path, type):
        pth_files = []
        for filename in os.listdir(folder_path):
            if filename.endswith(type):
                pth_files.append(filename)
        return pth_files
    
    def loaddata(self, full_path):
        self.directory, self.filename = os.path.split(full_path)

        print(self.directory, self.filename)

        if full_path.endswith('.csv'):
            df_raw = pd.read_csv(full_path)

        num_infer = 672
        org_date = df_raw['date'].tail(num_infer).tolist()
        org_OT = df_raw['OT'].tail(num_infer).tolist()

        self.dropprefiled_widget.date_list = org_date
        self.dropprefiled_widget.org_data = org_OT
        self.dropprefiled_widget.prd_len = num_infer
        self.dropprefiled_widget.create_animation()

    def infer(self, model_name):
        ### # 定义参数字典
        self.args = {
            'task_name': 'large_fewshot_forecast',
            'is_training': 1,
            'model_id': 'ECL_0.1',
            'model': 'Timer',
            'seed': 0,
            'data': 'custom',
            'root_path': self.directory + "/",
            'data_path': self.filename,
            'features': 'M',
            'target': 'OT',
            'freq': 'h',
            'checkpoints': './checkpoints/',
            'seq_len': 672,
            'label_len': 576,
            'pred_len': 96,
            'output_len': 96,
            'segment_len': 96,
            'embed': 'timeF',
            'num_workers': 10,
            'itr': 1,
            'train_epochs': 10,
            'batch_size': 2048,
            'patience': 3,
            'learning_rate': '3e-5',
            'des': 'Exp',
            'loss': 'MSE',
            'lradj': 'type1',
            'use_gpu': True,
            'gpu': 0,
            'inverse': False,
            'stride': 1,
            'ckpt_path': 'checkpoints/Timer_67M_UTSD_4G.pt',
            'finetune_epochs': 1,
            'subset_rand_ratio': 0.1,
            'data_type': 'custom',
            'use_weight_decay': 0,
            'weight_decay': 0.01,
            'decay_fac': 0.75
        }
        self.dropprefiled_widget.args = self.args
        fix_seed = self.args['seed']
        random.seed(fix_seed)
        torch.manual_seed(fix_seed)
        np.random.seed(fix_seed)
        self.args['use_gpu'] = self.args['use_gpu']# and torch.cuda.is_available()

        self.infer_thread = InferThread(self.args, model_name)
        self.infer_thread.result.connect(self.inferrusult)
        self.infer_thread.start()

        

    def inferrusult(self, original, predicted, date_list):
        # 让 date_list 添加 args['pred_len'] 个位置的日期
        last_date = date_list[-1]

        # 将最后一个时间转换成datetime对象
        last_datetime = datetime.strptime(last_date, '%Y-%m-%d %H:%M:%S')

        # 依次添加指定数量的时间数据
        for i in range(1, self.args['pred_len'] + 1):
            new_date = last_datetime + timedelta(hours=i)
            # 将新的时间格式化为字符串，添加到List中
            date_list.append(new_date.strftime('%Y-%m-%d %H:%M:%S'))
        self.dropprefiled_widget.date_list = date_list
        self.dropprefiled_widget.org_data = original
        self.dropprefiled_widget.prd_data = predicted
        self.dropprefiled_widget.prd_len = len(original) + 96
        self.dropprefiled_widget.create_animation()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = Demo()
    w.show()
    app.exec()