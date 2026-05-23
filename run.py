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
from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget

if __name__ == '__main__':

    # 检查是否存在 QApplication 实例
    if not QApplication.instance():
        app = QApplication(sys.argv)
    else:
        app = QApplication.instance()

    ### # 定义参数字典
    args = {
        'task_name': 'large_fewshot_forecast',
        'is_training': 1,
        'model_id': 'ECL_0.1',
        'model': 'Timer',
        'seed': 0,
        'data': 'custom',
        'root_path': './dataset/electricity/',
        'data_path': 'electricity.csv',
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

    fix_seed = args['seed']
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    args['use_gpu'] = args['use_gpu']# and torch.cuda.is_available()

    if args['task_name'] == 'large_fewshot_forecast':
        Exp = Exp_Large_Fewshot_forecast
    elif args['task_name'] == 'large_fewshot_imputation':
        raise NotImplementedError
    elif args['task_name'] == 'large_fewshot_anomaly_detection':
        raise NotImplementedError
    else:
        raise NotImplementedError

    print('Args in experiment:')
    print(args)

    for ii in range(args['itr']):
        # setting record of experiments
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_pl{}_eb{}_{}'.format(
            args['task_name'],
            args['model_id'],
            args['model'],
            args['data'],
            args['features'],
            args['seq_len'],
            args['label_len'],
            args['pred_len'],
            args['segment_len'],
            args['embed'],
            args['des'],
            ii)
        setting += datetime.now().strftime("%y-%m-%d_%H-%M-%S")
        print(setting)

        exp = Exp(args)  # set experiments
        best_model_path = 'F:/外包服务/毕设/Transformer实现商品价格预测/Timer/checkpoints/T1/' + 'checkpoint.pth'
        #exp.finetune(setting)
        #exp.test(setting, best_model_path)
        original, predicted, date_list = exp.inference(best_model_path)
        print(len(original))

    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.style.use("cyberpunk")

    # 创建一个新的画布
    fig = Figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    
    # 原始的 X 轴数据
    x = np.arange(len(original))
    
    # 隐藏 x 轴标签
    ax.tick_params(axis='x', labelbottom=False)

    # 让 predicted 向右移动args个位置
    x_shifted = np.arange(len(original)) + args['pred_len']

    # 让 date_list 添加 args['pred_len'] 个位置的日期
    last_date = date_list[-1]

    # 将最后一个时间转换成datetime对象
    last_datetime = datetime.strptime(last_date, '%Y-%m-%d %H:%M:%S')

    # 依次添加指定数量的时间数据
    for i in range(1, args['pred_len'] + 1):
        new_date = last_datetime + timedelta(hours=i)
        # 将新的时间格式化为字符串，添加到List中
        date_list.append(new_date.strftime('%Y-%m-%d %H:%M:%S'))

    # 绘制折线图，将 X 轴替换为 date_list
    ax.plot(date_list[:len(original)], original, label='Original', color='blue', ls='-')
    ax.plot(date_list[args['pred_len']:], predicted, label='Predicted', color='red', ls='-')

    # 设置坐标轴标签
    ax.set_xlabel('Date', color='black')
    ax.set_ylabel('Value', color='black')

    # 隐藏 x 轴标签
    ax.tick_params(axis='x', labelbottom=False)
    ax.xaxis.set_visible(False)
    # 使用AutoLocator自动选择刻度位置
    ax.yaxis.set_major_locator(AutoLocator())
    ax.xaxis.set_major_locator(MaxNLocator(10))

    # 添加图例
    ax.legend(loc='lower right',
            labelspacing=0,
            handlelength=2,
            ncol=4,
            fontsize=8,
            shadow=True,
            draggable=True
            )

    # 十字线标签
    cross_line_label = ax.text(0.5, 0.5, '', color='white', fontsize=10, ha='center', va='center', bbox=dict(facecolor='black', edgecolor='none', alpha=0.8))

    # 十字线
    vertical_line = ax.axvline(x=0, color='white', linestyle='--', alpha=0.5)
    horizontal_line = ax.axhline(y=0, color='white', linestyle='--', alpha=0.5)

    # 事件处理函数
    def handle_event(event):
        axtemp = event.inaxes
        if event.name == 'motion_notify_event':
            if axtemp:
                mx = int(event.xdata)
                if mx is not None and 0 <= mx < len(original) + 96:
                    my = event.ydata
                    vertical_line.set_xdata(mx)
                    horizontal_line.set_ydata(my)
                    time = date_list[mx]
                    org_value = original[mx] if len(original) >= mx else None
                    prd_value = predicted[mx-96] if mx-96 >= 0 else None
                    cross_line_label.set_text(f'Time: {time}\noriginal: {org_value}\npredicted: {prd_value}')
                    cross_line_label.set_position((mx, my))
                    fig.canvas.draw_idle()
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
                fig.canvas.draw_idle()

    # 连接事件处理函数
    fig.canvas.mpl_connect('scroll_event', handle_event)
    fig.canvas.mpl_connect('button_press_event', handle_event)
    fig.canvas.mpl_connect('button_release_event', handle_event)
    fig.canvas.mpl_connect('motion_notify_event', handle_event)

    # 添加 "cyberpunk" 风格的发光效果
    mplcyberpunk.add_glow_effects()

    # 创建PySide6应用程序
    window = QMainWindow()
    central_widget = QWidget()
    layout = QVBoxLayout()
    central_widget.setLayout(layout)
    layout.addWidget(FigureCanvas(fig))
    window.setCentralWidget(central_widget)
    window.show()
    sys.exit(app.exec_())

    torch.cuda.empty_cache()