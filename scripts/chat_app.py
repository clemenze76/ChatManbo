import sys
import yaml
import random
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QScrollArea, QPushButton, QLineEdit, QLabel, QFrame, QSizePolicy
)
from PyQt5.QtCore import Qt, QRunnable, QThreadPool, pyqtSlot, QObject, pyqtSignal
from PyQt5 import QtCore
from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtGui import QPixmap, QMovie

from chat_model import make_response, init_model
from sentiment_model import make_sentiment_analysis


class WorkerSignals(QObject):
    """异步任务信号"""
    finished = pyqtSignal(object)


class Worker(QRunnable):
    """通用异步任务"""
    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    @pyqtSlot()
    def run(self):
        result = self.fn(*self.args, **self.kwargs)
        self.signals.finished.emit(result)


class ChatBubble(QFrame):
    """单条气泡消息"""
    def __init__(self, text, is_user=False, min_width=400):
        super().__init__()
        layout = QVBoxLayout()
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setFont(QFont("Microsoft YaHei", 11))
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.label)
        layout.setContentsMargins(10, 5, 10, 5)
        self.setLayout(layout)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.text = text
        self.is_user = is_user
        self.min_width = min_width

        if is_user:
            self.setStyleSheet("""
                QFrame {
                    background-color: #0078D7;
                    color: white;
                    border-radius: 12px;
                    padding: 8px 12px;
                }
            """)
        else:
            self.setStyleSheet("""
                QFrame {
                    background-color: #E5E5EA;
                    color: black;
                    border-radius: 12px;
                    padding: 8px 12px;
                }
            """)

    def adjustWidth(self, max_width):
        fm = self.label.fontMetrics()
        if '\n' in self.text:
            lines = self.text.split('\n')
            text_width = max(fm.horizontalAdvance(line) for line in lines)
        else:
            text_width = fm.horizontalAdvance(self.text)
        content_width = text_width + 20
        target_width = max(self.min_width, min(max_width, content_width))
        self.setFixedWidth(target_width)


class ChatApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chat Manbo")
        self.resize(1000, 700)

        with open("./scripts/config.yaml", "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        # 初始化模型
        self.tokenizer, self.model = init_model()
        self.history = []
        self.threadpool = QThreadPool()

        # === 布局结构 ===
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # 左侧图片区域
        self.image_panel = QWidget()
        image_layout = QVBoxLayout(self.image_panel)
        image_layout.setAlignment(Qt.AlignTop)
        image_layout.setContentsMargins(0, 0, 0, 0)

        self.avatar_label = QLabel()
        self.avatar_label.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        self.image_panel.setFixedWidth(180)
        image_layout.addWidget(self.avatar_label)
        image_layout.addStretch(1)
        main_layout.addWidget(self.image_panel)

        # === 初始图片 ===
        self.update_image("./Manbo_image/start.jpg")

        # 右侧聊天区域
        chat_area = QWidget()
        chat_layout = QVBoxLayout(chat_area)
        chat_layout.setContentsMargins(0, 0, 0, 0)
        chat_layout.setSpacing(10)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.chat_container = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_container)
        self.chat_layout.addStretch(1)
        self.scroll_area.setWidget(self.chat_container)
        chat_layout.addWidget(self.scroll_area)

        input_layout = QHBoxLayout()
        self.input_field = QLineEdit()
        self.input_field.setStyleSheet("""
            QLineEdit {
                height: 40px;
                border-radius: 8px;
                border: 1px solid #ccc;
                padding: 6px 10px;
            }
        """)
        self.input_field.setPlaceholderText("和曼波聊些什么吧....")
        self.input_field.returnPressed.connect(self.handle_send)
        self.send_button = QPushButton("发送")
        self.send_button.clicked.connect(self.handle_send)
        input_layout.addWidget(self.input_field)
        input_layout.addWidget(self.send_button)
        chat_layout.addLayout(input_layout)

        main_layout.addWidget(chat_area, 1)

        # 启动问候
        self.show_start_message()

    def update_image(self, path: str):
        """更新左侧图片（支持 gif 动态图播放）"""
        if path.lower().endswith(".gif"):
            movie = QMovie(path)
            if not movie.isValid():
                print(f"[WARN] 无法加载 GIF: {path}")
                return
            movie.setScaledSize(QtCore.QSize(160, 160))
            self.avatar_label.setMovie(movie)
            movie.start()
        else:
            pixmap = QPixmap(path)
            if not pixmap.isNull():
                self.avatar_label.setPixmap(pixmap.scaled(140, 140, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                print(f"[WARN] 无法加载图片: {path}")

    def show_start_message(self):
        reply = make_response("你好", history=self.history)
        self.add_message(reply, is_user=False)
        self.history.append(("你好", reply))

    def handle_send(self):
        user_text = self.input_field.text().strip()
        if not user_text:
            return

        self.add_message(user_text, is_user=True)
        self.input_field.clear()

        # === 异步启动情感分析 ===
        sentiment_worker = Worker(self.process_sentiment, user_text)
        sentiment_worker.signals.finished.connect(self.on_sentiment_finished)
        self.threadpool.start(sentiment_worker)

        # === 异步启动回复生成 ===
        reply_worker = Worker(make_response, user_text, self.history)
        reply_worker.signals.finished.connect(self.on_reply_finished)
        self.threadpool.start(reply_worker)

    def process_sentiment(self, text: str):
        """后台线程：情感分析"""
        sentiment = make_sentiment_analysis(text)
        random_index = random.randint(1, 5)
        image_path = f"./Manbo_image/{sentiment}{random_index}.gif"
        return image_path

    def on_sentiment_finished(self, image_path: str):
        """主线程回调：更新图片"""
        self.update_image(image_path)

    def on_reply_finished(self, reply: str):
        """主线程回调：更新回复"""
        self.add_message(reply, is_user=False)
        self.history.append(("用户输入", reply))

        max_turns = self.config.get("max_conversation_turns", 10)
        if len(self.history) > max_turns:
            self.history = self.history[-max_turns:]

        self.scroll_area.verticalScrollBar().setValue(
            self.scroll_area.verticalScrollBar().maximum()
        )

    def add_message(self, text, is_user=False):
        bubble = ChatBubble(text, is_user)
        max_bubble_width = int(self.width() * 0.85)
        bubble.adjustWidth(max_bubble_width)
        wrapper = QHBoxLayout()
        if is_user:
            wrapper.addStretch()
            wrapper.addWidget(bubble)
        else:
            wrapper.addWidget(bubble)
            wrapper.addStretch()
        self.chat_layout.insertLayout(self.chat_layout.count() - 1, wrapper)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ChatApp()
    window.show()
    sys.exit(app.exec_())
