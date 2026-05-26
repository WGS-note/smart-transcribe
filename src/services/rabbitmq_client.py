import pika
import json
import logging
import threading
import time

from src.config import settings


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class RabbitMQClientAsync:
    """
    基于 pika.SelectConnection 的 RabbitMQ 异步客户端，支持自动重连。
    使用单例模式确保全局只有一个连接实例。
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """实现单例模式"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(RabbitMQClientAsync, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        self._initialized = True
        self.connection = None
        self.channel = None
        self._connection_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run_event_loop, daemon=True)
        self._thread.start()

    def _on_connection_open(self, connection):
        """连接成功打开时的回调函数"""
        logging.info("RabbitMQ 连接已建立")
        self.connection.channel(on_open_callback=self._on_channel_open)

    def _on_connection_closed(self, connection, reason):
        """连接意外关闭时的回调函数，pika 会自动尝试重连"""
        if self.connection and not self.connection.is_closing:
            logging.warning(f"RabbitMQ 连接意外关闭，原因: {reason}，pika 将自动重连...")
        else:
            logging.info("RabbitMQ 连接正常关闭")

    def _on_channel_open(self, channel):
        """通道成功打开时的回调函数"""
        self.channel = channel
        self.channel.add_on_close_callback(self._on_channel_closed)
        self.channel.queue_declare(
            queue=settings.RABBITMQ_QUEUE_NAME,
            durable=True,
            arguments={'x-max-priority': 10}
            )
        logging.info("Channel 已创建")

    def _on_channel_closed(self, channel, reason):
        """通道意外关闭时的回调函数"""
        logging.warning(f"Channel 意外关闭，原因: {reason}")
        self.channel = None

    def _run_event_loop(self):
        """在单独线程中运行 pika 的事件循环"""
        while True:
            try:
                if self.connection is None or self.connection.is_closed:
                    self.connection = pika.SelectConnection(
                        parameters=self._get_connection_parameters(),
                        on_open_callback=self._on_connection_open,
                        on_close_callback=self._on_connection_closed
                    )
                self.connection.ioloop.start()
            except pika.exceptions.AMQPConnectionError as e:
                logging.error(f"RabbitMQ 连接失败，正在重试... {e}")
                time.sleep(5) # 连接失败后等待一段时间再重试
            except Exception as e:
                logging.error(f"事件循环发生未知错误: {e}")
                time.sleep(5)

    def _get_connection_parameters(self):
        """生成连接参数"""
        credentials = pika.PlainCredentials(settings.RABBITMQ_USER, settings.RABBITMQ_PASS)
        return pika.ConnectionParameters(
            host=settings.RABBITMQ_HOST,
            port=settings.RABBITMQ_PORT,
            credentials=credentials,
            heartbeat=600,
            blocked_connection_timeout=300
        )

    def publish_message(self, message: dict) -> bool:
        """异步发送消息到队列，线程安全"""
        with self._connection_lock:
            if self.channel and self.channel.is_open:
                try:
                    message_body = json.dumps(message)
                    priority = message.get("priority", 1)
                    self.channel.basic_publish(
                        exchange='',
                        routing_key=settings.RABBITMQ_QUEUE_NAME,
                        body=message_body,
                        properties=pika.BasicProperties(delivery_mode=2, priority=priority)
                    )
                    logging.info(f"消息已发送到队列: {message.get('task_id')}, 任务优先级: {priority}")
                    return True
                except Exception as e:
                    logging.error(f"消息发送失败: {e}")
                    return False
            else:
                logging.warning("Channel 未就绪，消息发送失败，请稍后重试。")
                return False

    def close(self):
        """关闭连接"""
        if self.connection and self.connection.is_open:
            self.connection.ioloop.add_callback_threadsafe(self.connection.close)
            logging.info("RabbitMQ 连接正在关闭...")


# # 全局单例实例
# rabbitmq_client = RabbitMQClientAsync()
