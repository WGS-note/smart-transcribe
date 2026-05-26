import sys
import os
import json
import logging
import time
import requests
import traceback
import urllib3
from typing import Dict, Any, Optional
import tempfile
import shutil
from urllib.parse import urlparse

import pika

from src.config import settings
from src.services.redis_client import RedisClient
# from tests.task_processor import asr_client
from src.services.pipeline import SmartTranscribePipeline
from src.ultis import create_response


sys.path.append(os.path.dirname(os.path.dirname(__file__)))

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 重试相关常量
# MAX_RETRY_COUNT = 3  # 最大重试次数
MAX_RETRY_COUNT = 1
RETRY_COUNT_HEADER = 'x-retry-count'  # 用于在消息头中记录重试次数


DEVICE = os.getenv("DEVICE", "cuda:0")
PIPELINE = SmartTranscribePipeline(DEVICE, debug=False)
redis_client = RedisClient()


if os.path.exists(settings.AUDIO_CACHE_PATH):
    # worker启动前保持换成目录整洁
    shutil.rmtree(settings.AUDIO_CACHE_PATH)

os.makedirs(settings.AUDIO_CACHE_PATH, exist_ok=True)



def send_callback(url: str, data: dict, retry_count: int) -> bool:
    """
    发送回调请求，包含重试逻辑
    """
    for attempt in range(retry_count):
        try:
            response = requests.post(url, json=data, timeout=10, verify=False)
            response.raise_for_status()
            logging.info(f"成功发送回调到 {url}")
            return True
        except requests.exceptions.RequestException as e:
            logging.error(f"发送回调到 {url} 失败 (尝试 {attempt + 1}/{retry_count}): {e} \n {traceback.format_exc()}")
            time.sleep(2 ** attempt)

    logging.error(f"发送回调到 {url} 失败，已达到最大重试次数。")
    return False



def get_retry_count(properties) -> int:
    """
    从消息属性中获取重试次数
    """
    if properties.headers and RETRY_COUNT_HEADER in properties.headers:
        return int(properties.headers[RETRY_COUNT_HEADER])
    return 0



def increment_retry_count(ch, method, properties, body, current_retry_count: int):
    """
    增加重试次数并重新发布消息
    """
    headers = properties.headers or {}
    headers[RETRY_COUNT_HEADER] = current_retry_count + 1

    new_properties = pika.BasicProperties(
        delivery_mode=2,  # 持久化消息
        headers=headers
    )

    # 重新发布消息到队列
    ch.basic_publish(
        exchange='',
        routing_key=settings.RABBITMQ_QUEUE_NAME,
        body=body,
        properties=new_properties
    )

    logging.info(f"消息已重新入队，重试次数: {current_retry_count + 1}")



def validate_task_data(task_data: Any) -> Dict[str, Any]:
    """
    验证任务数据格式
    """
    if not isinstance(task_data, dict):
        raise ValueError(f"任务数据必须是字典类型，实际类型: {type(task_data)}")

    required_fields = ['task_id', 'callback_url', 'audio_path']
    missing_fields = [field for field in required_fields if field not in task_data]

    if missing_fields:
        raise ValueError(f"任务数据缺少必需字段: {missing_fields}")

    # 验证字段类型
    # if not isinstance(task_data.get('task_id'), (str, int)):
    #     raise ValueError("task_id 必须是字符串或整数")

    return task_data



def handle_validation_error(ch, method, task_data_raw: Any, error_message: str, callback_url: Optional[str] = None):
    """
    处理数据验证错误
    """
    logging.error(f"数据验证失败: {error_message}")

    # 尝试从原始数据中提取基本信息
    task_id = None

    if isinstance(task_data_raw, dict):
        task_id = task_data_raw.get('task_id')
        if not callback_url:
            callback_url = task_data_raw.get('callback_url')

    # 创建错误响应
    error_response = create_response(task_id=task_id, status="failed", message=error_message)

    # 如果能获取到task_id，将错误结果存入Redis
    if task_id:
        try:
            redis_client.set_task_result(task_id, error_response)
            logging.info(f"任务 {task_id} 的错误结果已存入Redis")
        except Exception as e:
            logging.error(f"存储错误结果到Redis失败: {e} \n {traceback.format_exc()}")

    # 发送错误回调
    if callback_url:
        send_callback(callback_url, error_response, settings.CALLBACK_RETRY_COUNT)

    # 拒绝消息，不重新入队
    ch.basic_reject(delivery_tag=method.delivery_tag, requeue=False)



def on_message_callback(ch, method, properties, body):
    """
    处理从 RabbitMQ 接收到的消息
    """
    current_retry_count = get_retry_count(properties)
    task_data_raw = None

    with tempfile.TemporaryDirectory(dir=settings.AUDIO_CACHE_PATH) as tmp_dir:

        try:
            # 1. 解析JSON
            try:
                task_data_raw = json.loads(body)
            except json.JSONDecodeError as e:
                handle_validation_error(ch, method, None, f"JSON解析失败: {e} \n {traceback.format_exc()}")
                return

            # 2. 验证数据格式
            try:
                task_data = validate_task_data(task_data_raw)
            except ValueError as e:
                handle_validation_error(ch, method, task_data_raw, f"数据格式验证失败: {e} \n {traceback.format_exc()}")
                return

            task_id = task_data.get("task_id")
            callback_url = task_data.get("callback_url")
            audio_path = task_data.get("audio_path")
            priority = task_data.get("priority")
            num_speakers = task_data.get("num_speakers", None)
            min_speakers = task_data.get("min_speakers", None)
            max_speakers = task_data.get("max_speakers", None)

            redis_client.set_task_result(task_id, create_response(task_id=task_id, text="", status="processing", message="处理中."))

            # 缓存音频
            is_remote = urlparse(audio_path).scheme in ('http', 'https')

            if is_remote:
                file_name = os.path.basename(urlparse(audio_path).path)

                if not file_name:
                    file_name = "downloaded_audio.wav"

                # e.g. /tmp/smart-transcribe/tmp5fwtiaug/20260202152944_16k.wav
                local_audio_path = os.path.join(tmp_dir, file_name)

                with requests.get(audio_path, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with open(local_audio_path, 'wb') as f:
                        shutil.copyfileobj(r.raw, f)

                logging.info(f"接收到任务: task_id={task_id}, audio_path={audio_path}, local_audio_path: {local_audio_path}, 优先级: {priority}, 重试次数: {current_retry_count}")

            else:
                if not os.path.exists(audio_path):
                    raise FileNotFoundError(f"音频文件不存在: {audio_path}")

                local_audio_path = audio_path
                logging.info(f"接收到任务: task_id={task_id}, audio_path={audio_path}, 优先级: {priority}, 重试次数: {current_retry_count}")

            # 3. 执行录音转写
            try:

                # √ TODO: Worker 间并行，Worker 内同步
                final_text = PIPELINE(task_id=task_id,
                                      audio_path=local_audio_path,
                                      sample_rate=settings.SAMPLE_RATE,
                                      min_speakers=min_speakers,
                                      num_speakers=num_speakers,
                                      max_speakers=max_speakers)

            except Exception as e:
                # 这类错误可能是临时的，可以重试
                if current_retry_count < MAX_RETRY_COUNT:
                    logging.warning(f"处理任务失败，准备重试: {e} \n {traceback.format_exc()}")
                    increment_retry_count(ch, method, properties, body, current_retry_count)
                    ch.basic_ack(delivery_tag=method.delivery_tag)  # 确认当前消息
                    return
                else:
                    # 超过重试次数，创建错误响应
                    error_message = f"处理失败, 已达到最大重试次数. pipeline 报错: {e}"
                    logging.error(error_message)
                    logging.error(traceback.format_exc())

                    error_response = create_response(task_id=task_id, status="failed", message=error_message)

                    # 存储错误结果
                    try:
                        redis_client.set_task_result(task_id, error_response)
                    except Exception as redis_e:
                        logging.error(f"存储错误结果到Redis失败: {redis_e}")

                    # 发送错误回调
                    if callback_url:
                        send_callback(callback_url, error_response, settings.CALLBACK_RETRY_COUNT)

                    ch.basic_reject(delivery_tag=method.delivery_tag, requeue=False)
                    return

            # 4. 构造最终响应
            final_response = create_response(task_id=task_id,
                                             text=final_text,
                                             status="completed",
                                             message="已完成.")

            # 5. 将结果存入Redis
            try:
                redis_client.set_task_result(task_id, final_response)
            except Exception as e:
                logging.error(f"存储结果到Redis失败: {e} \n {traceback.format_exc()}")
                # Redis存储失败不影响任务完成，继续执行

            # 6. 发送回调
            if callback_url:
                callback_success = send_callback(callback_url, final_response, settings.CALLBACK_RETRY_COUNT)
                if not callback_success:
                    logging.warning(f"任务 {task_id} 回调发送失败，但任务已完成")
            else:
                logging.info(f"任务 {task_id} 没有提供回调URL，跳过回调。")

            # 7. 确认消息已被处理
            ch.basic_ack(delivery_tag=method.delivery_tag)
            logging.info(f"任务 {task_id} 处理完成。")

        except Exception as e:
            # 捕获所有未预期的错误
            error_message = f"处理任务时发生未知错误: {e}"
            logging.error(error_message)
            logging.error(traceback.format_exc())

            # 检查是否超过重试次数
            if current_retry_count < MAX_RETRY_COUNT:
                logging.info(f"准备重试，当前重试次数: {current_retry_count}")
                increment_retry_count(ch, method, properties, body, current_retry_count)
                ch.basic_ack(delivery_tag=method.delivery_tag)  # 确认当前消息
            else:
                logging.error(f"已达到最大重试次数 ({MAX_RETRY_COUNT})，放弃处理该消息.")

                # 尝试创建错误响应
                task_id = None
                callback_url = None

                if task_data_raw and isinstance(task_data_raw, dict):
                    task_id = task_data_raw.get('task_id')
                    callback_url = task_data_raw.get('callback_url')

                error_response = create_response(task_id=task_id, status="failed", message=error_message)

                # 尝试存储错误结果和发送回调
                if task_id:
                    try:
                        redis_client.set_task_result(task_id, error_response)
                    except Exception:
                        pass

                if callback_url:
                    try:
                        send_callback(callback_url, error_response, settings.CALLBACK_RETRY_COUNT)
                    except Exception:
                        pass

                # 拒绝消息，不重新入队
                ch.basic_reject(delivery_tag=method.delivery_tag, requeue=False)

        finally:
            PIPELINE.clear()



def connect_and_consume():
    """
    连接 RabbitMQ 并消费消息，支持断线重连
    """

    while True:
        try:
            credentials = pika.PlainCredentials(settings.RABBITMQ_USER, settings.RABBITMQ_PASS)

            connection = pika.BlockingConnection(
                pika.ConnectionParameters(
                    host=settings.RABBITMQ_HOST,
                    port=settings.RABBITMQ_PORT,
                    credentials=credentials,
                    heartbeat=600,  # 心跳时间（秒）, ＞ pipeline inf 时间
                    blocked_connection_timeout=300  # 连接阻塞超时
                )
            )
            channel = connection.channel()

            channel.queue_declare(
                queue=settings.RABBITMQ_QUEUE_NAME,
                durable=True,
                arguments={'x-max-priority': 10}
            )

            channel.basic_qos(prefetch_count=settings.RABBITMQ_PREFETCH_COUNT)   # -> GPU负载可控

            channel.basic_consume(
                queue=settings.RABBITMQ_QUEUE_NAME,
                on_message_callback=on_message_callback
            )

            logging.info(f"Worker 已启动，等待任务... (最大重试次数: {MAX_RETRY_COUNT})")
            channel.start_consuming()

        except pika.exceptions.ConnectionClosedByBroker:
            logging.warning("连接被 RabbitMQ 关闭，5秒后尝试重连... \n")
            logging.error(traceback.format_exc())
            time.sleep(5)
        except pika.exceptions.AMQPConnectionError as e:
            logging.error(f"RabbitMQ 连接失败: {e}，5秒后尝试重连... \n")
            logging.error(traceback.format_exc())
            time.sleep(5)
        except KeyboardInterrupt:
            logging.info("Worker 被手动停止。")
            if 'connection' in locals() and connection.is_open:
                connection.close()
            break
        except Exception as e:
            logging.error(f"发生未预期的错误: {e}，5秒后尝试重连... \n")
            logging.error(traceback.format_exc())
            time.sleep(5)



if __name__ == "__main__":
    connect_and_consume()
