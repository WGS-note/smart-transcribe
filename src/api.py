import logging
import traceback
import os

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request

from src.config import settings
from src.services.rabbitmq_client import RabbitMQClientAsync
from src.services.redis_client import RedisClient
from src.schema import *
from src.ultis import create_response


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

rabbitmq_client = None
redis_client = None

STATUS_MESSAGES = {
    "queuing": "任务正在排队中.",
    "processing": "任务正在处理中.",
    "completed": "任务已完成, 无需重复入队."
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """管理全局资源初始化/释放
    """
    global rabbitmq_client, redis_client

    logging.info(f"【SmartTranscribe】Service starting...")

    rabbitmq_client = RabbitMQClientAsync()
    redis_client = RedisClient()

    logging.info(f"【SmartTranscribe】正在监听队列: {settings.RABBITMQ_QUEUE_NAME}")

    yield

    rabbitmq_client.close()
    logging.info("【SmartTranscribe】Service shutting down.")


app = FastAPI(title="SmartTranscribe API", lifespan=lifespan)



@app.post("/smartTranscribe/submit_task", status_code=202)
def submit_task(task: SubmitTaskRequest):
    """接收任务并将其放入 RabbitMQ 队列。

    Args:
        task (SubmitTaskRequest)

    Raises:
        HTTPException: 503
        HTTPException: 500

    Returns:
        SubmitTaskResponse
    """

    try:
        task_dict = task.model_dump()
        task_dict['callback_url'] = str(task.callback_url)

        publish_flag = True
        success = None

        task_id = task.task_id
        result = redis_client.get_task_result(task_id)

        if result and (status := result.get("status")) in STATUS_MESSAGES:
            publish_flag = False
            return SubmitTaskResponse(task_id=task_id, status=status, message=STATUS_MESSAGES[status])

        if publish_flag:
            # 使用长连接发送消息
            success = rabbitmq_client.publish_message(task_dict)

        if success:

            redis_client.set_task_result(task_id, create_response(task_id=task_id, text="", status="queuing", message="排队中"))

            return SubmitTaskResponse(task_id=task.task_id, status="accepted", message="任务已接收入队，等待/正在处理.")
        else:
            raise HTTPException(status_code=503, detail=f"[ERROR] 消息队列服务不可用:  \n{traceback.format_exc()}")

    except Exception as e:
        logging.error(f"[ERROR]【submit_task】发布任务到 RabbitMQ 时发生错误: {e} \n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="[ERROR] 发布任务到消息队列失败")



@app.get("/smartTranscribe/get_result/{task_id}")
def get_result(task_id: str):
    """可主动通过此接口查询结果。
    """

    result = redis_client.get_task_result(task_id)

    if result:
        return result
    else:
        return TranscribeResult(task_id=task_id, text="", status="", message="未查询到任务状态, 可能已过期或未提交.")


