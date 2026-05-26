import redis
import json
import logging

from src.config import settings


# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class RedisClient:
    """
    封装Redis客户端操作
    """
    def __init__(self):
        try:
            self.client = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                db=settings.REDIS_DB,
                password=settings.REDIS_PASSWORD,
                decode_responses=True  # 自动将响应解码为utf-8
            )
            self.client.ping()
            logging.info(f"成功连接到Redis: {settings.REDIS_HOST}:{settings.REDIS_PORT}, db: {settings.REDIS_DB}")
        except redis.exceptions.ConnectionError as e:
            logging.error(f"连接Redis失败: {e}")
            self.client = None

    def set_task_result(self, task_id: str, result: dict):
        """
        将任务结果存入Redis，并设置过期时间
        """
        if not self.client:
            logging.error("Redis客户端未初始化，无法保存结果。")
            return

        try:
            # key的格式可以自定义，例如 'task_result:task_id'
            key = f"task_result:{task_id}"
            value = json.dumps(result, ensure_ascii=False)
            self.client.setex(key, settings.REDIS_CACHE_EXPIRATION, value)
            logging.info(f"任务 {task_id} 的结果已保存到Redis。")
        except Exception as e:
            logging.error(f"保存任务 {task_id} 结果到Redis失败: {e}")

    def get_task_result(self, task_id: str) -> dict | None:
        """
        从Redis获取任务结果
        """
        if not self.client:
            logging.error("Redis客户端未初始化，无法获取结果。")
            return None

        try:
            key = f"task_result:{task_id}"
            value = self.client.get(key)
            if value:
                return json.loads(value)
            return None
        except Exception as e:
            logging.error(f"从Redis获取任务 {task_id} 结果失败: {e}")
            return None

# # 创建一个全局实例
# redis_client = RedisClient()
