import os
from pydantic_settings import BaseSettings, SettingsConfigDict


# 因受限于显卡资源, 故正式和测试在同一台机器, 对应2份配置文件, 注意修改 `.env`
env_name = os.getenv("APP_ENV", "").lower()
env_file_path = ".env.test" if env_name == "test" else ".env"


class Settings(BaseSettings):
    """
    统一管理项目配置，利用 Pydantic 自动从 env 文件映射变量
    """

    API_HOST: str
    API_PORT: int

    RABBITMQ_HOST: str
    RABBITMQ_PORT: int
    RABBITMQ_USER: str
    RABBITMQ_PASS: str
    RABBITMQ_QUEUE_NAME: str
    RABBITMQ_PREFETCH_COUNT: int = 1

    REDIS_HOST: str
    REDIS_PORT: int
    REDIS_DB: int = 0
    REDIS_PASSWORD: str | None = None
    REDIS_CACHE_EXPIRATION: int = 604800

    AUDIO_CACHE_PATH: str

    CALLBACK_RETRY_COUNT: int = 3
    CALLBACK_URL: str

    SAMPLE_RATE: int
    SPEAKER_DIARIZATION_PATH: str
    DIARIZATION_MAX_GAP: float
    DIARIZATION_MIN_DURATION: float
    OVERLAP_THRESHOLD: float
    PAD_START: float
    PAD_END: float
    ASR_MODEL_PATH: str
    PUNC_MODEL_PATH: str
    ASR_CONTEXT_PATH: str
    ASR_CONTEXT_SCORE: float
    ASR_ERROR: str
    AUDIO_PROCESS_PATH: str

    MOS_MODEL_PATH: str
    MOS_THRESHOLD: float
    DBFS_THRESHOLD: float
    DBFS_LOW_THRESHOLD: float
    TARGET_DBFS: float
    DENOISE_WINDOW: float
    DBFS_WINDOW: float

    SPEAKER_EMB_PATH: str
    SPEAKER_EXTRACTOR_PATH: str


    model_config = SettingsConfigDict(
        env_file=env_file_path,
        env_file_encoding='utf-8',
        extra='ignore'  # 忽略 env 文件中多余的变量
    )

    def __repr__(self):
        """获取所有类属性（排除内置和方法）
        """
        attrs = {k: v for k, v in self.__class__.__dict__.items()
                 if not k.startswith('_') and not callable(v)}

        # 计算最长键名用于对齐
        max_len = max(len(k) for k in attrs.keys())

        # 格式化每行：键名右对齐，值左对齐
        lines = [f"  {k:>{max_len}} : {v}" for k, v in attrs.items()]

        return f"{self.__class__.__name__}(\n" + "\n".join(lines) + "\n)"


settings = Settings()

print(f"[INFO] Config loading: {env_file_path}")


if __name__ == '__main__':

    print(settings)
