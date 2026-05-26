from pydantic import BaseModel, Field, HttpUrl
from typing import Any, Dict, Optional


class SubmitTaskRequest(BaseModel):
    task_id: str = Field(..., description="任务的唯一标识符")
    callback_url: HttpUrl = Field(..., description="用于接收结果的回调URL")
    audio_path: str = Field(..., description="录音地址")
    priority: int = Field(1, ge=1, le=10, description="任务优先级, 数字越大优先级越高, 默认1")
    num_speakers: int | None = Field(None, description="说话人数量，默认为 None")
    min_speakers: int | None = Field(None, description="最少说话人数量，默认为 None")
    max_speakers: int | None = Field(None, description="最多说话人数量，默认为 None")


class SubmitTaskResponse(BaseModel):
    task_id: str
    status: str = "accepted"
    message: str = "任务已接收，正在后台处理。"


class TranscribeResult(BaseModel):
    task_id: str
    text: str
    status: str = ""
    message: str = ""
    # num_speakers: int
