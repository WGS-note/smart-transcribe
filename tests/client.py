import requests
import uuid

from src.config import settings

# API服务的地址
API_URL = f"http://{settings.API_HOST}:{settings.API_PORT}/smartTranscribe/submit_task"
API_RESULT_URL = f"http://{settings.API_HOST}:{settings.API_PORT}/smartTranscribe/get_result"

# 回调服务接收结果的地址
CALLBACK_URL = str(settings.CALLBACK_URL)


def send_asr_test(task_id):
    """发送一个ASR任务
    """

    payload = {
        "task_id": task_id,
        "callback_url": CALLBACK_URL,
        "audio_path": "assets/draft_wgs_cl_jxy.wav",
        # "audio_path": "data/smart_voice_1_16k/20260202152944_16k.wav",
        # "audio_path": "data/a395ac97_019cfa50-fcfd-7ee5-abb5-5959c475d895.mp3",
        "priority": 1,
        # "num_speakers": 3
    }

    print(f"正在发送ASR任务, Task ID: {task_id}")

    try:
        response = requests.post(API_URL, json=payload, timeout=10)
        response.raise_for_status()
        print(f"任务提交成功! 服务器响应: {response.json()}")
    except requests.exceptions.RequestException as e:
        print(f"任务提交失败: {e}")



def get_result_test(task_id):
    """查看任务结果
    """

    response = requests.get(API_RESULT_URL + f"/{task_id}")
    print(response.json())



if __name__ == "__main__":

    # task_id = f"task-{uuid.uuid4()}"
    # task_id = "task-XXX-OOO-XXX-TTT-XXX"

    # send_asr_test(task_id)
    # get_result_test(task_id)

    # send_asr_test(task_id + "-ttt")
    # send_asr_test(task_id + "-ttt2")

    send_asr_test("13231cd1_ff0838f1-f983-4808-9049-eeba9701bc80")

