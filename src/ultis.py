import io
from pathlib import Path
import os
import warnings
import logging
from typing import Dict, Any, Optional

import numpy as np
import librosa
import torch
import torchaudio

from src.schema import TranscribeResult


def load_audio(audio_source, current_sr=16000, target_sr=16000, normalize=True):
    """统一音频加载, 支持路径、字节流、Numpy、Tensor

    Args:
        audio_source (str | Path | bytes | np.ndarray | torch.tensor): audio source
        current_sr (int, optional): 仅当 audio_source type 为 np.ndarray、torch.tensor 时有效, Defaults to 16000.
        target_sr (int, optional): Defaults to 16000.
        normalize (bool, optional): 默认归一化.

    Returns:
        torch.tensor: audio tensor
        int: sr
        float: total frames
        float: duration time
    """
    waveform = None
    sr = None

    # 路径 或 bytes
    if isinstance(audio_source, (str, Path)):
        waveform, sr = torchaudio.load(audio_source, normalize=normalize)
    elif isinstance(audio_source, bytes):
        waveform, sr = torchaudio.load(io.BytesIO(audio_source), normalize=normalize)

    # ndarray
    elif isinstance(audio_source, np.ndarray):
        waveform = torch.from_numpy(audio_source).float()
        sr = current_sr

    # tensor
    elif isinstance(audio_source, torch.Tensor):
        waveform = audio_source.float()
        sr = current_sr

    else:
        raise TypeError(f"[ERROR] Unsupported audio source type: {type(audio_source)}")

    if waveform.shape[1] == 0:
        raise ValueError("[ERROR] Loaded audio is empty (0 samples).")

    # if dim [samples] -> [channels, samples]
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    # 单通道
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # 重采样
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
        sr = target_sr

    total_frames = waveform.shape[1]
    duration_time = round(total_frames / target_sr, 4)

    return waveform, sr, total_frames, duration_time



def resample(waveform, ori_sr, target_sr):
    """重采样

    Args:
        waveform (torch.tensor)
        ori_sr (int)
        target_sr (int)

    Returns:
        torch.tensor
    """
    if ori_sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=ori_sr, new_freq=target_sr)
        waveform = resampler(waveform)

    return waveform



def get_duration(chunk, sample_rate=16000):
    """计算音频段的时长（秒）

    Args:
        chunk (torch.Tensor): [1, t]
        sample_rate (_type_): Defaults to 16000.

    Returns:
        float: chunk duration
    """
    if not isinstance(chunk, torch.Tensor):
        raise TypeError(f"期望输入为 torch.Tensor, 实际收到 {type(chunk)}")

    if chunk.ndim != 2 or chunk.shape[0] != 1:
        raise ValueError(f"chunk 维度不符, 期望 [1, t], 实际收到 {list(chunk.shape)}")

    t = chunk.shape[1]
    duration = t / sample_rate

    return duration



def clear_environment():
    """for a clean console
    """

    warnings.filterwarnings("ignore", category=UserWarning, module="speechbrain")
    warnings.filterwarnings("ignore", message="torchaudio._backend.list_audio_backends")
    warnings.filterwarnings("ignore", message=".*torchaudio.list_audio_backends.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
    warnings.filterwarnings("ignore", message="TensorFloat-32")
    warnings.filterwarnings("ignore", message="std\(\): degrees of freedom")
    warnings.filterwarnings("ignore", message=".*TorchCodec.*")
    warnings.filterwarnings("ignore", message=".*StreamingMediaDecoder.*")

    # logging.getLogger("modelscope").setLevel(logging.ERROR)
    # logging.getLogger("funasr").setLevel(logging.ERROR)
    # logging.getLogger("funasr").setLevel(logging.INFO)

    # from modelscope.utils.logger import get_logger
    # logger = get_logger()
    # logger.setLevel(logging.ERROR)

    # if torch.cuda.is_available():
    #     torch.backends.cuda.matmul.allow_tf32 = True
    #     torch.backends.cudnn.allow_tf32 = True

    # 关掉 JIT 优化, 换取 asr 的绝对稳定
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)
    torch._C._set_graph_executor_optimize(False)



def prepare_output_path(output_path):
    """判断路径为目录、文件, 创建准备路径

    Args:
        output_path (str): path str.

    Returns:
        tuple[pathlib.Path, bool]: 如果是文件则为 true.
    """

    path = Path(output_path)

    # 判断是文件还是目录
    if path.suffix:
        # 有后缀, 创建其父目录
        target_dir = path.parent
        is_file = True
    else:
        target_dir = path
        is_file = False

    # 递归创建目录
    target_dir.mkdir(parents=True, exist_ok=True)

    # path_type = "文件" if is_file else "目录"
    # print(f"[INFO] 检测到{path_type}路径，确保目录存在: {target_dir}")

    return path, is_file



def cosine_similarity(emb1, emb2):
    """(A · B) / (||A|| * ||B||)

    Args:
        emb1 (np.array | torch.Tensor): audio chunk embedding, dim [256,]
        emb2 (np.array | torch.Tensor): audio chunk embedding, dim [256,]

    Returns:
        float: [-1, 1] => [0, 1]
    """

    if type(emb1) != type(emb2):
        raise ValueError(f"The type must be the same, emb1 type: {type(emb1)}, emb2 type: {type(emb2)}.")

    if isinstance(emb1, np.ndarray):
        denom = (np.linalg.norm(emb1) * np.linalg.norm(emb2)) + 1e-9
        sim = float(np.dot(emb1, emb2) / denom)

    elif isinstance(emb1, torch.Tensor):
        denom = (torch.norm(emb1) * torch.norm(emb2)) + 1e-9
        sim = torch.dot(emb1, emb2) / denom
        sim = sim.item()

    return (sim + 1.0) / 2  # normalize: [-1, 1] => [0, 1]



def cosine_distance(emb1, emb2):
    return 1.0 - cosine_similarity(emb1, emb2)



def matrix_cosine_similarity(emb_lst):
    """矩阵点积余弦

    Args:
        emb_lst (List[np.array]): dim [[256],...], len = B

    Returns:
        List[float]: 点积后的上三角, dim [B,]
    """

    matrix = np.array(emb_lst)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix_normed = matrix / (norms + 1e-9)

    sim_matrix = matrix_normed @ matrix_normed.T

    n = sim_matrix.shape[0]
    iu1 = np.triu_indices(n, k=1)
    similarities = sim_matrix[iu1]

    similarities = [round(sim, 4) for sim in similarities.tolist()]

    return similarities



def pairwise_matrix_cosine_similarity(emb_lst):

    matrix = np.array(emb_lst)

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix_normed = matrix / np.maximum(norms, 1e-9)

    sim_matrix = matrix_normed @ matrix_normed.T

    n = sim_matrix.shape[0]

    results = []

    for i in range(n):
        for j in range(i + 1, n):
            sim = sim_matrix[i, j]

            sim = round(float(sim), 4)

            results.append((i, j, sim))

    return results



def create_response(task_id: str, text: str = "", status: str = "", message: str = "") -> Dict[str, Any]:
    """
    创建返回响应
    """

    response = TranscribeResult(
        task_id=task_id,
        text=text,
        status=status,
        message=message
    )

    return response.model_dump()


