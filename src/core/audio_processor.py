import os
from pathlib import Path
from typing import Optional
import time
import yamlargparse

import numpy as np
import librosa
import torch
import torchaudio
from clearvoice import ClearVoice
from clearvoice.network_wrapper import network_wrapper
from clearvoice.networks import SpeechModel

from src.config import settings
from src.ultis import load_audio, prepare_output_path, resample



class SmartSpeechModel(SpeechModel):

    def __init__(self, args, device):
        super().__init__(args)

        self.device = device



class CLS_MossFormer2_SE_48K(SmartSpeechModel):
    """
    A subclass of SpeechModel that implements the MossFormer2 architecture for
    48 kHz speech enhancement.

    Args:
        args (Namespace): The argument parser containing model configurations and paths.
    """

    def __init__(self, args, device):

        super(CLS_MossFormer2_SE_48K, self).__init__(args, device)

        from clearvoice.models.mossformer2_se.mossformer2_se_wrapper import MossFormer2_SE_48K

        self.model = MossFormer2_SE_48K(args).model
        self.name = 'MossFormer2_SE_48K'

        self.load_model()
        self.model.to(device)
        self.model.eval()



class CLS_MossFormer2_SS_16K(SmartSpeechModel):
    """
    A subclass of SpeechModel that implements the MossFormer2 architecture for
    16 kHz speech separation.

    Args:
        args (Namespace): The argument parser containing model configurations and paths.
    """

    def __init__(self, args, device):

        super(CLS_MossFormer2_SS_16K, self).__init__(args, device)

        from clearvoice.models.mossformer2_ss.mossformer2 import MossFormer2_SS_16K

        self.model = MossFormer2_SS_16K(args).model
        self.name = 'MossFormer2_SS_16K'

        self.load_model()
        self.model.to(device)
        self.model.eval()



class SmartClearVoice():


    def __init__(self, task, model_name, device="cuda:0"):
        """为灵活加载适配模型, 减少冗余

        Args:
            task (str): the task matching any of the provided tasks:
                        'speech_enhancement'
                        'speech_separation'
            model_name (str): the model names matching any of the provided models:
                        'MossFormer2_SE_48K'
                        'MossFormer2_SS_16K'
            device (str): device
        """

        self.task = task
        self.model_name = model_name
        self.config_path = Path(f"{settings.AUDIO_PROCESS_PATH}/{model_name}.yaml")
        self.device = device
        self.num_gpu = torch.device(device).index

        self.model = self._load_model()   # TODO: 1卡有额外400M显存占用

        print(f"[INFO] SmartClearVoice loaded successfully on {self.config_path}, use: {self.device}, task: {self.task}, model_name: {self.model_name}")



    def _load_model(self):

        if self.task == 'speech_enhancement':
            self.load_args_se()
        elif self.task == 'speech_separation':
            self.load_args_ss()
        else:
            raise ValueError(f'{self.task} is not supported, please select from: "speech_enhancement", "speech_separation"')

        self.args.task = self.task
        self.args.network = self.model_name
        self.args.num_gpu = self.num_gpu

        if self.args.network == 'MossFormer2_SE_48K':
            self.network = CLS_MossFormer2_SE_48K(self.args, self.device)

        elif self.args.network == 'MossFormer2_SS_16K':
            self.network = CLS_MossFormer2_SS_16K(self.args, self.device)
        else:
            raise ValueError(f'{self.model_name} is not supported, please select from: "MossFormer2_SE_48K", "MossFormer2_SS_16K"')

        return self.network



    def load_args_se(self):
        """
        Loads the arguments for the speech enhancement task using a YAML config file.
        Sets the configuration path and parses all the required parameters such as
        input/output paths, model settings, and FFT parameters.
        """
        parser = yamlargparse.ArgumentParser("Settings")

        # General model and inference settings
        parser.add_argument('--config', default=str(self.config_path), help="Path to configuration file", action=yamlargparse.ActionConfigFile)
        parser.add_argument('--mode', type=str, default='inference', help='Modes: train or inference')
        parser.add_argument('--checkpoint-dir', dest='checkpoint_dir', type=str, default='checkpoints/FRCRN_SE_16K', help='Checkpoint directory')
        parser.add_argument('--input-path', dest='input_path', type=str, help='Path for noisy audio input')
        parser.add_argument('--output-dir', dest='output_dir', type=str, help='Directory for enhanced audio output')
        parser.add_argument('--use-cuda', dest='use_cuda', default=1, type=int, help='Enable CUDA (1=True, 0=False)')
        parser.add_argument('--num-gpu', dest='num_gpu', type=int, default=self.num_gpu, help='Number of GPUs to use')

        # Model-specific settings
        parser.add_argument('--network', type=str, help='Select SE models: FRCRN_SE_16K, MossFormer2_SE_48K')
        parser.add_argument('--sampling-rate', dest='sampling_rate', type=int, default=16000, help='Sampling rate')
        parser.add_argument('--one-time-decode-length', dest='one_time_decode_length', type=float, default=60.0, help='Max segment length for one-pass decoding')
        parser.add_argument('--decode-window', dest='decode_window', type=float, default=1.0, help='Decoding chunk size')

        # FFT parameters for feature extraction
        parser.add_argument('--window-len', dest='win_len', type=int, default=400, help='Window length for framing')
        parser.add_argument('--window-inc', dest='win_inc', type=int, default=100, help='Window shift for framing')
        parser.add_argument('--fft-len', dest='fft_len', type=int, default=512, help='FFT length for feature extraction')
        parser.add_argument('--num-mels', dest='num_mels', type=int, default=60, help='Number of mel-spectrogram bins')
        parser.add_argument('--window-type', dest='win_type', type=str, default='hamming', help='Window type: hamming or hanning')

        # Parse arguments from the config file
        self.args = parser.parse_args(["--config", str(self.config_path)])



    def load_args_ss(self):
        """
        Loads the arguments for the speech separation task using a YAML config file.
        This method sets parameters such as input/output paths, model configurations,
        and encoder/decoder settings for the MossFormer2-based speech separation model.
        """
        parser = yamlargparse.ArgumentParser("Settings")

        # General model and inference settings
        parser.add_argument('--config', default=str(self.config_path), help="Path to configuration file", action=yamlargparse.ActionConfigFile)
        parser.add_argument('--mode', type=str, default='inference', help='Modes: train or inference')
        parser.add_argument('--checkpoint-dir', dest='checkpoint_dir', type=str, default='checkpoints/FRCRN_SE_16K', help='Checkpoint directory')
        parser.add_argument('--input-path', dest='input_path', type=str, help='Path for mixed audio input')
        parser.add_argument('--output-dir', dest='output_dir', type=str, help='Directory for separated audio output')
        parser.add_argument('--use-cuda', dest='use_cuda', default=1, type=int, help='Enable CUDA (1=True, 0=False)')
        parser.add_argument('--num-gpu', dest='num_gpu', type=int, default=self.num_gpu, help='Number of GPUs to use')

        # Model-specific settings for speech separation
        parser.add_argument('--network', type=str, help='Select SS models: MossFormer2_SS_16K')
        parser.add_argument('--sampling-rate', dest='sampling_rate', type=int, default=16000, help='Sampling rate')
        parser.add_argument('--num-spks', dest='num_spks', type=int, default=2, help='Number of speakers to separate')
        parser.add_argument('--one-time-decode-length', dest='one_time_decode_length', type=float, default=60.0, help='Max segment length for one-pass decoding')
        parser.add_argument('--decode-window', dest='decode_window', type=float, default=1.0, help='Decoding chunk size')

        # Encoder settings
        parser.add_argument('--encoder_kernel-size', dest='encoder_kernel_size', type=int, default=16, help='Kernel size for Conv1D encoder')
        parser.add_argument('--encoder-embedding-dim', dest='encoder_embedding_dim', type=int, default=512, help='Embedding dimension from encoder')

        # MossFormer model parameters
        parser.add_argument('--mossformer-squence-dim', dest='mossformer_sequence_dim', type=int, default=512, help='Sequence dimension for MossFormer')
        parser.add_argument('--num-mossformer_layer', dest='num_mossformer_layer', type=int, default=24, help='Number of MossFormer layers')

        # Parse arguments from the config file
        self.args = parser.parse_args(['--config', str(self.config_path)])



    @torch.no_grad()
    def __call__(self, audio_source, current_sr=16000, target_sr=16000, output_path=None):
        """Support 语音降噪、语音分离

        Args:
            audio_source (str | Path | bytes | np.ndarray | torch.tensor): 支持路径、字节流、Numpy、Tensor.
            current_sr (int, optional): Defaults to 16000.
            target_sr (int, optional): 降噪为 48000. Defaults to 16000.
            output_path (str, optional): 目录 | 文件

        Returns:
            torch.tensor: audio tensor
                        SE dim (1, num_samples) 48k
                        SS dim (2, 1, num_samples) 16k, num_spks=2
            int: sr
            float: duration time
            float: use time
        """
        start_time = time.time()

        if self.task == "speech_enhancement":
            waveform, sr, total_frames, duration_time = load_audio(audio_source, current_sr=current_sr, target_sr=48000)

        elif self.task == "speech_separation":
            waveform, sr, total_frames, duration_time = load_audio(audio_source, current_sr=current_sr, target_sr=target_sr)

        # decode
        waveform = self.model.decode_data(waveform.numpy())

        if isinstance(waveform, np.ndarray):
            waveform = torch.from_numpy(waveform)
            waveform = waveform.to(torch.float32)

        use_time = round(time.time() - start_time, 4)

        if output_path:
            self.save_voice(waveform, target_sr, output_path)

        return waveform, sr, duration_time, use_time



    def save_voice(self, waveform, sample_rate=16000, output_path="./output/"):
        """save voice

        Args:
            waveform (torch.Tensor): audio tensor
                    SE dim (1, num_samples) 48k
                    SS dim (2, 1, num_samples) 16k, num_spks=2
            sample_rate (int, optional): Defaults to 16000.
            output_path (str, optional): 针对 SE 保存为单个文件，针对 SS 保存为目录下的多个索引文件.
        """

        output_path, is_file = prepare_output_path(output_path)

        if is_file and self.task == "speech_enhancement":
            waveform = resample(waveform, 48000, sample_rate)
            torchaudio.save(str(output_path), waveform.cpu(), sample_rate, encoding="PCM_S", bits_per_sample=16)

        elif not is_file and self.task == "speech_separation":
            num_spks = waveform.shape[0]

            for i in range(num_spks):
                spk_waveform = waveform[i]
                file_path = output_path / f"{i}.wav"
                torchaudio.save(str(file_path), spk_waveform.cpu(), sample_rate, encoding="PCM_S", bits_per_sample=16)

        else:
            raise ValueError(f"output_path 有误: {output_path}, 降噪为指定wav文件, 分离为指定目录.")



class DNSMOSPro():
    """https://www.isca-archive.org/interspeech_2024/cumlin24_interspeech.html
    """

    def __init__(self, model_path, device="cpu"):
        """cnns 代替基于 vad 的动态信噪比计算.

        Args:
            model_path (str): model path
            device (str, optional): Defaults to "cpu".
        """

        self.model = torch.jit.load(model_path, map_location=torch.device(device))
        self.model.eval()

        print(f"[INFO] DNSMOSPro loaded successfully on {model_path}, use: {device}")



    @torch.no_grad()
    def __call__(self, audio_source, mos_threshold=2.2):
        """The mean can be used as a scalar prediction of MOS. Recommended input duration is 10 s, and should be of 16 kHz sample rate.

        Args:
            audio_source (str | np.array | torch.Tensor): audio source, 建议 10s.
            mos_threshold (float, optional): 低于此阈值视为含噪声. Defaults to 2.2.

        Returns:
            bool: 是否为含噪声.
            float: MOS mean.
            float: MOS variance.
        """

        audio_source, sr, _, _ = load_audio(audio_source)

        is_noise = False

        spec = self.extract_acoustic_features(audio_source)

        # (T, Freq) -> (1, 1, Freq, T)
        prediction = self.model(spec[None, None, ...])

        mean = prediction[:, 0].item()
        variance = prediction[:, 1].item()

        if mean < mos_threshold:
            is_noise = True

        return is_noise, round(mean, 4), round(variance, 4)



    def extract_acoustic_features(self, audio_source, win_length=320, hop_length=160, n_fft=320, use_log=True, use_magnitude=True, n_mels: Optional[int] = None):
        """音频信号转声学特征(STFT / Mel), 弃用 torch.stft 改用 librosa, 支持 幅度提取、对数缩放.

        Args:
            audio_source (torch.Tensor): audio source, [1, T].
            win_length (int, optional): 窗函数长度(采样点数), 决定频率分辨率. Defaults to 320.
            hop_length (int, optional): 帧移长度(采样点数), 决定时间分辨率, 即相邻两帧之间的重叠. Defaults to 160.
            n_fft (int, optional): fft 点数, n_fft >= win_length. Defaults to 320.
            use_log (bool, optional): 是否应用 ln 缩放, 将幅度谱转换为对数域, 模拟人耳听觉特性. Defaults to True.
            use_magnitude (bool, optional): 是否计算幅度谱(取绝对值), 若为 False, STFT 将返回复数结果。 Defaults to True.
            n_mels (int, optional): 梅尔滤波器组的数量, 如果为 None 则计算标准 STFT; 若指定数值, 则计算 Mel 频谱. Defaults to None.

        Returns:
            torch.Tensor: (T, Freq).
        """

        # 对数运算必须用于实数幅度上
        if use_log and not use_magnitude:
            raise ValueError('Log is only available if the magnitude is to be computed.')

        if isinstance(audio_source, torch.Tensor):
            audio_source = audio_source.numpy()

        if audio_source.ndim != 1:
            audio_source = audio_source.squeeze()

        if n_mels is None:
            spec = librosa.stft(y=audio_source, win_length=win_length, hop_length=hop_length, n_fft=n_fft)
        else:
            spec = librosa.feature.melspectrogram(y=audio_source, win_length=win_length, hop_length=hop_length, n_fft=n_fft, n_mels=n_mels)

        # (Freq, T) -> (T, Freq)
        spec = spec.T

        # 幅度提取: 取绝对值, 将复数转为实数
        if use_magnitude:
            spec = np.abs(spec)

        # 对数处理: ln 缩放，增加数值稳定性约束
        if use_log:
            # 限制范围防止 log(0) 导致无穷大或负无穷
            spec = np.clip(spec, 10 ** (-7), 10 ** 7)
            spec = np.log10(spec)

        return torch.FloatTensor(spec)



class DBFSAdjust():
    """基于 Torch 的分贝自适应调整, 弃用 pydub.
    """


    def __init__(self, device="cpu", debug=False):
        self.device = device
        self.debug = debug



    def __call__(self, audio_source, dbfs_threshold=-30.0, sample_rate=16000):
        """获取当前分贝

        Args:
            audio_source (str | np.ndarray | torch.Tensor): audio source, (1, T).
            dbfs_threshold (float, optional): 低于该阈值认为声音过小, 需增益. Defaults to -30.0.
            sample_rate (int, optional): 采样率. Defaults to 16000.

        Returns:
            float: 当前片段的 dBFS 值.
            bool: True 为低音量需提高 (底噪也会随之提升).
        """

        is_low = False

        audio_source, _, _, _ = load_audio(audio_source, target_sr=sample_rate)
        current_dbfs = self.dbfs(audio_source)

        if current_dbfs < dbfs_threshold:
            is_low = True

        return current_dbfs, is_low



    def dbfs(self, audio_source):
        """get dbfs.

        Args:
            audio_source (torch.Tensor): _description_

        Returns:
            float: 当前片段的 dBFS 值.
        """

        # dBFS (基于归一化后的浮点数, 参考值为 1.0)
        rms = torch.sqrt(torch.mean(audio_source**2))
        current_dbfs = 20 * torch.log10(rms + 1e-10)

        return round(current_dbfs.item(), 4)



    def adjust(self, audio_source, current_dbfs, dbfs_low_threshold=-50.0, target_dbfs=-27.0, sample_rate=16000, output_path=None):
        """自适应分贝调整

        Args:
            audio_source (str | np.ndarray | torch.Tensor): audio source, (1, T).
            current_dbfs (float): 当前分贝.
            dbfs_low_threshold (float, optional): 低于该阈值认为无效声音. Defaults to -50.0.
            target_dbfs (float, optional): 目标分贝. Defaults to -27.0.
            sample_rate (int, optional): Defaults to 16000.
            output_path (str, optional): Defaults to None.

        Returns:
            torch.Tensor: audio source adjust (1, T).
            float: 调整后的 dBFS 值.
        """

        audio_source, _, _, _ = load_audio(audio_source, target_sr=sample_rate)

        if current_dbfs < dbfs_low_threshold:

            if self.debug:
                print(f"[INFO] 检测到极低音量 ({current_dbfs:.2f}), 认为无效声音, 进一步压低处理.")

            return audio_source * 0.1, -100.0

        gain_db = target_dbfs - current_dbfs
        gain_factor = 10 ** (gain_db / 20)       # dB 转线性增益系数, 系数 = 10^(db/20)

        if self.debug:
            print(f"[INFO] 检测到低音量: {current_dbfs:.2f} dB, 提升: {gain_db}, 提升系数: {gain_factor:.2f}")

        # 原始波形最大峰值
        current_max = torch.max(torch.abs(audio_source))

        # 确保放大后的峰值不超过 0.9, 如果 (当前峰值 * 增益系数) 会爆音，就调低增益系数
        if (current_max * gain_factor) > 0.9:
            gain_factor = 0.9 / (current_max + 1e-10)

            if self.debug:
                print(f"[INFO] 原始波形最大峰值: {current_max:.2f}, 为保波形不失真，调整系数为: {gain_factor:.2f}")

        audio_source_adjust = audio_source * gain_factor   # TODO: 底噪也会随之提升.

        final_dbfs = self.dbfs(audio_source_adjust)

        if self.debug and output_path:
            torchaudio.save(output_path, audio_source_adjust.cpu(), sample_rate, encoding="PCM_S", bits_per_sample=16)

        return audio_source_adjust, final_dbfs





if __name__ == '__main__':

    # wav_file = "assets/wangguisen.wav"
    # wav_file = "assets/SPEAKER_02_17_noise.wav"
    # wav_file = "/home/wangguisen/projects/smart-transcribe/output/7_SPEAKER_02_.wav"
    # wav_file = "/home/wangguisen/projects/smart-transcribe/output/merged.wav"
    # wav_file = "/home/wangguisen/projects/smart-transcribe/output/denoise.wav"
    # wav_file = "/home/wangguisen/projects/smart-transcribe/data/debug_data/refine_speaker_diarization/7_SPEAKER_02.wav"
    # wav_file = "output/adjust.wav"
    # wav_file = "output/denoise.wav"
    # wav_file = "data/debug_data/refine_speaker_diarization/5_SPEAKER_02.wav"
    # wav_file = "data/debug_data/auto_adjust/51_SPEAKER_02.wav"
    # wav_file = "data/debug_data/auto_adjust/30_SPEAKER_00.wav"
    wav_file = "data/debug_data/recognize_audio_chunk/28_SPEAKER_01.wav"
    # wav_file = "output/tmp1.wav"
    # wav_file = "/home/wangguisen/projects/smart-transcribe/data/debug_data/recognize_audio_chunk/7_SPEAKER_02.wav"

    # ========== denoise ==========

    denoise_pipeline = SmartClearVoice(
        task='speech_enhancement',
        model_name="MossFormer2_SE_48K",
        device="cuda:0"
    )

    # wav_file, sr, total_frames, duration_time = load_audio(wav_file, target_sr=48000)
    # torchaudio.save("output/tmp1-read.wav", wav_file, 48000, encoding="PCM_S", bits_per_sample=16)

    _, _, _, use_time = denoise_pipeline(wav_file, output_path="output/denoise.wav")
    print("[INFO] SE use_time: ", use_time)

    # ========== separation ==========

    # # separate_pipeline = SmartClearVoice(
    # #     task='speech_separation',
    # #     model_name="MossFormer2_SS_16K",
    # #     device="cuda:0"
    # # )
    # # _, _, _, use_time = separate_pipeline(wav_file, output_path="./output")
    # # print("[INFO] SS use_time: ", use_time)

    # ========== mos ==========

    # dnsmoss = DNSMOSPro(model_path=settings.MOS_MODEL_PATH)
    # is_noise, mean, variance = dnsmoss(wav_file, mos_threshold=settings.MOS_THRESHOLD)
    # print(f"[INFO] is_noise: {is_noise}, mean: {mean}, variance: {variance}")

    # ========== dbfs ==========

    # dbfsadjust = DBFSAdjust(debug=True)
    # current_dbfs, is_low = dbfsadjust(wav_file, dbfs_threshold=settings.DBFS_THRESHOLD, sample_rate=settings.SAMPLE_RATE)
    # print(f"[INFO] is_low: {is_low}, 当前段平均音量: {current_dbfs:.2f} dBFS")
    # if is_low:
    #     waveform, current_dbfs = dbfsadjust.adjust(wav_file, current_dbfs=current_dbfs,
    #                                                dbfs_low_threshold=settings.DBFS_LOW_THRESHOLD,
    #                                                target_dbfs=settings.TARGET_DBFS, sample_rate=settings.SAMPLE_RATE,
    #                                                output_path="output/adjust.wav")
    #     print(f"[INFO] 调整后音频: {current_dbfs}")

