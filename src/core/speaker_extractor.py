import time
from typing import Union, Tuple
import re

from pyannote.audio import Model, Inference
import numpy as np
from scipy.spatial.distance import cdist, cosine
import torch
import torchaudio
import wespeaker
from wesep.cli.extractor import Extractor
from silero_vad import load_silero_vad, get_speech_timestamps, collect_chunks

from src.config import settings
from src.ultis import load_audio, cosine_similarity, matrix_cosine_similarity, pairwise_matrix_cosine_similarity



class SpeakerEmbedding:


    def __init__(self, config_path, device="cpu", debug=False):
        """SpeakerEmbedding

        Args:
            config_path (str): Speaker Embedding config path.
            device (str, optional): Defaults to "cpu".
            debug (bool, optional): 是否输出一些打印.
        """

        self.device = device
        self.config_path = config_path
        self.debug = debug

        if "voxceleb" in config_path or "speaker-diarization-community-1" in config_path:
            self.backend = "pyannote"

            self.emb_model = Model.from_pretrained(config_path)
            self.emb_inference = Inference(self.emb_model, window="whole")
            self.emb_inference.to(device=torch.device(device))

        elif "wespeaker_chinese" in config_path:
            self.backend = "wespeaker"

            self.emb_model = wespeaker.load_model(config_path)
            self.emb_model.set_device(device)

        else:
            raise ValueError(f"Unsupported model: {config_path}")

        self.vad_model = load_silero_vad()

        print(f"[INFO] SpeakerEmbedding loaded successfully on {config_path}, use: {self.device}")



    @torch.no_grad()
    def _extract_pyannote_embedding(self, waveform):
        """extraction for pyannote.

        Args:
            waveform (torch.Tensor): waveform.

        Returns:
            torch.Tensor: dim [256,]
        """

        embedding = self.emb_inference.infer(waveform[None])
        embedding = embedding.squeeze(0)

        return torch.from_numpy(embedding)



    @torch.no_grad()
    def _extract_wespeaker_embedding(self, waveform, sample_rate=16000):
        """extraction for wespeaker, support chinese.

        Args:
            waveform (torch.Tensor): waveform.
            sample_rate (int, optional): Defaults to 16000.

        Returns:
            torch.Tensor: dim [256,]
        """
        embedding = self.emb_model.extract_embedding_from_pcm(pcm=waveform, sample_rate=sample_rate)

        return embedding



    def purified_voice(self, audio_source, sample_rate=16000, min_silence_duration_ms=700, speech_pad_ms=100, output_path=None):
        """声纹提纯

        Args:
            audio_source (str | Path | bytes | np.ndarray | torch.Tensor): 支持路径、字节流、Numpy、Tensor.
            sample_rate (int, optional): Defaults to 16000.
            min_silence_duration_ms (int, optional): 最少静音持续时间, Defaults to 700.
            speech_pad_ms (int, optional): 人声边缘缓冲, Defaults to 100.
            output_path (str, optional): Defaults to None.

        Returns:
            torch.Tensor: [1, t]
        """

        waveform, sr, total_frames, duration_time = load_audio(audio_source, target_sr=sample_rate)
        ori_waveform = waveform.flatten()

        speech_timestamps = get_speech_timestamps(
            ori_waveform,
            self.vad_model,
            sampling_rate=sample_rate,
            threshold=0.5,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms
        )

        if speech_timestamps:

            purified_waveform = collect_chunks(speech_timestamps, ori_waveform)
            purified_waveform = purified_waveform[None, :]

            if output_path:
                torchaudio.save(output_path, purified_waveform, sample_rate, encoding="PCM_S", bits_per_sample=16)

                if self.debug:
                    print(f"提纯完成, waveform shape: {ori_waveform.shape}, purified_waveform shape: {purified_waveform.shape}, 已成功保存至：{output_path}")

            return purified_waveform

        else:
            if self.debug:
                print("未在音频中检测到有效人声。")

            return ori_waveform[None, :]



    def __call__(self, audio_source, sample_rate=16000):
        """说话人 embedding 提取

        Args:
            audio_source (str | Path | bytes | np.ndarray | torch.Tensor): 支持路径、字节流、Numpy、Tensor.
            sample_rate (int): Defaults to 16000.

        Returns:
            torch.Tensor: dim [256,]
            float: use time.
        """

        start_time = time.time()
        waveform, sr, total_frames, duration_time = load_audio(audio_source, target_sr=sample_rate)

        if self.backend == "pyannote":
            embedding = self._extract_pyannote_embedding(waveform)

        elif self.backend == "wespeaker":
            embedding = self._extract_wespeaker_embedding(waveform, sample_rate)


        return embedding, round(time.time() - start_time, 4)



class SpeakerExtractor(Extractor):


    def __init__(self, config_path, sample_rate=16000, device="cpu"):
        """SpeakerExtractor

        Args:
            config_path (str): Speaker Extractor config path.
            sample_rate (int): Defaults to 16000.
            device (str, optional): Defaults to "cpu".
        """
        super().__init__(model_dir=config_path)

        self.set_resample_rate(sample_rate)
        self.set_vad(True)
        self.set_device(device)
        self.set_output_norm(True)



    @torch.no_grad()
    def __call__(self, audio_source, audio_source_enroll, sample_rate=16000, output_path=None):
        """TSE

        Args:
            audio_source (str | Path | bytes | np.ndarray | torch.Tensor): 支持路径、字节流、Numpy、Tensor.
            audio_source_enroll (str | Path | bytes | np.ndarray | torch.Tensor): 已“注册”的说话人音频(声纹).
            sample_rate (int, optional): Defaults to 16000.
            output_path (str, optional): Defaults to None.

        Returns:
            torch.Tensor: target audio extracted, dim [1,t].
            float: use time.
        """

        start_time = time.time()
        waveform, _, _, _ = load_audio(audio_source, target_sr=sample_rate)
        waveform_enroll, _, _, _ = load_audio(audio_source_enroll, target_sr=sample_rate)

        speech = self.extract_speech_from_pcm(pcm_mix=waveform,
                                                     sample_rate_mix=sample_rate,
                                                     pcm_enroll=waveform_enroll,
                                                     sample_rate_enroll=sample_rate)

        if output_path:
            if speech is not None:
                if self.output_norm:
                    speech = speech / abs(speech).max(dim=1, keepdim=True).values * 0.9

                torchaudio.save(output_path, speech, sample_rate, encoding="PCM_S", bits_per_sample=16)
            else:
                print("Fails to extract the target speech.")

        return speech, round(time.time() - start_time, 4)





if __name__ == '__main__':

    # ========== embedding ==========

    # audio_path = "data/debug_data/recognize_audio_chunk/0_SPEAKER_00.wav"
    # audio_path_lst = [
    #     audio_path,
    #     "assets/chunks/SPEAKER_00_7.wav",
    #     "data/debug_data/recognize_audio_chunk/2_SPEAKER_00.wav",
    #     "data/debug_data/recognize_audio_chunk/20_SPEAKER_00.wav",
    #     "data/debug_data/recognize_audio_chunk/34_SPEAKER_00.wav",
    #     "data/debug_data/recognize_audio_chunk/90_SPEAKER_00.wav",
    #     "data/debug_data/recognize_audio_chunk/76_SPEAKER_00.wav",
    #     "data/debug_data/recognize_audio_chunk/14_SPEAKER_00.wav",
    #     "data/debug_data/recognize_audio_chunk/39_SPEAKER_01.wav",
    #     "data/debug_data/recognize_audio_chunk/46_SPEAKER_01.wav",
    # ]

    spk_embedding = SpeakerEmbedding(settings.SPEAKER_EMB_PATH, debug=True)

    # # emb1, _ = spk_embedding(audio_source=audio_path_lst[1])
    # # emb2, _ = spk_embedding(audio_source=audio_path_lst[2])
    # emb3, _ = spk_embedding(audio_source="data/debug_data/recognize_audio_chunk/32_SPEAKER_00.wav")
    # print(cosine_similarity(emb1, emb2))
    # print(cosine_similarity(emb1, emb3))
    # print(cosine_similarity(emb2, emb3))

    # emb_lst = []
    # for emb_path in audio_path_lst:
    #     emb, _ = spk_embedding(audio_source=emb_path)
    #     emb_lst.append(emb)

    # # print(matrix_cosine_similarity(emb_lst))

    # re_match = r"(?:\d+_)?SPEAKER_\d{2}"
    # for i, j, sim in pairwise_matrix_cosine_similarity(emb_lst):
    #     tmpi = re.search(re_match, audio_path_lst[i])
    #     tmpj = re.search(re_match, audio_path_lst[j])
    #     print(f"{tmpi.group()} <-> {tmpj.group()}: {sim}")

    spk_embedding.purified_voice("data/debug_data/recognize_audio_chunk/0_SPEAKER_00.wav", output_path="output/ttt.wav")



    # ========== extractor ==========
    # audio_path_enroll = "assets/2026-4-20/潍坊-XXX.mp3"
    # audio_path1 = "data/debug_data/recognize_audio_chunk/32_SPEAKER_00.wav"   # 有重叠
    # audio_path2 = ""   # 无目标声音

    # spk_extractor = SpeakerExtractor(settings.SPEAKER_EXTRACTOR_PATH, device="cuda:0")
    # speech, use_time = spk_extractor(audio_path1, audio_path_enroll, output_path="output/extract.wav")
    # print(f"[INFO] speech: {speech.shape}, use time: {use_time}")

