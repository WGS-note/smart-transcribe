import logging
import time
import os
import gc
import traceback
from pathlib import Path
import functools
import shutil

import torch
import torchaudio

from src.config import settings
from src.core import SpeakerDiarizer, ASRModel, SmartClearVoice, DNSMOSPro, DBFSAdjust, SpeakerEmbedding, SpeakerExtractor
from src.ultis import load_audio, resample, get_duration


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DEVICE = os.getenv("DEVICE", "cuda:0")



class SmartTranscribePipeline:


    def __init__(self, device, debug=False):
        """Smart Transcribe Pipeline

        Args:
            device (str): 便于不同 worker 挂载显卡.
            debug (bool, optional): saving during debugging, 开启后，中间产物将保存至 `./data/debug_data/` 下的对应子目录：
                - `speaker_diarization`: 说话人分离的首次结果.
                - `refine_speaker_diarization`: 说话人分离的二次结果.
                - `get_overlap`: 首次分离的重叠结果.
                - `map_overlap_idx`: 二次分离的重叠结果.
                - `auto_adjust`: 自适应调整结果.
                - `recognize_audio_chunk`: 每段语音识别的结果.
        """
        self.sample_rate = settings.SAMPLE_RATE
        self.device = device
        self.debug = debug
        self.debug_path = Path("data/debug_data")
        self.debug_path.mkdir(parents=True, exist_ok=True)

        try:
            self.diarizer = SpeakerDiarizer(settings.SPEAKER_DIARIZATION_PATH, device=self.device)

            self.asr_processer = ASRModel(asr_model_dir=settings.ASR_MODEL_PATH,
                                          punc_model_dir=settings.PUNC_MODEL_PATH,
                                          context_path=settings.ASR_CONTEXT_PATH,
                                          context_score=settings.ASR_CONTEXT_SCORE,
                                          sample_rate=self.sample_rate,
                                          device="cpu")

            self.denoiser = SmartClearVoice(task='speech_enhancement',
                                            model_name="MossFormer2_SE_48K",
                                            device=self.device)

            self.dnsmosser = DNSMOSPro(model_path=settings.MOS_MODEL_PATH, device="cpu")

            self.dbfs_adjuster = DBFSAdjust(device="cpu")

            self.spk_embedding = SpeakerEmbedding(settings.SPEAKER_EMB_PATH, device="cpu", debug=self.debug)

            # self.spk_extractor = SpeakerExtractor(settings.SPEAKER_EXTRACTOR_PATH, device=self.device)

            logging.info(f"【SmartTranscribePipeline】Ready.")

        except Exception as e:
            logging.error(f"【SmartTranscribePipeline】init error: {e} \n{traceback.format_exc()}")
            raise ValueError(f"SmartTranscribePipeline init error.")



    @staticmethod
    def auto_debug_dir(func):
        """
        为便于调试, 根据方法名在 self.debug_path 下自动创建子目录, 查看音频、文本等.
        """
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            if self.debug:
                # e.g. _recognize_audio_chunk -> recognize_audio_chunk
                folder_name = func.__name__.lstrip('_')
                save_debug_path = self.debug_path / folder_name

                if save_debug_path.exists():
                    try:
                        shutil.rmtree(save_debug_path)
                    except Exception as e:
                        logging.warning(f"【SmartTranscribePipeline】auto_debug_dir 清理历史 debug 文件失败: {e} \n{traceback.format_exc()}")

                save_debug_path.mkdir(parents=True, exist_ok=True)

                self.current_debug_dir = str(save_debug_path)

            return func(self, *args, **kwargs)
        return wrapper



    def _read_audio_chunks(self, waveform, diarization_lst, sample_rate=16000, pad_start=0., pad_end=0., read_full_timestamp=False):
        """通用的音频切片生成器

        Args:
            waveform (torch.Tensor): 整段音频, [1, T].
            diarization_lst (List[Dict]): 说话人时间戳列表, e.g. [{'start': 5.9035, 'end': 18.1547, 'speaker': 'SPEAKER_01'}, ...].
            sample_rate (int, optional): Defaults to 16000.
            pad_start (float, optional): 前向扩充(秒). Defaults to 0..
            pad_end (float, optional): 后向扩充(秒). Defaults to 0..
            read_full_timestamp (bool, optional): 针对重叠时间段保存时, 是否已 full_start、full_end 来读取, 区别于 start、end, 在重叠时, 后者为准确的重叠时间(由 pyannote 返回), 前者为说话人分离结果后处理后的再次映射.

        Yields:
            int: chunk index.
            Dict: 当前说话人时间戳, e.g. {'start': 5.9035, 'end': 18.1547, 'speaker': 'SPEAKER_01'}.
            torch.Tensor: audio chunk, [1, t].
        """

        read_start_key, read_end_key = "start", "end"

        if read_full_timestamp:
            read_start_key, read_end_key = "full_start", "full_end"

        total_samples = waveform.shape[-1]

        for i, segment in enumerate(diarization_lst):

            # if "chunk" in segment and segment["chunk"] is not None:
            #     # 如果 chunk 已存在则直接返回
            #     yield i, segment, segment["chunk"]
            #     continue

            start_sample = max(0, int((segment[read_start_key] - pad_start) * sample_rate))
            end_sample = min(total_samples, int((segment[read_end_key] + pad_end) * sample_rate))

            chunk = waveform[:, start_sample:end_sample].clone()

            # 如果 chunk 已存在
            if "chunk" in segment and segment["chunk"] is not None:

                offset_start = int((segment[read_start_key] * sample_rate)) - start_sample
                chunk_len = segment["chunk"].shape[-1]

                chunk[:, offset_start : offset_start + chunk_len] = segment["chunk"]

            yield i, segment, chunk



    def __call__(self, task_id, audio_path, sample_rate=16000, min_speakers=None, num_speakers=None, max_speakers=None):
        """transcribe pipeline.

        1. 说话人首次分离
        2. 重叠结果提取
        3. 说话人二次分离提炼
        4. 二次分离提炼后, 重叠结果自适应
        5. 自适应调整: 分贝, 噪声
        6. 自适应 speaker 修正
        7. ASR + punc

        Args:
            task_id (str): task id.
            audio_path (str): audio path.
            sample_rate (int, optional): Defaults to 16000.
            min_speakers (int, optional): min_speakers.
            num_speakers (int, optional): num_speakers.
            max_speakers (int, optional): max_speakers.

        Returns:
            str: e.g. "说话人1：xxx\n说话人2：xxx\n说话人3：xxx..."
        """

        if not os.path.exists(audio_path):
            raise ValueError(f"未找到本地缓存文件: {audio_path}")

        source_waveform, _, _, duration_time = load_audio(audio_path, target_sr=sample_rate)

        # 说话人首次分离
        diarization, diarization_lst, num_spk = self._speaker_diarization(task_id=task_id,
                                                                          waveform=source_waveform,
                                                                          duration_time=duration_time,
                                                                          sample_rate=sample_rate,
                                                                          min_speakers=min_speakers,
                                                                          num_speakers=num_speakers,
                                                                          max_speakers=max_speakers,
                                                                          step_name="Step1")

        if not diarization_lst:
            raise ValueError(f"The number of speaker diarization is {len(diarization_lst)}, 怀疑音频 {audio_path} 无有效人声, num_spk: {num_spk}.")

        # 重叠结果提取
        overlap_lst = self._get_overlap(task_id=task_id,
                                        waveform=source_waveform,
                                        diarization=diarization,
                                        diarization_lst=diarization_lst,
                                        sample_rate=sample_rate,
                                        overlap_threshold=settings.OVERLAP_THRESHOLD,
                                        step_name="Step2")

        # 说话人二次分离提炼
        refined_diarization_lst = self._refine_speaker_diarization(task_id=task_id,
                                                                   waveform=source_waveform,
                                                                   diarization_lst=diarization_lst,
                                                                   sample_rate=sample_rate,
                                                                   max_gap=settings.DIARIZATION_MAX_GAP,
                                                                   min_duration=settings.DIARIZATION_MIN_DURATION,
                                                                   step_name="Step3")

        # 二次分离提炼后, 重叠结果自适应
        map_overlap_lst = self._map_overlap_idx(task_id=task_id,
                                                waveform=source_waveform,
                                                overlap_lst=overlap_lst,
                                                diarization_lst=refined_diarization_lst,
                                                sample_rate=sample_rate,
                                                step_name="Step4")

        # 自适应调整: 分贝, 噪声
        adjust_diarization_lst = self._auto_adjust(task_id=task_id,
                                                   waveform=source_waveform,
                                                   diarization_lst=refined_diarization_lst,
                                                   sample_rate=sample_rate,
                                                   dbfs_threshold=settings.DBFS_THRESHOLD,
                                                   dbfs_low_threshold=settings.DBFS_LOW_THRESHOLD,
                                                   target_dbfs=settings.TARGET_DBFS,
                                                   denoise_window=settings.DENOISE_WINDOW,
                                                   dbfs_window=settings.DBFS_WINDOW,
                                                   mos_threshold=settings.MOS_THRESHOLD,
                                                   step_name="Step5")

        # TODO 自适应 speaker 修正
        # self._auto_speaker_check()
        # 1/0

        # TODO 自适应重叠提取

        # ASR + punc
        result_text = self._recognize_audio_chunk(task_id=task_id,
                                                 waveform=source_waveform,
                                                #  diarization_lst=refined_diarization_lst,
                                                 diarization_lst=adjust_diarization_lst,
                                                 overlap_lst=map_overlap_lst,
                                                 sample_rate=sample_rate,
                                                 pad_start=settings.PAD_START,
                                                 pad_end=settings.PAD_END,
                                                 step_name="Step6")

        return result_text



    @auto_debug_dir
    def _speaker_diarization(self, task_id, waveform, duration_time, sample_rate=16000, num_speakers=None, min_speakers=None, max_speakers=None, step_name="step1"):
        """说话人分离 (首次)

        1. segmentation.
        2. speaker_counting.
        3. embeddings.
        4. discrete_diarization.

        Args:
            task_id (str): task id.
            waveform (torch.Tensor): 原始音频 Tensor [1, T].
            duration_time (float): duration time.
            sample_rate (int, optional): Defaults to 16000.
            num_speakers (int, optional): num_speakers.
            min_speakers (int, optional): min_speakers.
            max_speakers (int, optional): max_speakers.
            step_name (str, optional): Step 1 is for logging.

        Returns:
            Annotation: pyannote.audio.pipelines.speaker_diarization.DiarizeOutput.
            List[Dict]: 说话人时间戳列表, e.g. [{'start': 5.9035, 'end': 18.1547, 'speaker': 'SPEAKER_01'}, ...].
            int: num speakers.
        """

        diarization, diarization_lst, unique_speakers, _, use_time = self.diarizer(waveform,
                                                                                   sample_rate=sample_rate,
                                                                                   num_speakers=num_speakers,
                                                                                   min_speakers=min_speakers,
                                                                                   max_speakers=max_speakers,
                                                                                   use_hook=self.debug)

        logging.info(f"task_id: {task_id} |【{step_name}】| audio duration time: {duration_time} | speaker diarization num: {len(diarization_lst)} | speaker count: {len(unique_speakers)} | use time: {use_time}")

        if self.debug:
            self.save_speaker_samples(task_id=task_id,
                                      waveform=waveform,
                                      diarization_lst=diarization_lst,
                                      sample_rate=sample_rate,
                                      save_fragments=True)
            self.save_diarization_info(task_id=task_id, diarization_lst=diarization_lst)

        return diarization, diarization_lst, len(unique_speakers)



    @auto_debug_dir
    def _refine_speaker_diarization(self, task_id, waveform, diarization_lst, sample_rate=16000, max_gap=1.0, min_duration=0.4, step_name="step3"):
        """说话人分离 (二次提炼)

        Args:
            task_id (str): task id.
            waveform (torch.Tensor): 原始音频 Tensor [1, T].
            diarization_lst (List[Dict]): 说话人时间戳列表.
            sample_rate (int, optional): Defaults to 16000.
            max_gap (float, optional): 允许合并的同说话人最大间隙 (秒).
            min_duration (float, optional): 被视为 "尾音/延续/环境噪点" 需要被吸收的最小持续时间 (秒).
            step_name (str, optional): Step 3 is for logging.

        Returns:
            List[Dict]: 说话人时间戳二次处理列表.
        """

        refined_diarization_lst = self.diarizer.refine_diarization(diarization_lst, max_gap, min_duration)

        logging.info(f"task_id: {task_id} |【{step_name}】| refine speaker diarization num: {len(refined_diarization_lst)}")

        if self.debug:
            self.save_speaker_samples(task_id=task_id,
                                      waveform=waveform,
                                      diarization_lst=refined_diarization_lst,
                                      sample_rate=sample_rate,
                                      save_fragments=True)
            self.save_diarization_info(task_id=task_id, diarization_lst=refined_diarization_lst)

        return refined_diarization_lst



    @auto_debug_dir
    def _get_overlap(self, task_id, waveform, diarization, diarization_lst, sample_rate=16000, overlap_threshold=0.4, step_name="step2"):
        """重叠时间提取

        Args:
            task_id (str): task id.
            waveform (torch.Tensor): 原始音频 Tensor [1, T].
            diarization (Annotation): pyannote.audio.pipelines.speaker_diarization.DiarizeOutput.
            diarization_lst (List[Dict]): 说话人时间戳列表.
            sample_rate (int, optional): Defaults to 16000.
            overlap_threshold (float, optional): 最小重叠阈值, Defaults to 0.4.
            step_name (str, optional): Step 2 is for logging.

        Returns:
            List[Dict]: 重叠段列表.
        """

        overlap_lst = self.diarizer.get_overlap(diarization, diarization_lst, overlap_threshold=overlap_threshold)

        logging.info(f"task_id: {task_id} |【{step_name}】| overlap lst num: {len(overlap_lst)}")

        if self.debug:
            self.save_speaker_samples(task_id=task_id,
                                      waveform=waveform,
                                      diarization_lst=overlap_lst,
                                      sample_rate=sample_rate,
                                      is_overlap=True,
                                      save_fragments=True)
            self.save_diarization_info(task_id=task_id, diarization_lst=overlap_lst)

        return overlap_lst



    @auto_debug_dir
    def _map_overlap_idx(self, task_id, waveform, overlap_lst, diarization_lst, sample_rate=16000, step_name="step4"):
        """说话人分离结果处理后的重叠时间自适应映射

        Args:
            task_id (str): task id.
            waveform (torch.Tensor): 原始音频 Tensor [1, T].
            overlap_lst (List[Dict]): 重叠段列表.
            diarization_lst (List[Dict]): 说话人时间戳列表.
            sample_rate (int, optional): Defaults to 16000.
            step_name (str, optional): Step 4 is for logging.

        Returns:
            List[Dict]: 映射后的带有重叠时间段的说话人列表.
        """

        map_overlap_lst = self.diarizer.map_overlap_idx(overlap_lst, diarization_lst)

        logging.info(f"task_id: {task_id} |【{step_name}】| mapping overlap lst num: {len(map_overlap_lst)}")

        if self.debug:
            self.save_speaker_samples(task_id=task_id,
                                      waveform=waveform,
                                      diarization_lst=map_overlap_lst,
                                      sample_rate=sample_rate,
                                      is_overlap=True,
                                      save_full_timestamp=True,
                                      save_fragments=True)
            self.save_diarization_info(task_id=task_id, diarization_lst=map_overlap_lst)

        return map_overlap_lst



    @auto_debug_dir
    def _auto_adjust(self, task_id, waveform, diarization_lst, sample_rate=16000, dbfs_threshold=-30.0, dbfs_low_threshold=-50.0, target_dbfs=-27.0, mos_threshold=2.2, denoise_window=2, dbfs_window=0.5, step_name="step5"):
        """自适应调整: 分贝, 噪声

        Args:
            task_id (str): task id.
            waveform (torch.Tensor): 原始音频 Tensor [1, T].
            diarization_lst (List[Dict]): 说话人时间戳列表.
            sample_rate (int, optional): Defaults to 16000.
            dbfs_threshold (float, optional): 低于此阈值视为声小. Defaults to -30.0.
            dbfs_low_threshold (float, optional): 低于此阈值视为无效声音. Defaults to -50.0.
            target_dbfs (float, optional): 目标音量分贝. Defaults to -27.0.
            mos_threshold (float, optional): 低于此阈值视为含噪声. Defaults to 2.2.
            denoise_window (int, optional): 自适应降噪最小计算窗口(秒), 小于该窗口不计算. Defaults to 2.2.
            dbfs_window (int, optional): 自适应分贝最小计算窗口(秒), 小于该窗口不计算. Defaults to 2.2.
            step_name (str, optional): Step 5 is for logging.

        Returns:
            List[Dict]: 带有自适应调整 chunk 的说话人分离列表. e.g. [{'idx': 0, 'start': 4.6378, 'end': 41.5603, 'speaker': 'SPEAKER_00', 'ori_idx': [0, 1], 'chunk': tensor, 'first_bool': False, 'denoise_bool': False, 'second_bool': False, 'first_dbfs': -22.6017, 'first_adjust_dbfs': -22.6017, 'mos_mean': 2.4178, 'second_dbfs': -22.6017, 'second_adjust_dbfs': -22.6017},]
        """

        start_time = time.time()
        adjust_segments = []
        low_num = 0
        low_second_num = 0
        noise_num = 0

        for i, segment, chunk in self._read_audio_chunks(waveform=waveform, diarization_lst=diarization_lst, sample_rate=sample_rate):

            first_bool = False      # 首次分贝调整是否计算
            denoise_bool = False    # 降噪是否计算
            second_bool = False     # 二次分贝调整是否计算
            mos_mean = None         # 如果不做降噪

            # 首次分贝调整   # TODO: nn todo for asr
            is_low, chunk_adjust, first_dbfs, first_adjust_dbfs = self.__dbfs_adjust(chunk=chunk,
                                                                                     sample_rate=sample_rate,
                                                                                     dbfs_threshold=dbfs_threshold,
                                                                                     dbfs_low_threshold=dbfs_low_threshold,
                                                                                     target_dbfs=target_dbfs)
            if is_low:
                low_num += 1
                first_bool = True

            # 降噪     # TODO: 适合的推理长度
            if get_duration(chunk, sample_rate=sample_rate) >= denoise_window:

                is_noise, chunk_adjust, mos_mean = self.__noise_adjust(chunk=chunk_adjust,
                                                                       sample_rate=sample_rate,
                                                                       mos_threshold=mos_threshold)
                if is_noise:
                    noise_num += 1
                    denoise_bool = True

            # 二次分贝补偿   # TODO: 如果本来就是噪声，降噪后又会被拉高
            is_low, chunk_adjust, second_dbfs, second_adjust_dbfs = self.__dbfs_adjust(chunk=chunk_adjust,
                                                                                       sample_rate=sample_rate,
                                                                                       dbfs_threshold=dbfs_threshold,
                                                                                       dbfs_low_threshold=dbfs_low_threshold,
                                                                                       target_dbfs=target_dbfs)
            if is_low:
                low_second_num += 1
                second_bool = True

            adjust_segments.append({
                "idx": i,
                **segment,
                "chunk": chunk_adjust,
                "first_bool": first_bool,
                "denoise_bool": denoise_bool,
                "second_bool": second_bool,
                "first_dbfs": first_dbfs,
                "first_adjust_dbfs": first_adjust_dbfs,
                "mos_mean": mos_mean,
                "second_dbfs": second_dbfs,
                "second_adjust_dbfs": second_adjust_dbfs,
            })

        logging.info(f"task_id: {task_id} |【{step_name}】| 首次分贝调整个数: {low_num} | 降噪个数: {noise_num} | 二次分贝调整个数: {low_second_num} | use time: {round(time.time() - start_time, 4)}")

        if self.debug:
            self.save_speaker_samples(task_id=task_id,
                                      waveform=waveform,
                                      diarization_lst=adjust_segments,
                                      sample_rate=sample_rate,
                                      is_with_chunk=True)

            txt_path = self.current_debug_dir / Path("info.txt")
            keys = ["idx", "speaker", "first_bool", "denoise_bool", "second_bool", "first_dbfs", "first_adjust_dbfs", "mos_mean", "second_dbfs", "second_adjust_dbfs"]

            with open(txt_path, "w") as f:
                header = "\t".join(keys)
                f.write(header + "\n")

                for segment in adjust_segments:
                    f.write("\t".join(str(segment[k]) for k in keys) + "\n")

            logging.info(f"task_id: {task_id} | debug: {self.debug} | Exported info text to: {self.current_debug_dir}")

        return adjust_segments



    def __dbfs_adjust(self, chunk, sample_rate=16000, dbfs_threshold=-30.0, dbfs_low_threshold=-50.0, target_dbfs=-27.0):
        """提升分贝

        Args:
            chunk (torch.tensor): [1, t]
            sample_rate (int, optional): Defaults to 16000.
            dbfs_threshold (float, optional): 低于该阈值认为声音过小, 需增益.
            dbfs_low_threshold (float, optional): 低于该阈值认为无效声音.
            target_dbfs (float, optional): 目标分贝.

        Returns:
            bool: 若为 True 则认为是低音量 (TODO: 底噪也会随之提升).
            torch.tensor: 调整后的 chunk, [1, t].
            float: 当前片段的 dBFS 值.
            float: 调整后的 dBFS 值.
        """

        chunk_adjust = chunk
        current_dbfs, is_low = self.dbfs_adjuster(audio_source=chunk_adjust, dbfs_threshold=dbfs_threshold, sample_rate=sample_rate)

        final_dbfs = current_dbfs

        if is_low:
            chunk_adjust, final_dbfs = self.dbfs_adjuster.adjust(audio_source=chunk_adjust,
                                                                  current_dbfs=current_dbfs,
                                                                  dbfs_low_threshold=dbfs_low_threshold,
                                                                  target_dbfs=target_dbfs,
                                                                  sample_rate=sample_rate)

        return is_low, chunk_adjust, current_dbfs, final_dbfs



    def __noise_adjust(self, chunk, sample_rate=16000, mos_threshold=2.2):
        """降噪

        Args:
            chunk (torch.tensor): [1, t]
            sample_rate (int, optional): Defaults to 16000.
            mos_threshold (float, optional): 低于此阈值视为含噪声.

        Returns:
            bool: 若为 True 则认为含噪声.
            torch.tensor: 降噪后的 chunk, [1, t].
            float: MOS mean, 若低于 mos_threshold 则需抑制噪声.
        """

        is_noise, mean, _ = self.dnsmosser(chunk, mos_threshold=mos_threshold)

        chunk_adjust = chunk

        if is_noise:

            chunk_adjust, _, _, _ = self.denoiser(chunk_adjust, current_sr=sample_rate)
            chunk_adjust = resample(chunk_adjust, 48000, sample_rate)

        return is_noise, chunk_adjust, mean



    @auto_debug_dir
    def _auto_speaker_check(self, task_id, diarization_lst, overlap_lst, num_speakers):
        """自适应 spk 纠正

        1. 重叠片段不做纠正
        2. 段落太小不做纠正

        如果小于  XX 秒，复制到 XX 秒再进行embedding

        提取出

        Args:
            task_id (str): task id.
            diarization_lst (List[Dict]): 带有自适应调整 chunk 的说话人分离列表. e.g. [{'idx': 0, 'start': 4.6378, 'end': 41.5603, 'speaker': 'SPEAKER_00', 'ori_idx': [0, 1], 'chunk': tensor, ...}, ...]
            overlap_lst (List[Dict]): 重叠段列表. e.g. [{'idx': [17, 18], 'start': 96.4041, 'end': 98.1085, 'ori_idx': [20, 21, 22], 'full_start': 92.7422, 'full_end': 100.2685}, ...]
        """

        check_segments = []

        overlap_idxes = [i for item in overlap_lst for i in item['idx']]


        return check_segments



    @auto_debug_dir
    def _recognize_audio_chunk(self, task_id, waveform, diarization_lst, overlap_lst, sample_rate=16000, pad_start=0., pad_end=0., step_name="last step"):
        """分段语音、标点识别

        Args:
            task_id (str): task id.
            waveform (torch.Tensor): 原始音频 Tensor [1, T].
            diarization_lst (List[Dict]): 说话人时间戳列表.
            overlap_lst (List[Dict]): 重叠段列表.
            sample_rate (int, optional): Defaults to 16000.
            pad_start (float, optional): 前向扩充(秒). Defaults to 0..
            pad_end (float, optional): 后向扩充(秒). Defaults to 0..
            step_name (str, optional): last step.

        Returns:
            str: e.g. "说话人1：xxx\n说话人2：xxx\n说话人3：xxx..."
        """

        total_lines = []
        total_use_time = 0.
        total_duration_time = 0.

        # TODO 提出重叠片段和非重叠片段
        overlap_idxes = [i for item in overlap_lst for i in item['idx']]

        audio_gens = self._read_audio_chunks(waveform=waveform,
                                             diarization_lst=diarization_lst,
                                             sample_rate=sample_rate,
                                             pad_start=pad_start,
                                             pad_end=pad_end)

        for i, segment, chunk in audio_gens:

            overlap_tag = "[overlap] " if i in overlap_idxes else ""
            speaker_label = segment["speaker"]
            chunk_duration = round(segment["end"] - segment["start"], 4)

            try:
                result, duration_time, use_time = self.asr_processer(chunk.to("cpu").float())
                text = result["text"]

            except Exception as e:
                logging.error(f"task_id: {task_id} | idx: {i}, chunk type: {type(chunk)}, chunk shape: {chunk.shape}, chunk dtype: {chunk.dtype}, chunk duration: {chunk_duration} | ASR error: {e}")
                text, duration_time, use_time = settings.ASR_ERROR, 0., 0.

            if self.debug:
                line = f"{speaker_label}：{overlap_tag}{text}"
            else:
                line = f"{speaker_label}：{text}"

            total_lines.append(line)
            total_use_time += use_time
            total_duration_time += duration_time

        total_text = "\n".join(total_lines)

        logging.info(f"task_id: {task_id} |【{step_name}】| ASR total use time: {round(total_use_time, 4)}, audio duration time: {round(total_duration_time, 4)}")

        if self.debug:

            self.save_speaker_samples(task_id=task_id,
                                      waveform=waveform,
                                      diarization_lst=diarization_lst,
                                      sample_rate=sample_rate,
                                      save_fragments=True)

            txt_path = self.current_debug_dir / Path("final_text.txt")

            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(total_text)

            logging.info(f"task_id: {task_id} | debug: {self.debug} | Exported final text to: {self.current_debug_dir}")

        return total_text



    def save_speaker_samples(self, task_id, waveform, diarization_lst, sample_rate=16000, is_overlap=False, is_with_chunk=False, save_full_timestamp=False, save_fragments=True):
        """根据说话人分离结果，提取并保存每个说话人的音频片段及合并后的长音频。

        Args:
            task_id (str): task id.
            waveform (torch.Tensor): 原始音频 Tensor [1, T].
            diarization_lst (List[Dict]): 说话人时间戳列表.
            sample_rate (int, optional): sample rate.
            is_overlap (bool, optional): 针对重叠段的保存.
            is_with_chunk (bool, optional): 针对自适应调整的保存.
            save_full_timestamp (bool, optional): 针对重叠段的保存时, 是否以 full_time 时间戳保存.
            save_fragments (bool, optional): 是否保存每一个小的切片文件. Defaults to True.
        """

        speaker_chunks = {}

        if is_overlap:
            for i, segment, chunk in self._read_audio_chunks(waveform=waveform, diarization_lst=diarization_lst, sample_rate=sample_rate, read_full_timestamp=save_full_timestamp):
                fragment_path = self.current_debug_dir / Path(f"{i}_{'-'.join(map(str, segment['idx']))}.wav")
                torchaudio.save(str(fragment_path), chunk, sample_rate, encoding="PCM_S", bits_per_sample=16)

        elif is_with_chunk:
            for segment in diarization_lst:
                fragment_path = self.current_debug_dir / Path(f"{segment['idx']}_{segment['speaker']}.wav")
                torchaudio.save(str(fragment_path), segment['chunk'], sample_rate, encoding="PCM_S", bits_per_sample=16)

        else:
            for i, segment, chunk in self._read_audio_chunks(waveform=waveform, diarization_lst=diarization_lst, sample_rate=sample_rate):
                cur_speaker = segment["speaker"]

                if cur_speaker not in speaker_chunks:
                    speaker_chunks[cur_speaker] = []

                speaker_chunks[cur_speaker].append(chunk)

                if save_fragments:
                    fragment_path = self.current_debug_dir / Path(f"{i}_{cur_speaker}.wav")
                    torchaudio.save(str(fragment_path), chunk, sample_rate, encoding="PCM_S", bits_per_sample=16)

            for speaker, chunks in speaker_chunks.items():

                # 时间维度拼接
                merged_audio = torch.cat(chunks, dim=-1)

                merged_path = self.current_debug_dir / Path(f"speaker_{speaker}_merged.wav")
                torchaudio.save(str(merged_path), merged_audio, sample_rate, encoding="PCM_S", bits_per_sample=16)

        logging.info(f"task_id: {task_id} | debug: {self.debug} | Exported speaker audios to: {self.current_debug_dir}")



    def save_diarization_info(self, task_id, diarization_lst):
        """将离散信息保存至任务对应的文件夹.

        Args:
            task_id (str): task id.
            diarization_lst (List[Dict]): 说话人分离列表、重叠段列表.
        """

        txt_path = self.current_debug_dir / Path("info.txt")
        keys = diarization_lst[0].keys()

        with open(txt_path, "w", encoding="utf-8") as f:

            for idx, diarization in enumerate(diarization_lst):

                lines = []
                lines.append(f"[i: {idx}] ---->")

                for key in keys:
                    lines.append(f"{key}: {diarization[key]}")

                line = ", ".join(lines) + "\n"
                line = line.replace(">,", ">  ")
                f.write(line)

        logging.info(f"task_id: {task_id} | debug: {self.debug} | Exported info txt to: {self.current_debug_dir}")



    def clear(self,):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()




if __name__ == '__main__':

    task_id = "000-XXX-OOO-XXX"

    # audio_path = "assets/draft_wgs_cl_jxy.wav"
    audio_path = "data/smart_voice_1_16k/20260202152944_16k.wav"
    # audio_path = "data/smart_voice_1_16k/20260202154950_16k.wav"
    # audio_path = "data/smart_voice_1_16k/20260202162719_16k.wav"
    # audio_path = "data/a395ac97_019cfa50-fcfd-7ee5-abb5-5959c475d895.mp3"
    # audio_path = "data/b1dc231e_70c6d5ee-8aa9-41d8-ba68-b299ef366e95.mp3"

    pipeline = SmartTranscribePipeline(DEVICE, debug=True)
    pipeline(task_id, audio_path, settings.SAMPLE_RATE)


