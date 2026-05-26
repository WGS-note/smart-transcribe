import time
import traceback
import os
import warnings
import copy
from pathlib import Path
from contextlib import nullcontext
from collections import defaultdict

from src.ultis import clear_environment
clear_environment()

import numpy as np
import torch
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook

from src.config import settings
from src.ultis import load_audio



class SpeakerDiarizer:


    def __init__(self, config_path, device="cuda:0"):
        """SpeakerDiarizer

        Args:
            config_path (str): Speaker Diarizer config path.
            device (str, optional): Defaults to "cuda:0".
        """

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.pipeline = Pipeline.from_pretrained(config_path)
        self.pipeline.to(self.device)
        print(f"[INFO] SpeakerDiarizer loaded successfully on {config_path}, use: {self.device}")



    @torch.no_grad()
    def __call__(self, audio_source, sample_rate=16000, num_speakers=None, min_speakers=None, max_speakers=None, use_hook=False):
        """说话人分离

        - segmentation.
        - speaker_counting.
        - embeddings.
        - discrete_diarization.

        Args:
            audio_source (str | Path | bytes | np.ndarray | torch.tensor): 支持路径、字节流、Numpy、Tensor.
            sample_rate (int): Defaults to 16000.
            num_speakers (int, optional): num speakers.
            min_speakers (int, optional): min speakers.
            max_speakers (int, optional): max speakers.
            use_hook (bool, optional): 可视化进度条推理.

        Returns:
            Annotation: pyannote.audio.pipelines.speaker_diarization.DiarizeOutput
            List[Dict]: e.g. [{'start': 5.9035, 'end': 18.1547, 'speaker': 'SPEAKER_01'}, ...]
            Set[str]: unique_speakers, e.g. {"SPEAKER_01", "SPEAKER_02", "SPEAKER_03"}
            float: duration_time
            float: use_time
        """

        start_time = time.time()
        diarization_lst = []
        unique_speakers = set()
        waveform, sr, total_frames, duration_time = load_audio(audio_source, target_sr=sample_rate)

        audio_in_memory = {"waveform": waveform, "sample_rate": sr}

        params = {
            "num_speakers": num_speakers,
            "min_speakers": min_speakers,
            "max_speakers": max_speakers,
        }

        run_params = {k: v for k, v in params.items() if v is not None}

        # 优雅处理 Hook
        hook_context = ProgressHook() if use_hook else nullcontext()

        with hook_context as hook:
            if use_hook:
                run_params["hook"] = hook

            diarization = self.pipeline(audio_in_memory, **run_params)

        for turn, speaker in diarization.speaker_diarization:
        # for turn, speaker in diarization.exclusive_speaker_diarization:

            diarization_lst.append({
                "start": round(turn.start, 4),
                "end": round(turn.end, 4),
                "speaker": speaker
            })

            unique_speakers.add(speaker)

        # 稳妥起见排序
        diarization_lst = sorted(diarization_lst, key=lambda x: x['start'])

        use_time = round(time.time() - start_time, 4)

        return diarization, diarization_lst, unique_speakers, duration_time, use_time



    def refine_diarization(self, diarization_lst, max_gap=0.2, min_duration=0.5):
        """说话人二次提炼 (以消除 diarization 原始输出中的冗余)

        提炼规则:
            - 当前后两个相邻片段为同一说话人，且间隙 < max_gap 时合并.
            - 当某段时长 < min_duration 时, 被合并到其前一邻段, 因为它极可能为前段的尾音/延续/环境噪点.

        Args:
            diarization_lst (List[Dict]): 首次说话人分离列表.
            max_gap (float): 允许合并的同说话人最大间隙 (秒).
            min_duration (float): 被视为 "尾音/延续/环境噪点" 需要被吸收的最小持续时间 (秒).

        Returns:
            List[Dict]: e.g. [{'start': 5.9035, 'end': 18.1547, 'speaker': 'SPEAKER_01', 'ori_idx': [10, 11, ...]}, ...]
        """

        refined_diarization_lst = []

        for i, ori_seg in enumerate(diarization_lst):

            # 避免引用
            seg = ori_seg.copy()

            # 便于二次调整分离结果时的重叠索引映射
            seg["ori_idx"] = [i]

            if not refined_diarization_lst:
                refined_diarization_lst.append(seg)
                continue

            prev = refined_diarization_lst[-1]
            duration = seg['end'] - seg['start']
            gap = seg['start'] - prev['end']

            # 说话人相同，且间隔很短 -> 直接合并
            is_same_speaker_nearby = (seg['speaker'] == prev['speaker'] and gap <= max_gap)
            # 当前段太短 -> 吸附进前一段 (因为只有重叠、噪声的时候才会出现这种情况, 且重叠的时候 speaker 并不一定准, 所以直接吞掉, 后续通过自适应 speaker 纠正)
            is_too_short = (duration < min_duration)

            # if is_same_speaker_nearby:
            if is_same_speaker_nearby or is_too_short:
                prev['end'] = max(prev['end'], seg['end'])
                prev['ori_idx'].append(i)

            # 正常情况
            else:
                refined_diarization_lst.append(seg)

        return refined_diarization_lst



    def merge_diarization(self, diarization_lst):
        """说话人三次合并 (以准确的语音识别)

        合并规则:
        - 当前片段的说话人与上一片段相同则合并, e.g. A、B、B、A、C -> A、B、A、C

        额外说明:
        - 因实际录音不同于正常交流, 固不在此使用 vad 进行分段, vad 仅用于离散说话人.
        - 不复用 `refine_diarization`,

        Args:
            diarization_lst (List[Dict]): 说话人分离二次提炼列表(非首次).
        """
        pass



    def get_overlap(self, diarization, diarization_lst, overlap_threshold=0.4):
        """提取说话人重叠的时间段

        Args:
            diarization (Annotation): pyannote.audio.pipelines.speaker_diarization.DiarizeOutput.
            diarization_lst (List[Dict]): 说话人分离列表.
            overlap_threshold (float): 最小重叠阈值.

        Returns:
            List[Dict]: 重叠段列表, e.g. [{'idx': [3, 4,...], 'start': 5.9035, 'end': 18.1547}, ...]
                - idx: 说话人分离列表中对应的重叠段索引.
                - start: 重叠段的起始时间.
                - end: 重叠段的截止时间.
        """

        overlap_timeline = diarization.speaker_diarization.get_overlap()
        # overlap_timeline = diarization.exclusive_speaker_diarization.get_overlap()

        overlap_lst = []

        for ov_seg in overlap_timeline:
            ov_s, ov_e = ov_seg.start, ov_seg.end

            if (ov_e - ov_s) < overlap_threshold:
                continue

            matched_indices = []

            for idx, orig_seg in enumerate(diarization_lst):

                # 计算交集时长
                inter_s = max(ov_s, orig_seg['start'])
                inter_e = min(ov_e, orig_seg['end'])

                # 考虑到浮点数精度，使用微小偏移量
                if inter_e - inter_s > 0.01:
                    matched_indices.append(idx)

            if len(matched_indices) >= 2:
                overlap_lst.append({
                    "idx": matched_indices,
                    "start": round(ov_s, 4),
                    "end": round(ov_e, 4)
                })

        return overlap_lst



    def map_overlap_idx(self, overlap_lst, diarization_lst):
        """说话人分离结果经过处理后, 重新映射重叠段索引 (规避引用)

        - 说话人分离后, 二次提炼映射.
        - 说话人分离后, 三次合并映射.

        Args:
            overlap_lst (List[Dict]): 带有重叠时间段的说话人列表. e.g. [{'idx': [20, 21, 22,...], 'start': 96.4041, 'end': 98.1085, ...}, ...]
            diarization_lst (List[Dict]): 说话人分离列表 (非首次). e.g. [{'start': 92.7422, 'end': 97.9228, 'speaker': 'SPEAKER_00', 'ori_idx': [20]},
                                                                      {'start': 96.4041, 'end': 100.2685, 'speaker': 'SPEAKER_02', 'ori_idx': [21, 22]}, ...]

        Returns:
            List[Dict]: 映射后的带有重叠时间段的说话人列表. e.g. [{'idx': [17, 18], 'start': 96.4041, 'end': 98.1085, 'ori_idx': [20, 21, 22], 'full_start': 92.7422, 'full_end': 100.2685}, ...]
                - idx: 分离结果处理后新的重叠索引.
                - start: 重叠起始时间戳.
                - end: 重叠截止时间戳.
                - ori_idx: 上次分离结果的重叠索引.
                - full_start: 上次分离结果处理后的起始时间戳.
                - full_end: 上次分离结果处理后的截止时间戳.
        """

        if not diarization_lst[0].get("ori_idx", []):
            raise ValueError(f"【SpeakerDiarizer】map_overlap_idx: 针对非首次的说话人分离列表的重叠段映射, 要求必须有 ori_idx 字段.")

        # 反向查找:
        # {原始索引: 处理后的新索引}, e.g. {20: 17, 21: 18, 22: 18, ...}
        # {原始索引: 处理后的新时间戳}, e.g. {20: [92.7422, 97.9228], 21: [96.4041, 100.2685], 22: [96.4041, 100.2685], ...}
        ori_to_new_idx_map = {}
        ori_to_new_time_map = defaultdict(list)

        for new_idx, seg in enumerate(diarization_lst):
            for ori_idx in seg["ori_idx"]:

                ori_to_new_idx_map[ori_idx] = new_idx

                ori_to_new_time_map[ori_idx].append(seg["start"])
                ori_to_new_time_map[ori_idx].append(seg["end"])

        map_overlap_lst = []

        for overlap in overlap_lst:

            ori_idxes = overlap["idx"]

            # e.g. ori_idxes: [20, 21, 22], new_idxes_set: {17, 18}, new_timestamp_set: {96.4041, 97.9228, 92.7422, 100.2685}
            new_idxes_set = set()
            new_timestamp_set = set()

            for ori_idx in ori_idxes:
                if ori_idx in ori_to_new_idx_map:
                    new_idxes_set.add(ori_to_new_idx_map[ori_idx])

                    for full_time in ori_to_new_time_map[ori_idx]:
                        new_timestamp_set.add(full_time)

            # print(f"[INFO] ori_idxes: {ori_idxes}, new_idxes_set: {new_idxes_set}, new_timestamp_set: {new_timestamp_set}")

            map_overlap_lst.append({
                "idx": sorted(list(new_idxes_set)),
                "start": overlap["start"],
                "end": overlap["end"],
                "ori_idx": ori_idxes,
                "full_start": min(list(new_timestamp_set)),
                "full_end": max(list(new_timestamp_set)),
            })

        return map_overlap_lst



    def merge_overlap_idx(self, map_overlap_lst):
        """重叠结果映射后, 合并连续段落 (规避引用)

        e.g.:

        idx: [24, 25], start: 179.7497, end: 180.2222, ori_idx: [78, 79], full_start: 178.3153, full_end: 185.9091
        idx: [26, 27], start: 186.3478, end: 187.276, ori_idx: [80, 81], full_start: 186.2466, full_end: 189.436

        ↓

        idx: [24, 25, 26, 27], start: 179.7497, end: 187.276, ori_idx: [78, 79, 80, 81], full_start: 178.3153, full_end: 189.436

        Args:
            map_overlap_lst (List[Dict]): 映射后的带有重叠时间段的说话人列表.

        Returns:
            List[Dict]: 合并后的重叠时间段列表. e.g. [{'idx': [24, 25, 26, 27], 'start': 179.7497, 'end': 187.276, 'ori_idx': [78, 79, 80, 81], 'full_start': 178.3153, 'full_end': 189.436}, ...]
        """

        # 深拷贝防止修改原数据
        merge_overlap_lst = [copy.deepcopy(map_overlap_lst[0])]

        for current in map_overlap_lst[1:]:
            last = merge_overlap_lst[-1]

            # 获取前一段的最后索引和当前段的起始索引
            last_idx_end = last['idx'][-1]
            current_idx_start = current['idx'][0]

            # 连续情况: 当前段的起点≤前一段的终点+1
            if current_idx_start <= last_idx_end + 1:

                # 合并及去重 idx 与 ori_idx
                last['idx'] = sorted(list(set(last['idx'] + current['idx'])))
                if 'ori_idx' in last and 'ori_idx' in current:
                    last['ori_idx'] = sorted(list(set(last['ori_idx'] + current['ori_idx'])))

                # 更新 start 和 end
                last['start'] = min(last['start'], current['start'])
                last['end'] = max(last['end'], current['end'])

                # 更新 full_start 和 full_end
                last['full_start'] = min(last['full_start'], current['full_start'])
                last['full_end'] = max(last['full_end'], current['full_end'])

            else:
                # 不连续, 直接压入新结果列表
                merge_overlap_lst.append(copy.deepcopy(current))

        return merge_overlap_lst





if __name__ == "__main__":

    # audio_path = "assets/draft_wgs_cl_jxy.wav"
    # audio_path = "data/tmp_audio.wav"
    audio_path = "data/smart_voice_1_16k/20260202152944_16k.wav"

    print(f"[INFO] model config: {settings.SPEAKER_DIARIZATION_PATH}")
    print(f"[INFO] cuda available: {torch.cuda.is_available()}")

    diarizer = SpeakerDiarizer(settings.SPEAKER_DIARIZATION_PATH)
    diarization, diarization_lst, unique_speakers, duration_time, use_time = diarizer(audio_path, sample_rate=settings.SAMPLE_RATE, use_hook=True)

    # # print(diarization)
    # # print(diarization.speaker_diarization)
    # print(diarization.speaker_embeddings, type(diarization.speaker_embeddings), diarization.speaker_embeddings.shape)
    # np.save("output/speaker_embeddings.npy", diarization.speaker_embeddings)
    # 1/0

    print(f"[INFO] audio duration time: {duration_time}, speaker diarization num: {len(diarization_lst)}, speaker count: {len(unique_speakers)}, use time: {use_time}")


    print("\n ========== diarization_lst ========== \n")
    for i, tmp_dict in enumerate(diarization_lst):
        print(f"ids: {i}, start: {tmp_dict['start']}s, stop: {tmp_dict['end']}s, speaker: {tmp_dict['speaker']}")


    print("\n ========== get_overlap ========== \n")
    overlap_lst = diarizer.get_overlap(diarization, diarization_lst, overlap_threshold=settings.OVERLAP_THRESHOLD)
    for overlap in overlap_lst:
        print(f"重叠片段 idx {overlap['idx']}: {overlap['start']} ~ {overlap['end']}, duration: {round(overlap['end'] - overlap['start'], 4)}")


    print("\n ========== refined_diarization_lst ========== \n")
    refined_diarization_lst = diarizer.refine_diarization(diarization_lst, max_gap=settings.DIARIZATION_MAX_GAP, min_duration=settings.DIARIZATION_MIN_DURATION)
    for i, tmp_dict in enumerate(refined_diarization_lst):
        print(f"ids: {i}, start: {tmp_dict['start']}s, stop: {tmp_dict['end']}s, speaker: {tmp_dict['speaker']}, ori_idx: {tmp_dict['ori_idx']}")


    print("\n ========== map_overlap_idx ========== \n")
    map_overlap_lst = diarizer.map_overlap_idx(overlap_lst, refined_diarization_lst)
    for i, tmp_dict in enumerate(map_overlap_lst):
        print(f"重叠片段 idx {tmp_dict['idx']}: start: {tmp_dict['start']}, end: {tmp_dict['end']}, ori_idx: {tmp_dict['ori_idx']}, full_start: {tmp_dict['full_start']}, full_end: {tmp_dict['full_end']}")


    # print("\n ========== merge_overlap_idx ========== \n")
    # merge_overlap_lst = diarizer.merge_overlap_idx(map_overlap_lst)
    # for i, tmp_dict in enumerate(merge_overlap_lst):
    #     print(f"重叠片段 idx {tmp_dict['idx']}: start: {tmp_dict['start']}, end: {tmp_dict['end']}, ori_idx: {tmp_dict['ori_idx']}, full_start: {tmp_dict['full_start']}, full_end: {tmp_dict['full_end']}")

