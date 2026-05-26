import os
import time
import math

from src.ultis import clear_environment
clear_environment()

import torch
import torchaudio.compliance.kaldi as kaldi
import torch.nn.functional as F
from wenet.utils.file_utils import read_symbol_table
from wenet.transformer.search import attention_rescoring, ctc_prefix_beam_search
from wenet.utils.context_graph import ContextGraph
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

from src.config import settings
from src.ultis import load_audio


class ASRModel:


    def __init__(self, asr_model_dir, punc_model_dir=None, beam=5, context_path=None, context_score=6.0, sample_rate=16000, device="cpu"):
        """ASRModel, based on wenet

        Args:
            asr_model_dir (str): wenet runtime path.
            punc_model_dir (str): punctuation model path.
            beam (int, optional): beam search 解码搜索宽度. Defaults to 5.
            context_path (str, optional): 热词路径.
            context_score (float, optional): 热词权重.
            sample_rate (int, optional): sample rate.
            device (str, optional): Defaults to "cpu".
        """

        model_path = os.path.join(asr_model_dir, 'final.zip')
        units_path = os.path.join(asr_model_dir, 'units.txt')
        self.model = torch.jit.load(model_path)

        self.sample_rate = sample_rate
        self.device = torch.device(device if torch.cuda.is_available() and "cuda:" in device else "cpu")

        self.model.eval()
        self.model = self.model.to(self.device)
        self.symbol_table = read_symbol_table(units_path)
        self.char_dict = {v: k for k, v in self.symbol_table.items()}

        self.punc_model_dir = punc_model_dir
        if punc_model_dir:
            self.punc_pipline = pipeline(task=Tasks.punctuation, model=punc_model_dir, device=str(self.device), model_revision="v2.0.4", disable_update=True)

        # TODO 短句不准调大试试
        self.beam = beam

        if context_path is not None:
            self.context_graph = ContextGraph(context_path, self.symbol_table, context_score=context_score)
        else:
            self.context_graph = None

        print(f"[INFO] ASRModel loaded successfully on {asr_model_dir}, use: {self.device}")
        if punc_model_dir:
            print(f"[INFO] ASRModel PUNC loaded successfully on {punc_model_dir}, use: {self.device}")



    def __call__(self, audio_source, add_punc=True, debug=False):
        """ASR and punc

        Args:
            audio_source (str | Path | bytes | np.ndarray | torch.tensor): 支持路径、字节流、Numpy、Tensor.
            add_punc (bool): 是否添加标点.
            debug (bool): 是否输出一些打印.

        Returns:
            Dict: e.g. {"text": "XXXX，XXXX。", "confidence": 0.4}
            float: duration_time
            float: use_time
        """
        start_time = time.time()

        # torchaudio.load(audio_file, normalize=False)
        waveform, sr, total_frames, duration_time = load_audio(audio_source, self.sample_rate)

        result = self.get_text(waveform=waveform, sr=sr, duration_time=duration_time, max_duration=180, chunk_win=120)

        if debug:
            print(f"[DEBUG] asr result: {result=}")

        if result["text"] and add_punc:
            if not self.punc_model_dir:
                raise ValueError(f"【ASRModel】标点模型未指定.")

            punc_text = self.punc_pipline(input=result["text"])[0]["text"]    # TODO: 屏蔽日志
            result["text"] = punc_text

        use_time = round(time.time() - start_time, 4)

        return result, duration_time, use_time



    def get_text(self, waveform, sr, duration_time, min_duration=60, max_duration=180, chunk_win=120, pad_win=1):
        """get asr text, 简单粗暴不考虑滑窗

        Args:
            waveform (torch.Tensor): [1, t].
            sr (int): sample rate.
            duration_time (float): waveform 持续时长 (秒).
            min_duration (int, optional): 最小识别时长 (秒). Defaults to 60.
            max_duration (int, optional): 最大识别时长 (秒). Defaults to 180.
            chunk_win (int, optional): 如果超过最大识别时长, 滑窗识别窗口 (秒). Defaults to 180.
            pad_win (int, optional): 滑窗识别时, 前向 padding 窗口 (秒). Defaults to 1.

        Returns:
            str: asr text.
            float: confidence.
        """

        if duration_time <= max_duration:
            feats = self.compute_feats(waveform, sr)
            result = self.decode(feats)
            return result


        win_num = math.ceil(duration_time / chunk_win)
        total_samples = waveform.size(1)
        chunk_samples = sr * chunk_win
        texts_list = []
        confidences_list = []

        for k in range(win_num):

            if k < win_num - 1:
                # 前面的分块，按标准窗口正常正向切片
                start_idx = k * chunk_samples
                end_idx = start_idx + chunk_samples
            else:
                # 最后一份：直接从音频绝对末尾，向前倒推一个完整的 chunk_samples 大小
                end_idx = total_samples
                start_idx = max(0, end_idx - chunk_samples)

            chunk_waveform = waveform[:, start_idx:end_idx]

            feats = self.compute_feats(chunk_waveform, sr)
            result_chunk = self.decode(feats)

            if result_chunk:
                texts_list.append(result_chunk.get("text", ""))
                confidences_list.append(result_chunk.get("confidence", 0.0))

        return {
            "text": "".join(texts_list),
            "confidence": sum(confidences_list) / len(confidences_list)
        }



    def compute_feats(self, waveform, sample_rate):
        """提取 Fbank, 标准 Kaldi 计算.

        Args:
            waveform (torch.Tensor): 需反向归一化.

        Returns:
            torch.Tensor: Fbank, (1, frames, num_mel_bins), Default num_mel_bins=80.
        """

        # 统一 load_audio 后, 反向归一化以计算能量
        waveform = waveform * 32768.0
        sample_rate = sample_rate

        waveform = waveform.to(self.device)

        feats = kaldi.fbank(waveform,
                            num_mel_bins=80,
                            frame_length=25,
                            frame_shift=10,
                            energy_floor=0.0,
                            sample_frequency=self.sample_rate)

        feats = feats.unsqueeze(0)

        return feats



    @torch.no_grad()
    def decode(self, feats):
        """decode

        Args:
            feats (torch.Tensor): Fbank

        Returns:
            Dict: e.g. {"text": "", "confidence": 0.4}
        """

        # encoder_out, _, _ = self.model.forward_encoder_chunk(feats, 0, -1)

        feats = feats.to(self.device)
        offset = torch.tensor(0, device=self.device)
        required_cache_size = torch.tensor(-1, device=self.device)
        encoder_out, _, _ = self.model.forward_encoder_chunk(feats, offset, required_cache_size)

        encoder_lens = torch.tensor([encoder_out.size(1)],
                                    dtype=torch.long,
                                    device=encoder_out.device)

        ctc_probs = self.model.ctc_activation(encoder_out)

        ctc_prefix_results = ctc_prefix_beam_search(
            ctc_probs,
            encoder_lens,
            self.beam,
            context_graph=self.context_graph)

        rescoring_results = attention_rescoring(self.model,
                                                ctc_prefix_results=ctc_prefix_results,
                                                encoder_outs=encoder_out,
                                                encoder_lens=encoder_lens,
                                                ctc_weight=0.3,
                                                reverse_weight=0.5)
        res = rescoring_results[0]
        result = {}
        result['text'] = ''.join([self.char_dict[x] for x in res.tokens])
        result['confidence'] = res.confidence

        return result



if __name__ == '__main__':

    # audio_file = "assets/wangguisen.wav"
    # audio_file = "data/debug_data/speaker_diarization/1_SPEAKER_00.wav"
    # audio_file = "data/debug_data/refine_speaker_diarization/55_SPEAKER_02.wav"
    # audio_file = "data/debug_data/refine_speaker_diarization/56_SPEAKER_02.wav"
    # audio_file = "data/debug_data/recognize_audio_chunk/40_SPEAKER_01.wav"
    # audio_file = "/home/wangguisen/projects/smart-transcribe/output/7_SPEAKER_02_.wav"
    # audio_file = "/home/wangguisen/projects/smart-transcribe/output/denoise.wav"
    # audio_file = "/home/wangguisen/projects/smart-transcribe/output/denoise_db.wav"
    # audio_file = "/home/wangguisen/projects/smart-transcribe/output/output_db.wav"
    # audio_file = "/home/wangguisen/projects/smart-transcribe/output/31_SPEAKER_02.wav"
    # audio_file = "output/adjust.wav"
    # audio_file = "/home/wangguisen/projects/smart-transcribe/data/debug_data/recognize_audio_chunk/1_SPEAKER_01.wav"
    # audio_file = "data/debug_data/refine_speaker_diarization/3_SPEAKER_02.wav"
    # audio_file = "data/debug_data/auto_adjust/3_SPEAKER_02.wav"
    # audio_file = "data/debug_data/recognize_audio_chunk/77_SPEAKER_02.wav"
    # audio_file = "data/debug_data/refine_speaker_diarization/11_SPEAKER_02.wav"
    # audio_file = "data/debug_data/recognize_audio_chunk/11_SPEAKER_02.wav"
    # audio_file = "data/debug_data/recognize_audio_chunk/0_SPEAKER_00.wav"
    audio_file = "data/debug_data/recognize_audio_chunk/28_SPEAKER_01.wav"

    waveform, sr, total_frames, duration_time = load_audio(audio_file)

    asr_processer = ASRModel(asr_model_dir=settings.ASR_MODEL_PATH,
                             punc_model_dir=settings.PUNC_MODEL_PATH,
                             context_path=settings.ASR_CONTEXT_PATH,
                             context_score=settings.ASR_CONTEXT_SCORE,
                            #  context_path="data/context.txt",
                            #  context_score=1.4,
                             sample_rate=settings.SAMPLE_RATE
                    )

    result, duration_time, use_time = asr_processer(waveform.to("cpu"), debug=True)
    # result, duration_time, use_time = asr_processer(waveform.to("cpu"), add_punc=False)
    print(f"[INFO] ASR 识别文本: {result['text']}, 音频时长: {duration_time}, 耗时: {use_time}")

