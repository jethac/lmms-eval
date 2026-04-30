import re
import warnings
from inspect import signature
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

try:
    from moviepy import VideoFileClip
except ImportError:  # pragma: no cover - optional dependency
    try:
        from moviepy.video.io.VideoFileClip import VideoFileClip
    except ImportError:  # pragma: no cover - optional dependency
        VideoFileClip = None

try:
    from transformers import Gemma4ForConditionalGeneration
except ImportError:  # pragma: no cover - depends on installed transformers version
    Gemma4ForConditionalGeneration = None

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.audio_processing import downsample_audio, split_audio
from lmms_eval.models.model_utils.load_video import read_video

warnings.simplefilter("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore")

DEFAULT_MIN_PIXELS = 256 * 28 * 28
DEFAULT_MAX_PIXELS = 1605632
DEFAULT_AUDIO_SAMPLE_RATE = 16000
DEFAULT_AUDIO_CHUNK_SAMPLES = 30 * DEFAULT_AUDIO_SAMPLE_RATE
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv")


@register_model("gemma4")
class Gemma4(lmms):
    """
    Gemma 4 model wrapper.

    Example:
        python -m lmms_eval --model gemma4 --model_args pretrained=google/gemma-4-E2B-it --tasks mme
    """

    def __init__(
        self,
        pretrained: str = "google/gemma-4-E2B-it",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        trust_remote_code: Optional[bool] = True,
        use_cache: bool = True,
        attn_implementation: Optional[str] = None,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        max_num_frames: int = 32,
        video_fps: Optional[float] = 1.0,
        include_video_audio: bool = True,
        system_prompt: Optional[str] = "You are a helpful assistant.",
        enable_thinking: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self._max_length = int(kwargs.pop("max_length", 2048))
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device)
            self.device_map = device_map if device_map else device

        model_kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": self.device_map,
            "trust_remote_code": trust_remote_code,
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        self._model = self._load_model(pretrained, **model_kwargs).eval()
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=trust_remote_code)
        self.processor = AutoProcessor.from_pretrained(pretrained, max_pixels=max_pixels, min_pixels=min_pixels)

        self._config = self._model.config
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        self.system_prompt = system_prompt
        self.enable_thinking = enable_thinking if isinstance(enable_thinking, bool) else str(enable_thinking).lower() == "true"
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.max_num_frames = int(max_num_frames)
        self.video_fps = None if video_fps is None else float(video_fps)
        self.include_video_audio = include_video_audio if isinstance(include_video_audio, bool) else str(include_video_audio).lower() == "true"

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = accelerator.num_processes
        else:
            if self.device_map != "auto":
                self.model.to(self._device)
            self._rank = 0
            self._world_size = 1
        self.model.eval()

    def _load_model(self, pretrained: str, **model_kwargs):
        if Gemma4ForConditionalGeneration is not None:
            return Gemma4ForConditionalGeneration.from_pretrained(pretrained, **model_kwargs)
        try:
            return AutoModelForImageTextToText.from_pretrained(pretrained, **model_kwargs)
        except Exception as exc:
            raise ImportError("Gemma 4 requires a transformers version with Gemma 4 support.") from exc

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Not implemented for Gemma4.")

    @staticmethod
    def flatten(input_list: List[List]) -> List:
        flattened = []
        for item in input_list:
            if isinstance(item, (list, tuple)):
                flattened.extend(item)
            else:
                flattened.append(item)
        return flattened

    @staticmethod
    def _normalize_image(image: Image.Image) -> Image.Image:
        if image.mode != "RGB":
            return image.convert("RGB")
        return image

    def _audio_sample_rate(self) -> int:
        feature_extractor = getattr(self.processor, "feature_extractor", None)
        return int(getattr(feature_extractor, "sampling_rate", DEFAULT_AUDIO_SAMPLE_RATE))

    def _audio_chunk_samples(self) -> int:
        feature_extractor = getattr(self.processor, "feature_extractor", None)
        return int(getattr(feature_extractor, "n_samples", DEFAULT_AUDIO_CHUNK_SAMPLES))

    def _decode_audio(self, audio_obj) -> dict:
        if isinstance(audio_obj, dict) and "array" in audio_obj and "sampling_rate" in audio_obj:
            return audio_obj
        if hasattr(audio_obj, "get_all_samples"):
            decoded = audio_obj.get_all_samples()
            return {"array": self._extract_audio_array(decoded), "sampling_rate": self._extract_sampling_rate(decoded, audio_obj)}
        if hasattr(audio_obj, "array") and hasattr(audio_obj, "sampling_rate"):
            return {"array": audio_obj.array, "sampling_rate": audio_obj.sampling_rate}
        raise ValueError(f"Unknown audio type: {type(audio_obj)}")

    @staticmethod
    def _extract_audio_array(decoded_audio):
        if hasattr(decoded_audio, "samples"):
            audio_array = decoded_audio.samples
        elif hasattr(decoded_audio, "array"):
            audio_array = decoded_audio.array
        elif hasattr(decoded_audio, "data"):
            audio_array = decoded_audio.data
        else:
            audio_array = decoded_audio

        if hasattr(audio_array, "detach"):
            return audio_array.detach().cpu().numpy()
        if hasattr(audio_array, "cpu") and hasattr(audio_array, "numpy"):
            return audio_array.cpu().numpy()
        return audio_array

    @staticmethod
    def _extract_sampling_rate(decoded_audio, audio_obj) -> int:
        if hasattr(decoded_audio, "sample_rate"):
            return int(decoded_audio.sample_rate)
        if hasattr(decoded_audio, "sampling_rate"):
            return int(decoded_audio.sampling_rate)
        if hasattr(audio_obj, "metadata") and audio_obj.metadata:
            metadata = audio_obj.metadata
            if hasattr(metadata, "sample_rate"):
                return int(metadata.sample_rate)
            if isinstance(metadata, dict) and "sample_rate" in metadata:
                return int(metadata["sample_rate"])
        if hasattr(audio_obj, "_desired_sample_rate") and audio_obj._desired_sample_rate:
            return int(audio_obj._desired_sample_rate)
        return DEFAULT_AUDIO_SAMPLE_RATE

    @staticmethod
    def _normalize_audio_array(audio_array) -> np.ndarray:
        audio = np.asarray(audio_array)
        if audio.ndim == 2:
            axis = 0 if audio.shape[0] <= audio.shape[1] else 1
            audio = np.mean(audio, axis=axis)
        elif audio.ndim > 2:
            audio = audio.mean(axis=tuple(range(audio.ndim - 1)))
        return audio.astype(np.float32)

    def _prepare_audio_chunks(self, audio_obj) -> list[np.ndarray]:
        audio_dict = self._decode_audio(audio_obj)
        audio = self._normalize_audio_array(audio_dict["array"])
        source_rate = int(audio_dict.get("sampling_rate") or DEFAULT_AUDIO_SAMPLE_RATE)
        target_rate = self._audio_sample_rate()
        if source_rate != target_rate:
            audio = downsample_audio(audio, source_rate, target_rate).astype(np.float32)
        return split_audio(audio, self._audio_chunk_samples())

    @staticmethod
    def _is_audio(value) -> bool:
        return (isinstance(value, dict) and "array" in value and "sampling_rate" in value) or type(value).__name__ == "AudioDecoder"

    @staticmethod
    def _is_audio_path(value) -> bool:
        return isinstance(value, str) and value.lower().endswith(AUDIO_EXTENSIONS)

    @staticmethod
    def _is_image_path(value) -> bool:
        return isinstance(value, str) and value.lower().endswith(IMAGE_EXTENSIONS)

    @staticmethod
    def _is_video_path(value) -> bool:
        return isinstance(value, str) and value.lower().endswith(VIDEO_EXTENSIONS)

    def _prepare_video_frames(self, video_path: str) -> list[Image.Image]:
        frames = read_video(
            video_path,
            num_frm=self.max_num_frames,
            fps=self.video_fps,
            force_include_last_frame=True,
        )
        return [self._normalize_image(Image.fromarray(frame)) for frame in frames]

    def _prepare_video_audio_chunks(self, video_path: str) -> list[np.ndarray]:
        if not self.include_video_audio:
            return []
        if VideoFileClip is None:
            eval_logger.warning("moviepy is not installed; Gemma video inputs will use sampled frames without audio.")
            return []

        try:
            clip = VideoFileClip(video_path)
            try:
                if clip.audio is None:
                    return []
                target_rate = self._audio_sample_rate()
                audio = clip.audio.to_soundarray(fps=target_rate)
            finally:
                clip.close()
        except Exception as exc:
            eval_logger.warning(f"Failed to extract audio from video {video_path}: {exc}")
            return []

        audio = self._normalize_audio_array(audio)
        return split_audio(audio, self._audio_chunk_samples())

    def _append_video_content(self, content: list[dict], video_path: str) -> None:
        # Gemma handles video as sampled image frames plus optional audio clips.
        for frame in self._prepare_video_frames(video_path):
            content.append(
                {
                    "type": "image",
                    "image": frame,
                    "max_pixels": self.max_pixels,
                    "min_pixels": self.min_pixels,
                }
            )
        for audio_chunk in self._prepare_video_audio_chunks(video_path):
            content.append({"type": "audio", "audio": audio_chunk})

    @staticmethod
    def _strip_thinking(text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        text = re.sub(r"<\|channel\|>analysis.*?(?=<\|channel\|>final|$)", "", text, flags=re.DOTALL).strip()
        text = text.replace("<|channel|>final", "").strip()
        return text

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            split = split[0]
            visual_list = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
            gen_kwargs = all_gen_kwargs[0]

            until = gen_kwargs.get("until", [self.tokenizer.decode(self.eot_token_id)])
            if isinstance(until, str):
                until = [until]
            elif not isinstance(until, list):
                raise ValueError(f"Expected `gen_kwargs['until']` to be str or list, got {type(until)}")
            until = [item for item in until if item != "\n\n"]

            contexts = list(contexts) if isinstance(contexts, tuple) else contexts
            batched_messages = []
            for i, context in enumerate(contexts):
                context = context.replace("<image>", "")
                content = []
                for visual in self.flatten(visual_list[i]):
                    if isinstance(visual, Image.Image):
                        content.append(
                            {
                                "type": "image",
                                "image": self._normalize_image(visual),
                                "max_pixels": self.max_pixels,
                                "min_pixels": self.min_pixels,
                            }
                        )
                    elif self._is_audio(visual):
                        for audio_chunk in self._prepare_audio_chunks(visual):
                            content.append({"type": "audio", "audio": audio_chunk})
                    elif self._is_audio_path(visual):
                        content.append({"type": "audio", "audio": visual})
                    elif self._is_video_path(visual):
                        self._append_video_content(content, visual)
                    elif self._is_image_path(visual) or isinstance(visual, str):
                        content.append(
                            {
                                "type": "image",
                                "image": visual,
                                "max_pixels": self.max_pixels,
                                "min_pixels": self.min_pixels,
                            }
                        )
                content.append({"type": "text", "text": context})

                message = []
                if self.system_prompt:
                    message.append({"role": "system", "content": [{"type": "text", "text": self.system_prompt}]})
                message.append({"role": "user", "content": content})
                batched_messages.append(message)

            template_kwargs = {
                "add_generation_prompt": True,
                "tokenize": True,
                "return_dict": True,
                "return_tensors": "pt",
                "padding": "max_length",
                "pad_to_multiple_of": 8,
                "max_length": self.max_length,
            }
            if "enable_thinking" in signature(self.processor.apply_chat_template).parameters:
                template_kwargs["enable_thinking"] = self.enable_thinking
            inputs = self.processor.apply_chat_template(batched_messages, **template_kwargs).to(self.model.device, dtype=torch.bfloat16)

            default_gen_kwargs = {
                "max_new_tokens": 128,
                "temperature": 0.0,
                "top_p": None,
                "num_beams": 1,
            }
            current_gen_kwargs = {**default_gen_kwargs, **gen_kwargs}
            if current_gen_kwargs["temperature"] > 0:
                current_gen_kwargs["do_sample"] = True
            else:
                current_gen_kwargs["do_sample"] = False
                current_gen_kwargs["temperature"] = None
                current_gen_kwargs["top_p"] = None

            cont = self.model.generate(
                **inputs,
                do_sample=current_gen_kwargs["do_sample"],
                temperature=current_gen_kwargs["temperature"],
                top_p=current_gen_kwargs["top_p"],
                num_beams=current_gen_kwargs["num_beams"],
                max_new_tokens=current_gen_kwargs["max_new_tokens"],
                use_cache=self.use_cache,
            )

            generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
            answers = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for i, ans in enumerate(answers):
                if not self.enable_thinking:
                    ans = self._strip_thinking(ans)
                for term in until:
                    if term:
                        ans = ans.split(term)[0]
                answers[i] = ans.strip()

            for ans, context in zip(answers, contexts):
                res.append(ans)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), ans)
                pbar.update(1)
        res = re_ords.get_original(res)

        pbar.close()
        return res

    def generate_until_multi_round(self, requests: List[Instance]) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
