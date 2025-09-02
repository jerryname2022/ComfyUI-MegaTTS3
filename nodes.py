import librosa, os, io
import torch
import numpy as np
import time
import wave
import torchaudio
import folder_paths
from .tts.infer_cli import MegaTTS3DiTInfer
from moviepy.editor import concatenate_audioclips, AudioFileClip
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def request_zero_shot(infer_ins: MegaTTS3DiTInfer, tts_text, resource_context, save_path, time_step=32, p_w=1.6,
                      t_w=2.5):
    wav_bytes = infer_ins.forward(resource_context, tts_text, time_step=time_step, p_w=p_w, t_w=t_w)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, 'wb') as file:
        file.write(wav_bytes)


def merge_medias(medias, media_out):
    audioClips = []
    for audiofile in medias:
        audioClips.append(AudioFileClip(audiofile))

    audioClip = concatenate_audioclips(audioClips)
    audioClip.write_audiofile(media_out)


class MegaTTS3ModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_name": (
                    ["MegaTTS3-V3"],
                    {"default": "MegaTTS3-V3"}),
            }
        }

    RETURN_TYPES = ("MegaTTS3_Model",)
    RETURN_NAMES = ("megatts3_model",)

    FUNCTION = "load_model"
    CATEGORY = "MegaTTS3/Model"

    def load_model(self, folder_name):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_path = os.path.join(folder_paths.models_dir, folder_name)

        infer_ins = MegaTTS3DiTInfer(ckpt_root=model_path, device=device)

        return (infer_ins,)


class MegaTTS3ZeroShot:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "megatts3_model": ("MegaTTS3_Model",),
                "texts": ("STRING", {"default": None}),
                "from_voice": ("AUDIO", {"default": None}),
                "out_sample_rate": ("INT", {"default": None}),
            },
            "optional": {
                "speed": ("FLOAT", {"default": 1, "min": 0.001}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio_out",)
    FUNCTION = "gen_voice"
    CATEGORY = "MegaTTS3/Audio"

    @torch.no_grad()
    def gen_voice(self, megatts3_model, texts, from_voice, out_sample_rate, speed=1):

        # from_voice = {"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}
        waveform = from_voice["waveform"].squeeze(0)
        sample_rate = from_voice["sample_rate"]

        timestamp = time.time()  # 例如：1717020000.123456
        local_time = time.localtime(timestamp)  # 转为本地时间结构体
        formatted = time.strftime("%Y%m%d%H%M%S", local_time)

        prompt_wav = os.path.join(folder_paths.temp_directory, "{}.wav".format(str(formatted)))
        if os.path.exists(prompt_wav):
            os.remove(prompt_wav)

        torchaudio.save(prompt_wav, waveform, sample_rate)

        with open(prompt_wav, 'rb') as file:
            file_content = file.read()

        resource_context = megatts3_model.preprocess(file_content, latent_file=prompt_wav.replace('.wav', '.npy'))

        lines = texts.splitlines()
        audios = []
        for idx, line in enumerate(lines):

            if len(str(line).strip()) > 0:
                item_wav = os.path.join(folder_paths.temp_directory, "{}.wav".format(str(idx)))
                if os.path.exists(item_wav):
                    os.remove(item_wav)

                request_zero_shot(megatts3_model, line.strip(), resource_context, item_wav)

                audios.append(item_wav)

        final_wav = os.path.join(folder_paths.temp_directory, "{}.wav".format("final"))
        if os.path.exists(final_wav):
            os.remove(final_wav)

        merge_medias(audios, final_wav)

        waveform, sample_rate = torchaudio.load(final_wav, backend='soundfile')
        result = {"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}

        return (result,)


class TextEditor:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "input_text"
    CATEGORY = "MegaTTS3/Audio"

    def input_text(self, text):
        return (text,)


NODE_CLASS_MAPPINGS = {
    "MegaTTS3ModelLoader": MegaTTS3ModelLoader,
    "MegaTTS3ZeroShot": MegaTTS3ZeroShot,
    "TextEditor": TextEditor,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MegaTTS3ModelLoader": "MegaTTS3 Model Loader",
    "MegaTTS3ZeroShot": "MegaTTS3 Zero Shot",
    "TextEditor": "Text Editor",
}
