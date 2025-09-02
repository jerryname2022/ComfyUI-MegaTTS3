import json
import os, logging, torchaudio, shutil, librosa
from .infer_cli import MegaTTS3DiTInfer
from pathlib import Path
from .utils.file_utils import load_wav, read_lines, write_to_file, is_text
from moviepy.editor import *

logging.getLogger('matplotlib').setLevel(logging.WARNING)

ROOT_DIR = "E:/ComfyUI/models"
model_path = f'{ROOT_DIR}/MegaTTS3-V3'


def request_zero_shot(infer_ins: MegaTTS3DiTInfer, tts_text, resource_context, save_path, time_step=32, p_w=1.6,
                      t_w=2.5):
    wav_bytes = infer_ins.forward(resource_context, tts_text, time_step=time_step, p_w=p_w, t_w=t_w)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, 'wb') as file:
        file.write(wav_bytes)


def merge_medias(medias, media_out, delete=False):
    audio_clips = []
    for audiofile in medias:
        audio_clips.append(AudioFileClip(audiofile))

    audio_clip = concatenate_audioclips(audio_clips)
    audio_clip.write_audiofile(media_out)

    if delete:
        for audiofile in medias:
            os.remove(audiofile)


def format_audio_texts(texts, target_len=20):
    results = []
    for text in texts:

        buff = ""
        text_count = 0
        for txt in text:

            if not is_text(txt) and text_count >= target_len:
                results.append(buff.strip().replace('\n', ''))
                buff = ""
                text_count = 0
            else:
                buff += txt
                if is_text(txt):
                    text_count += 1

        if len(buff) > 0:
            if text_count > 0:
                results.append(buff.strip().replace('\n', ''))

    return results


def val_format_texts():
    text_file = "../microsoft/texts/text.txt"
    format_file = "../microsoft/texts/第一章、白纸人和鼠友.format"

    lines = read_lines(text_file)
    formats = format_audio_texts(lines, target_len=30)
    write_to_file(format_file, json.dumps(formats, ensure_ascii=False))


def texts_to_audios():
    work_path = "C:/Users/Administrator/Documents/骆驼祥子/images"

    prompt_wav = "../../microsoft/audios/fengshenbang-nan-01.wav"

    text_path = f"{work_path}/骆驼祥子-老舍/骆驼祥子01.audio"
    audio_path = f"{work_path}/骆驼祥子-老舍/骆驼祥子01-1.wav"

    infer_ins = MegaTTS3DiTInfer(ckpt_root=model_path)
    with open(prompt_wav, 'rb') as file:
        file_content = file.read()

    resource_context = infer_ins.preprocess(file_content, latent_file=prompt_wav.replace('.wav', '.npy'))

    filename = os.path.basename(text_path)
    folder = os.path.dirname(text_path)
    basename = str(filename).split(".")[0]

    work_folder = os.path.join(folder, basename)
    os.makedirs(work_folder, exist_ok=True)

    texts = format_audio_texts(read_lines(text_path), target_len=30)

    medias = []
    for index, text in enumerate(texts):
        text = text.strip()

        wav_file = os.path.join(work_folder, f"{index}.wav")
        medias.append(wav_file)

        if os.path.exists(wav_file):
            os.remove(wav_file)

        request_zero_shot(infer_ins, text, resource_context, wav_file)

    if os.path.exists(audio_path):
        os.remove(audio_path)

    merge_medias(medias, audio_path)


def sub_audio():
    from moviepy.editor import AudioFileClip

    audio_path = "../../microsoft/audios/fengshenbang-nan.wav"
    audio_out_path = "../../microsoft/audios/fengshenbang-nan-01.wav"

    audio_clip = AudioFileClip(audio_path).subclip(0, 7)
    audio_clip.write_audiofile(audio_out_path)


if __name__ == "__main__":
    # val_format_texts()
    # sub_audio()
    texts_to_audios()
