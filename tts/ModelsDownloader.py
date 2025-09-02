from huggingface_hub import snapshot_download
import os

# os.environ["http_proxy"] = "http://127.0.0.1:1081"
# os.environ["https_proxy"] = "http://127.0.0.1:1081"

#                     'microsoft/Florence-2-base',
#                     'microsoft/Florence-2-base-ft',
#                     'microsoft/Florence-2-large',
#                     'microsoft/Florence-2-large-ft',
#                     'HuggingFaceM4/Florence-2-DocVQA',
#                     'thwri/CogFlorence-2.1-Large',
#                     'thwri/CogFlorence-2.2-Large',
#                     'gokaygokay/Florence-2-SD3-Captioner',
#                     'gokaygokay/Florence-2-Flux-Large',
#                     'MiaoshouAI/Florence-2-base-PromptGen-v1.5',
#                     'MiaoshouAI/Florence-2-large-PromptGen-v1.5',
#                     'MiaoshouAI/Florence-2-base-PromptGen-v2.0',
#                     'MiaoshouAI/Florence-2-large-PromptGen-v2.0'
#
#  'NikshepShetty/Florence-2-pixelprose',

snapshot_download(
    repo_id="ByteDance/MegaTTS3",
    local_dir="ByteDance/MegaTTS3",
    endpoint="https://hf-mirror.com",  # 国内镜像地址
)
