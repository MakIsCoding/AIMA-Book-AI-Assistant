$ErrorActionPreference = 'Stop'
Set-Location 'D:\AI Book RAG'
$env:HF_HOME = 'D:\AI Book RAG\.hf'
$env:HF_HUB_CACHE = 'D:\AI Book RAG\.hf\hub'
$env:TRANSFORMERS_CACHE = 'D:\AI Book RAG\.hf\transformers'
$env:TORCH_HOME = 'D:\AI Book RAG\.hf\torch'
$env:PIP_CACHE_DIR = 'D:\AI Book RAG\.pip-cache'
$env:PYTHONPATH = 'D:\AI Book RAG'

if ($args.Count -gt 0) {
    & .\.venv\Scripts\python $args
} else {
    & .\.venv\Scripts\Activate.ps1
}
