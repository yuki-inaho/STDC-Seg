set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

default:
	@just --list

list:
	@just --list

test:
	uv run pytest

lint:
	uv run ruff check .

format-check:
	uv run ruff format --check .

env-doctor:
	uv run python -c "import os; import torch; import hydra; import onnx; import onnxruntime as ort; import openvino; import torchvision; print('python', __import__('sys').version.split()[0]); print('torch', torch.__version__, torch.version.cuda); print('torchvision', torchvision.__version__); print('torch.cuda.is_available', torch.cuda.is_available()); print('gpu_name', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'); print('hydra', hydra.__version__); print('onnx', onnx.__version__); print('onnxruntime', ort.__version__); print('openvino', openvino.__version__); print('STDC_RGBD_DATA_ROOT', os.environ.get('STDC_RGBD_DATA_ROOT', 'unset'))"

smoke-rgbd optimizer="optimizer=sgd" device="device=cpu" precision="precision=fp32" run_dir="":
	@UV_PROJECT_ENVIRONMENT="$PWD/.venv" PYTHONPATH="$PWD" uv run python tools/train_rgbd.py --cfg "train=smoke,train.max_iterations=1,{{optimizer}}" --device "{{device}}" --precision "{{precision}}" --run-dir "{{run_dir}}"
