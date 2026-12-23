#!/usr/bin/env bash
# Container entrypoint.
#   lab                    JupyterLab on port 8888 (token printed in the log)
#   run <notebook.ipynb>   execute a notebook headless; the executed copy goes to /workspace/outputs
#   check                  GPU, packages and offline model check
#   <anything else>        run it as a command (e.g. bash, python ...)
set -euo pipefail
cd /workspace

case "${1:-lab}" in
  lab)
    exec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root \
      --ServerApp.root_dir=/workspace
    ;;
  run)
    nb="${2:?usage: run <notebook.ipynb>}"
    out="${nb%.ipynb}.executed.ipynb"
    jupyter nbconvert --to notebook --execute "$nb" \
      --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
      --output-dir /workspace/outputs --output "$(basename "$out")"
    echo "executed notebook: /workspace/outputs/$(basename "$out")"
    ;;
  check)
    exec python - <<'EOF'
import torch, sdm, sklearn, xgboost, kumo.engine as kumo
print('torch', torch.__version__, '| CUDA build', torch.version.cuda, '| cuda available', torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print('GPU', p.name, f'{p.total_memory / 2**30:.1f} GiB', f'sm_{p.major}{p.minor}')
print('sdm', getattr(sdm, '__version__', '?'), '| kumo.engine', kumo.__version__,
      '| xgboost', xgboost.__version__, '| sklearn', sklearn.__version__)
for size in ('small', 'medium', 'large'):   # HF_HUB_OFFLINE=1: loads from the baked-in cache only
    sdm.models.KumoTabular(task='classification', size=size, device='cpu')
    print('offline load OK:', size)
EOF
    ;;
  *)
    exec "$@"
    ;;
esac
