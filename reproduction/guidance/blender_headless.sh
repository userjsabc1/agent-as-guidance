#!/bin/bash
# Blender for an agent that runs inside a sandbox: the sandbox has no GPU and only the
# working directory is writable, so temp files go there. Pass this file as HOI_BLENDER.
BLENDER_BIN="${HOI_BLENDER_BIN:-$(command -v blender || echo /Applications/Blender.app/Contents/MacOS/Blender)}"
mkdir -p "$PWD/.blender_tmp"
export TMPDIR="$PWD/.blender_tmp"
"$BLENDER_BIN" "$@"
rc=$?
if [ $rc -ne 0 ]; then
  echo "blender exited with $rc. This workspace has no GPU device: render with Cycles on CPU (scene.render.engine = 'CYCLES'; scene.cycles.device = 'CPU'); EEVEE and Workbench need a GPU." >&2
fi
exit $rc
