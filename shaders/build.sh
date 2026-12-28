#!/bin/sh
# Rebuilds the SPIR-V beside the sources. Needs glslangValidator.
set -e
cd "$(dirname "$0")"
for f in film.vert film.frag stage.vert stage.frag gauss.comp develop.comp glow.comp finish.comp \
    inside.vert inside.frag sun.vert shade.vert shade.frag level.comp; do
    glslangValidator --target-env vulkan1.3 -V "$f" -o "$f.spv" >/dev/null || { glslangValidator --target-env vulkan1.3 -V "$f"; exit 1; }
done
