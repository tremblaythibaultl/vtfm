#!/bin/bash
# Submit the cluster job of M10a and M11 on Rorqual from the staged repository: the build of
# M8 (its binary, then its smoke tests), then node.sbatch once the build has passed.
# The outputs land in m10/<job name>-<job id>/ under the repository. Stage the
# code first, from the laptop, as a tar stream (macOS rsync rejects -R with ./):
#
#     git archive --format=tar HEAD | ssh rorqual 'mkdir -p ~/zktfm-m10 && tar xf - -C ~/zktfm-m10'
#     ssh rorqual 'cd ~/zktfm-m10 && cargo fetch && bash scripts/m10/submit.sh'
set -euo pipefail
cd "$(dirname "$0")/../.."
build=$(sbatch --parsable scripts/m8/build.sbatch)
echo "build $build"
echo "node $(sbatch --parsable --dependency=afterok:$build --kill-on-invalid-dep=yes scripts/m10/node.sbatch)"
