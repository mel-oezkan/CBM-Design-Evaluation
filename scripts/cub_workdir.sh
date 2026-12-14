# Source this inside a `modal_ops.py launch` container to work on CUB with the images on local disk:
#
#     python scripts/modal_ops.py launch ... -- 'source scripts/cub_workdir.sh && cbm-eval run configs/anchors/cub_koh2020.yaml'
#
# (Quote the whole command: `launch` joins its words and runs them with `bash -c`.)
#
# The Volume's data/ holds CUB_200_2011.tgz and the authors' split, not the unpacked images: reading ~12k
# images from the Volume every epoch is slow. This unpacks the archive to /root/work/data and changes to
# /root/work, where configs/, scripts/, .cache, runs/ and results/ link back to the launch's repo (so
# `modal_ops.py fetch` collects runs/ and results/ as usual). /root/work is the path the retired
# koh2020_modal.py used: the dataset cache key contains the resolved CUB root, so its feature caches on the
# Volume still hit.

_cub_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_cub_work=${CUB_WORKDIR:-/root/work}  # overridable for tests only: the cache keys need /root/work
if [ ! -f "$_cub_repo/data/CUB_200_2011.tgz" ]; then
    echo "$_cub_repo/data/CUB_200_2011.tgz not found: download it in a launch first" \
        "(python scripts/prepare_data.py cub --root data)" >&2
    return 1
fi
mkdir -p "$_cub_work/data" || return 1
if [ ! -f "$_cub_work/data/CUB_200_2011/images.txt" ]; then
    tar -xzf "$_cub_repo/data/CUB_200_2011.tgz" -C "$_cub_work/data" || return 1
fi
for _d in configs scripts .cache runs results; do
    ln -sfn "$_cub_repo/$_d" "$_cub_work/$_d" || return 1
done
ln -sfn "$_cub_repo/data/CUB_processed" "$_cub_work/data/CUB_processed" || return 1
cd "$_cub_work" || return 1
unset _cub_repo _cub_work _d
